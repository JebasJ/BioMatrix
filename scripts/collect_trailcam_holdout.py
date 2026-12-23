"""Collect strictly camera-disjoint trail-camera holdout & validation cohorts under data/expansion/."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from src.config import DATA, MODELS, PROCESSED, SEED

OUT_DIR = DATA / "expansion/datasets/trailcam_holdout"
WCS_ZIP = DATA / "WCS/wcs_camera_traps.json.zip"
WCS_URL_PREFIX = "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/"
CALTECH_META_URLS = [
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip",
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/caltech_camera_traps.json.zip",
]
CALTECH_URL_PREFIX = (
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/cct_images/"
)


def _is_night(dt_str: Any) -> bool:
    if not isinstance(dt_str, str) or not dt_str.strip():
        return False
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y:%m:%d %H:%M:%S"):
        try:
            hour = datetime.strptime(dt_str.strip()[:19], fmt).hour
            return hour >= 19 or hour < 6
        except ValueError:
            continue
    return False


def _lighting_stats(path_or_bytes: Path | bytes) -> dict[str, Any]:
    src = path_or_bytes if isinstance(path_or_bytes, Path) else BytesIO(path_or_bytes)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = __import__("numpy").asarray(rgb.resize((64, 64)), dtype=float)
        luma = float(arr.mean() / 255.0)
        sat = float(
            (abs(arr[:, :, 0] - arr[:, :, 1]).mean() + abs(arr[:, :, 1] - arr[:, :, 2]).mean())
            / 2.0
        )
    return {
        "width": w,
        "height": h,
        "mean_luma": round(luma, 4),
        "mean_saturation": round(sat, 2),
        "is_ir_gray": sat < 4.0,
        "is_dark": luma < 0.28 or sat < 4.0,
    }


def _download_one(task: tuple[str, Path, dict[str, Any]]) -> dict[str, Any] | None:
    url, dest, row = task
    if dest.exists() and dest.stat().st_size > 1000:
        row["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
        row.update(_lighting_stats(dest))
        return row
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            content = resp.content
            with Image.open(BytesIO(content)) as im:
                im.verify()
            stats = _lighting_stats(content)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(dest)
            row["sha256"] = hashlib.sha256(content).hexdigest()
            row.update(stats)
            return row
        except (requests.RequestException, OSError, ValueError) as exc:
            if attempt == 2:
                print(f"Skip {url}: {type(exc).__name__}", flush=True)
            time.sleep(attempt + 0.4)
    return None


def _pick_balanced_sites(
    candidates: list[dict[str, Any]],
    allowed_sites: set[str],
    target_n: int,
    rng: random.Random,
    *,
    night_fraction: float = 0.55,
) -> list[dict[str, Any]]:
    """Pick up to target_n frames (1 per sequence, preferring distinct sites & >=night_fraction dark)."""
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for im in candidates:
        loc = str(im.get("location", ""))
        if loc in allowed_sites:
            by_site[loc].append(im)
    if not by_site:
        return []
    night_pool, day_pool = [], []
    sites = sorted(by_site.keys())
    rng.shuffle(sites)
    for loc in sites:
        imgs = list(by_site[loc])
        rng.shuffle(imgs)
        n_im = next((x for x in imgs if _is_night(x.get("datetime"))), None)
        d_im = next((x for x in imgs if not _is_night(x.get("datetime"))), None)
        if n_im is not None:
            night_pool.append(n_im)
        if d_im is not None:
            day_pool.append(d_im)
    # Build target mix preferring distinct sites first, then distinct sequences
    want_night = round(target_n * night_fraction)
    picked: list[dict[str, Any]] = []
    used_seq: set[str] = set()
    used_site: set[str] = set()

    for pool, limit in ((night_pool, want_night), (day_pool, target_n - want_night)):
        for im in pool:
            if len(picked) >= target_n:
                break
            seq = str(im.get("seq_id") or im["id"])
            loc = str(im["location"])
            if seq in used_seq or loc in used_site:
                continue
            picked.append(im)
            used_seq.add(seq)
            used_site.add(loc)
            if sum(_is_night(x.get("datetime")) for x in picked) >= limit and pool is night_pool:
                break

    # Top up from remaining unseen sequences across allowed_sites if needed
    if len(picked) < target_n:
        rest = [
            im
            for loc in sites
            for im in by_site[loc]
            if str(im.get("seq_id") or im["id"]) not in used_seq
        ]
        # Prefer nighttime first when topping up
        rest.sort(key=lambda x: (not _is_night(x.get("datetime")), rng.random()))
        for im in rest:
            seq = str(im.get("seq_id") or im["id"])
            if seq in used_seq:
                continue
            picked.append(im)
            used_seq.add(seq)
            if len(picked) >= target_n:
                break
    return picked[:target_n]


def collect_wcs_disjoint() -> list[dict[str, Any]]:
    existing_rows = [
        json.loads(l) for l in (PROCESSED / "bioclip2_index.jsonl").read_text().splitlines()
    ]
    known_classes = {
        c.lower() for c in json.loads((MODELS / "bioclip2_metrics.json").read_text())["classes"]
    }
    used_ids = {r["source_id"] for r in existing_rows if r["source"] == "WCS Camera Traps"}
    used_sites = {
        r["group_id"].removeprefix("wcs:site:")
        for r in existing_rows
        if r["source"] == "WCS Camera Traps"
    }

    with zipfile.ZipFile(WCS_ZIP) as zf:
        meta = json.loads(zf.read("wcs_camera_traps.json"))

    cats = {c["id"]: c["name"] for c in meta["categories"]}
    img_labels: dict[str, set[str]] = defaultdict(set)
    for ann in meta["annotations"]:
        img_labels[ann["image_id"]].add(cats[ann["category_id"]])

    unseen_by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_unseen_sites: set[str] = set()
    for im in meta["images"]:
        loc = str(im.get("location", ""))
        if not loc or loc in used_sites or im["id"] in used_ids or im.get("corrupt"):
            continue
        if im.get("country_code") not in {"idn", "lao", "khm", "tha", "mys"}:
            continue
        fn = im.get("file_name", "")
        if not fn.startswith(("animals/", "empty/")):
            continue
        labs = img_labels.get(im["id"], set())
        if len(labs) != 1:
            continue
        sp = next(iter(labs))
        if sp == "empty" or (
            len(sp.split()) == 2 and not sp.endswith(" sp") and not sp.startswith("unknown ")
        ):
            unseen_by_sp[sp].append(im)
            all_unseen_sites.add(loc)

    # Strictly partition ALL unseen camera sites into disjoint extra_val (30%) vs holdout (70%)!
    rng = random.Random(SEED + 99)
    sorted_sites = sorted(all_unseen_sites)
    rng.shuffle(sorted_sites)
    n_val_sites = int(len(sorted_sites) * 0.30)
    val_sites = set(sorted_sites[:n_val_sites])
    holdout_sites = set(sorted_sites[n_val_sites:])
    assert not (val_sites & holdout_sites)
    assert not (val_sites & used_sites)
    assert not (holdout_sites & used_sites)

    # Pick top 15 true binomial unfamiliar SE Asian species by distinct unseen sites
    unk_species = sorted(
        [
            (sp, len({str(x["location"]) for x in imgs}))
            for sp, imgs in unseen_by_sp.items()
            if sp != "empty" and sp.lower() not in known_classes
        ],
        key=lambda x: (-x[1], x[0]),
    )[:15]
    kn_species = sorted([sp for sp in unseen_by_sp if sp.lower() in known_classes])
    print(
        f"Selected {len(unk_species)} unfamiliar WCS species: {[s for s, _ in unk_species]}",
        flush=True,
    )
    print(
        f"Unseen camera sites split: val={len(val_sites)}, holdout={len(holdout_sites)}", flush=True
    )

    tasks: list[tuple[str, Path, dict[str, Any]]] = []
    for role, site_set, n_unk_per_sp, n_kn_per_sp, n_emp in (
        ("wcs_extra_val", val_sites, 4, 2, 20),
        ("wcs_holdout", holdout_sites, 12, 3, 45),
    ):
        for sp, _ in unk_species:
            picked = _pick_balanced_sites(
                unseen_by_sp[sp], site_set, n_unk_per_sp, rng, night_fraction=0.60
            )
            for im in picked:
                rel = Path(role) / "unknown" / sp.replace(" ", "_") / f"{im['id']}.jpg"
                dt = im.get("datetime")
                if isinstance(dt, float) and math.isnan(dt):
                    dt = ""
                row = {
                    "id": f"wcs_ext:{im['id']}",
                    "source_id": im["id"],
                    "seq_id": str(im.get("seq_id") or im["id"]),
                    "cohort": role,
                    "source": "WCS Camera Traps (Disjoint LILA)",
                    "country_code": im.get("country_code"),
                    "group_id": f"wcs:site:{im['location']}",
                    "kind": "unknown",
                    "labels": [" ".join(sp.split()).capitalize()],
                    "datetime": dt or None,
                    "is_night_ts": _is_night(dt),
                    "local_path": str((OUT_DIR / rel).relative_to(DATA.parent)),
                    "url": WCS_URL_PREFIX + im["file_name"],
                    "license": "CDLA Permissive 1.0",
                }
                tasks.append((row["url"], OUT_DIR / rel, row))

        for sp in kn_species:
            picked = _pick_balanced_sites(
                unseen_by_sp[sp], site_set, n_kn_per_sp, rng, night_fraction=0.50
            )
            for im in picked:
                rel = Path(role) / "known" / sp.replace(" ", "_") / f"{im['id']}.jpg"
                dt = im.get("datetime")
                if isinstance(dt, float) and math.isnan(dt):
                    dt = ""
                row = {
                    "id": f"wcs_ext:{im['id']}",
                    "source_id": im["id"],
                    "seq_id": str(im.get("seq_id") or im["id"]),
                    "cohort": role,
                    "source": "WCS Camera Traps (Disjoint LILA)",
                    "country_code": im.get("country_code"),
                    "group_id": f"wcs:site:{im['location']}",
                    "kind": "known",
                    "labels": [" ".join(sp.split()).capitalize()],
                    "datetime": dt or None,
                    "is_night_ts": _is_night(dt),
                    "local_path": str((OUT_DIR / rel).relative_to(DATA.parent)),
                    "url": WCS_URL_PREFIX + im["file_name"],
                    "license": "CDLA Permissive 1.0",
                }
                tasks.append((row["url"], OUT_DIR / rel, row))

        picked_emp = _pick_balanced_sites(
            unseen_by_sp["empty"], site_set, n_emp, rng, night_fraction=0.60
        )
        for im in picked_emp:
            rel = Path(role) / "noise" / f"{im['id']}.jpg"
            dt = im.get("datetime")
            if isinstance(dt, float) and math.isnan(dt):
                dt = ""
            row = {
                "id": f"wcs_ext:{im['id']}",
                "source_id": im["id"],
                "seq_id": str(im.get("seq_id") or im["id"]),
                "cohort": role,
                "source": "WCS Camera Traps (Disjoint LILA)",
                "country_code": im.get("country_code"),
                "group_id": f"wcs:site:{im['location']}",
                "kind": "noise",
                "labels": [],
                "datetime": dt or None,
                "is_night_ts": _is_night(dt),
                "local_path": str((OUT_DIR / rel).relative_to(DATA.parent)),
                "url": WCS_URL_PREFIX + im["file_name"],
                "license": "CDLA Permissive 1.0",
            }
            tasks.append((row["url"], OUT_DIR / rel, row))

    print(
        f"Downloading {len(tasks)} strictly disjoint WCS trail-cam images to {OUT_DIR}...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=16) as pool:
        downloaded = [r for r in pool.map(_download_one, tasks) if r is not None]
    print(
        f"Downloaded {len(downloaded)}/{len(tasks)} WCS disjoint images: "
        f"{Counter((r['cohort'], r['kind']) for r in downloaded)}",
        flush=True,
    )
    return downloaded


def collect_cross_region_ood() -> list[dict[str, Any]]:
    """Collect a cross-continent OOD trail-cam holdout (non-Asia WCS cameras, CDLA Permissive 1.0)."""
    existing_rows = [
        json.loads(l) for l in (PROCESSED / "bioclip2_index.jsonl").read_text().splitlines()
    ]
    known_classes = {
        c.lower() for c in json.loads((MODELS / "bioclip2_metrics.json").read_text())["classes"]
    }
    used_sites = {
        r["group_id"].removeprefix("wcs:site:")
        for r in existing_rows
        if r["source"] == "WCS Camera Traps"
    }
    with zipfile.ZipFile(WCS_ZIP) as zf:
        meta = json.loads(zf.read("wcs_camera_traps.json"))
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    img_labels: dict[str, set[str]] = defaultdict(set)
    for ann in meta["annotations"]:
        img_labels[ann["image_id"]].add(cats[ann["category_id"]])

    by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for im in meta["images"]:
        loc = str(im.get("location", ""))
        cc = str(im.get("country_code", "")).lower()
        if (
            not loc
            or loc in used_sites
            or im.get("corrupt")
            or cc in {"idn", "lao", "khm", "tha", "mys", ""}
        ):
            continue
        fn = im.get("file_name", "")
        if not fn.startswith(("animals/", "empty/")):
            continue
        labs = img_labels.get(im["id"], set())
        if len(labs) != 1:
            continue
        sp = next(iter(labs))
        if sp == "empty" or (
            len(sp.split()) == 2
            and not sp.endswith(" sp")
            and not sp.startswith("unknown ")
            and sp.lower() not in known_classes
        ):
            by_sp[sp].append(im)

    rng = random.Random(SEED + 303)
    top_unk = sorted(
        [
            (sp, len({str(x["location"]) for x in imgs}))
            for sp, imgs in by_sp.items()
            if sp != "empty"
        ],
        key=lambda x: (-x[1], x[0]),
    )[:10]
    print(f"Cross-region OOD species: {[s for s, _ in top_unk]}", flush=True)
    tasks = []
    for sp, _ in top_unk:
        sites = {str(x["location"]) for x in by_sp[sp]}
        for im in _pick_balanced_sites(by_sp[sp], sites, 8, rng, night_fraction=0.60):
            rel = (
                Path("wcs_cross_region_ood") / "unknown" / sp.replace(" ", "_") / f"{im['id']}.jpg"
            )
            dt = im.get("datetime")
            if isinstance(dt, float) and math.isnan(dt):
                dt = ""
            row = {
                "id": f"wcs_ood:{im['id']}",
                "source_id": im["id"],
                "seq_id": str(im.get("seq_id") or im["id"]),
                "cohort": "wcs_cross_region_ood",
                "source": "WCS Camera Traps Cross-Region (LILA)",
                "country_code": im.get("country_code"),
                "group_id": f"wcs:site:{im['location']}",
                "kind": "unknown",
                "labels": [" ".join(sp.split()).capitalize()],
                "datetime": dt or None,
                "is_night_ts": _is_night(dt),
                "local_path": str((OUT_DIR / rel).relative_to(DATA.parent)),
                "url": WCS_URL_PREFIX + im["file_name"],
                "license": "CDLA Permissive 1.0",
            }
            tasks.append((row["url"], OUT_DIR / rel, row))

    if by_sp.get("empty"):
        sites = {str(x["location"]) for x in by_sp["empty"]}
        for im in _pick_balanced_sites(by_sp["empty"], sites, 20, rng, night_fraction=0.60):
            rel = Path("wcs_cross_region_ood") / "noise" / f"{im['id']}.jpg"
            dt = im.get("datetime")
            if isinstance(dt, float) and math.isnan(dt):
                dt = ""
            row = {
                "id": f"wcs_ood:{im['id']}",
                "source_id": im["id"],
                "seq_id": str(im.get("seq_id") or im["id"]),
                "cohort": "wcs_cross_region_ood",
                "source": "WCS Camera Traps Cross-Region (LILA)",
                "country_code": im.get("country_code"),
                "group_id": f"wcs:site:{im['location']}",
                "kind": "noise",
                "labels": [],
                "datetime": dt or None,
                "is_night_ts": _is_night(dt),
                "local_path": str((OUT_DIR / rel).relative_to(DATA.parent)),
                "url": WCS_URL_PREFIX + im["file_name"],
                "license": "CDLA Permissive 1.0",
            }
            tasks.append((row["url"], OUT_DIR / rel, row))

    print(f"Downloading {len(tasks)} cross-region OOD trail-cam frames...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        downloaded = [r for r in pool.map(_download_one, tasks) if r is not None]
    print(f"Downloaded {len(downloaded)}/{len(tasks)} cross-region OOD images", flush=True)
    return downloaded


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wcs_rows = collect_wcs_disjoint()
    ood_rows = collect_cross_region_ood()
    all_rows = wcs_rows + ood_rows

    # Final strict zero-leakage verification against original 1,877 manifest!
    orig = [json.loads(l) for l in (PROCESSED / "bioclip2_index.jsonl").read_text().splitlines()]
    orig_groups = {r["group_id"] for r in orig}
    orig_ids = {r["source_id"] for r in orig}
    new_groups_by_cohort: dict[str, set[str]] = defaultdict(set)
    for r in all_rows:
        assert r["group_id"] not in orig_groups, (
            f"Site overlap with original manifest: {r['group_id']}"
        )
        assert r["source_id"] not in orig_ids, (
            f"ID overlap with original manifest: {r['source_id']}"
        )
        new_groups_by_cohort[r["cohort"]].add(r["group_id"])
    assert not (new_groups_by_cohort["wcs_extra_val"] & new_groups_by_cohort["wcs_holdout"])

    manifest_path = OUT_DIR / "manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(r) + "\n" for r in all_rows))

    summary = {
        "total_images": len(all_rows),
        "cohorts": {
            c: {
                "total": sum(r["cohort"] == c for r in all_rows),
                "by_kind": dict(Counter(r["kind"] for r in all_rows if r["cohort"] == c)),
                "distinct_sites": len(new_groups_by_cohort[c]),
                "dark_or_ir": sum(r["cohort"] == c and bool(r.get("is_dark")) for r in all_rows),
                "ir_gray": sum(r["cohort"] == c and bool(r.get("is_ir_gray")) for r in all_rows),
                "unknown_species": len(
                    {
                        r["labels"][0]
                        for r in all_rows
                        if r["cohort"] == c and r["kind"] == "unknown"
                    }
                ),
            }
            for c in sorted(new_groups_by_cohort)
        },
        "zero_overlap_with_original_manifest": True,
        "license": "CDLA Permissive 1.0 (LILA BC — WCS Camera Traps & Caltech Camera Traps)",
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TRAIL-CAM EXPANSION SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
