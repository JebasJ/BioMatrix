"""Collect strictly disjoint real multi-species overlapping audio (AnuraSet frogs + WABAD EFFOR Indonesia) on /mnt/hdd2."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from remotezip import RemoteZip

from src.config import DATA, MODELS
from src.features import decode_audio

OUT_DIR = DATA / "expansion/datasets/overlap_audio"
ANURASET_RECORD = "https://zenodo.org/api/records/8342596"
WABAD_RECORD = "https://zenodo.org/api/records/17293588"
UA = {"User-Agent": "BioMatrix-Research/1.0"}


def _fetch_bytes(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _pcm_sha256(path: Path) -> str:
    arr = decode_audio(path, max_seconds=10.0, sample_rate_target=16000, local_only=True)
    return hashlib.sha256(np.asarray(arr, dtype=np.float32).tobytes()).hexdigest()


def collect_anuraset_overlaps(max_clips: int = 180) -> list[dict]:
    """Download strictly multi-species overlapping frog-chorus clips from AnuraSet (CC-BY 4.0) via RemoteZip."""
    dest = OUT_DIR / "anuraset"
    dest.mkdir(parents=True, exist_ok=True)
    meta_cache = dest / "zenodo_meta.json"
    if meta_cache.exists():
        meta = json.loads(meta_cache.read_text())
    else:
        meta = json.loads(_fetch_bytes(ANURASET_RECORD).decode())
        meta_cache.write_text(json.dumps(meta, indent=2))
    files = {f["key"]: f["links"]["self"] for f in meta["files"]}

    # Species code -> scientific name
    sp_csv = _fetch_bytes(files["species.csv"]).decode("utf-8", "replace")
    code_to_sp = {}
    for row in csv.DictReader(io.StringIO(sp_csv)):
        code_to_sp[row["CODE"].strip()] = row["SPECIES"].strip()

    # Read anuraset/metadata.csv directly inside anuraset.zip via RemoteZip (only reads central dir + 1 file!)
    by_clip: dict[str, set[str]] = defaultdict(set)
    clip_site: dict[str, str] = {}
    clip_member: dict[str, str] = {}
    print("Inspecting AnuraSet anuraset.zip via RemoteZip...", flush=True)
    with RemoteZip(files["anuraset.zip"], headers=UA) as rz:
        meta_txt = rz.read("anuraset/metadata.csv").decode("utf-8", "replace")
        wav_set = {m for m in rz.namelist() if m.endswith(".wav")}
        for r in csv.DictReader(io.StringIO(meta_txt)):
            fname = r["fname"].strip()
            site = r["site"].strip()
            min_t = r["min_t"].strip()
            max_t = r["max_t"].strip()
            cid = f"{fname}_{min_t}_{max_t}"
            member = f"anuraset/audio/{site}/{cid}.wav"
            if member not in wav_set:
                continue
            sps = {code_to_sp[k] for k, v in r.items() if k in code_to_sp and str(v).strip() == "1"}
            if sps:
                by_clip[cid] = sps
                clip_site[cid] = site
                clip_member[cid] = member

        # Select balanced multi-species (>=2 overlapping frog species) + recurring single-species frog clips across all 4 sites!
        multi_ids = sorted(cid for cid, sps in by_clip.items() if len(sps) >= 2)
        single_ids = sorted(cid for cid, sps in by_clip.items() if len(sps) == 1)
        print(
            f"AnuraSet matched WAVs: {len(multi_ids)} multi-species (>=2 frogs), {len(single_ids)} single-species",
            flush=True,
        )

        # Diversify across sites and species combinations (cap 2 clips per recording stem so recordings are independent!)
        selected: list[str] = []
        per_site = Counter()
        per_rec = Counter()
        per_combo = Counter()
        for cid in multi_ids:
            site = clip_site[cid]
            rec_stem = "_".join(cid.split("_")[:3])
            combo = tuple(sorted(by_clip[cid]))
            if per_rec[rec_stem] >= 2 or per_combo[combo] >= 6 or per_site[site] >= max_clips // 3:
                continue
            selected.append(cid)
            per_site[site] += 1
            per_rec[rec_stem] += 1
            per_combo[combo] += 1
            if len(selected) >= int(max_clips * 0.75):
                break
        # Add clean recurring single-species frog calls from distinct recordings for unfamiliar frog discovery testing!
        per_sp = Counter()
        for cid in single_ids:
            sp = next(iter(by_clip[cid]))
            rec_stem = "_".join(cid.split("_")[:3])
            if per_rec[rec_stem] >= 1 or per_sp[sp] >= 5:
                continue
            selected.append(cid)
            per_rec[rec_stem] += 1
            per_sp[sp] += 1
            if len(selected) >= max_clips:
                break

        rows = []
        for idx, cid in enumerate(selected):
            local_wav = dest / f"{cid}.wav"
            if not local_wav.exists():
                local_wav.write_bytes(rz.read(clip_member[cid]))
            sps = sorted(by_clip[cid])
            rows.append(
                {
                    "id": f"anuraset:{cid}",
                    "dataset": "anuraset_overlap",
                    "site": clip_site[cid],
                    "group_id": "_".join(cid.split("_")[:3]),
                    "local_path": str(local_wav.relative_to(DATA.parent)),
                    "kind": "unknown",
                    "taxon": "anuran",
                    "labels": sps,
                    "n_species": len(sps),
                    "is_overlap": len(sps) >= 2,
                    "license": "CC-BY-4.0 (AnuraSet, Zenodo 8342596)",
                }
            )
            if (idx + 1) % 40 == 0:
                print(f"  AnuraSet extracted {idx + 1}/{len(selected)} clips", flush=True)
    return rows


def collect_wabad_effor(max_files: int = 6) -> list[dict]:
    """Download strictly disjoint Indonesian rainforest multi-species soundscapes (WABAD EFFOR, CC-BY-4.0)."""
    dest = OUT_DIR / "wabad_effor"
    dest.mkdir(parents=True, exist_ok=True)
    classes = set(json.loads((MODELS / "birdnet_metrics.json").read_text())["classes"])
    wabad_rec = json.loads((DATA / "expansion/datasets/wabad/record.json").read_text())
    effor_url = next(f["links"]["self"] for f in wabad_rec["files"] if f["key"] == "EFFOR.zip")

    # Parse EFFOR boxes from Pooled annotations.csv
    boxes_by_rec: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    with (DATA / "expansion/datasets/wabad/Pooled annotations.csv").open(encoding="latin1") as f:
        for r in csv.DictReader(f):
            if r["Site"].strip() != "EFFOR":
                continue
            a, b = float(r["Begin_Time_(s)"]), float(r["End_Time_(s)"])
            sp = r["Species"].strip()
            if b > a:
                boxes_by_rec[r["Recording"].strip()].append((a, b, sp))

    print("Inspecting WABAD EFFOR.zip via RemoteZip...", flush=True)
    with RemoteZip(effor_url, headers=UA) as rz:
        wavs = sorted(m for m in rz.namelist() if m.lower().endswith((".wav", ".flac")))

        # Prefer recordings that contain Dicrurus paradiseus (local!) + dense multi-species tropical overlaps
        def rank_wav(m: str) -> tuple[int, int, str]:
            stem = Path(m).stem
            bxs = boxes_by_rec.get(stem, boxes_by_rec.get(Path(m).name, []))
            has_local = sum(1 for _, _, sp in bxs if sp in classes)
            return (-has_local, -len(bxs), stem)

        chosen = sorted(wavs, key=rank_wav)[:max_files]
        rows = []
        for idx, member in enumerate(chosen):
            fname = Path(member).name
            stem = Path(member).stem
            local_audio = dest / fname
            if not local_audio.exists():
                print(f"  Downloading EFFOR {idx + 1}/{len(chosen)}: {fname}...", flush=True)
                local_audio.write_bytes(rz.read(member))
            bxs = boxes_by_rec.get(stem, boxes_by_rec.get(fname, []))
            if not bxs:
                continue
            mx = int(max(b for _, b, _ in bxs))
            # Extract non-overlapping 4s windows with >= 2 simultaneous species (and all mixed local+unknown windows!)
            for st in range(0, min(mx, 300), 4):
                sps = sorted({sp for a, b, sp in bxs if a < st + 4.0 and b > st})
                if len(sps) < 2:
                    continue
                local_sp = [s for s in sps if s in classes]
                unk_sp = [s for s in sps if s not in classes]
                rows.append(
                    {
                        "id": f"wabad_effor:{stem}:{st}",
                        "dataset": "wabad_effor_overlap",
                        "site": "EFFOR_Indonesia",
                        "group_id": stem,
                        "local_path": str(local_audio.relative_to(DATA.parent)),
                        "offset": float(st),
                        "kind": "mixed"
                        if (local_sp and unk_sp)
                        else ("known" if local_sp else "unknown"),
                        "taxon": "avian",
                        "labels": sps,
                        "local_labels": local_sp,
                        "unfamiliar_labels": unk_sp,
                        "n_species": len(sps),
                        "is_overlap": True,
                        "license": "CC-BY-4.0 (WABAD, Zenodo 17293588)",
                    }
                )
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anura = collect_anuraset_overlaps(max_clips=180)
    effor = collect_wabad_effor(max_files=4)
    all_rows = anura + effor
    (OUT_DIR / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in all_rows) + "\n")
    summary = {
        "total_windows": len(all_rows),
        "anuraset": {
            "total": len(anura),
            "overlap_clips": sum(r["is_overlap"] for r in anura),
            "single_clips": sum(not r["is_overlap"] for r in anura),
            "sites": dict(Counter(r["site"] for r in anura)),
            "unique_species": len({s for r in anura for s in r["labels"]}),
            "license": "CC-BY-4.0 (AnuraSet, Zenodo 8342596)",
        },
        "wabad_effor": {
            "total_overlap_4s_windows": len(effor),
            "recordings": len({r["group_id"] for r in effor}),
            "by_kind": dict(Counter(r["kind"] for r in effor)),
            "unique_species": len({s for r in effor for s in r["labels"]}),
            "license": "CC-BY-4.0 (WABAD EFFOR, Zenodo 17293588)",
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== OVERLAP AUDIO EXPANSION SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
