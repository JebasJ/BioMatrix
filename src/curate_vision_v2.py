"""Research-grade, observer-disjoint iNaturalist extension."""

import csv
import hashlib
import io
import os
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps
from scipy.fft import dctn

from .config import ROOT

_local = threading.local()

BASE = Path(os.getenv("BIOMATRIX_BASE") or ROOT)
DATA = BASE / "datasets/vision_v2"
EXP = BASE / "experiments/vision_v2"
SPECIES = [
    "Ursus thibetanus",
    "Cuon alpinus",
    "Semnopithecus priam",
    "Axis axis",
    "Bos gaurus",
    "Pavo cristatus",
    "Nilgiritragus hylocrius",
    "Macaca radiata",
    "Semnopithecus johnii",
    "Macaca silenus",
    "Melursus ursinus",
]


def fetch(url, **params):
    for attempt in range(5):
        try:
            if not hasattr(_local, "session"):
                _local.session = requests.Session()
            r = _local.session.get(
                url,
                params=params,
                timeout=25,
                headers={"User-Agent": "BioMatrix/5.1 biodiversity research"},
            )
            if r.status_code == 429:
                time.sleep(max(30, int(r.headers.get("Retry-After", 60))))
                continue
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:
            print(exc)
            if getattr(exc.response, "status_code", 0) in (403, 404):
                break
            time.sleep(2**attempt)
    raise ValueError(url)


def metadata():
    for name in SPECIES:
        rows = {}
        for place in [None] if name == SPECIES[0] else [6681, None]:
            for page in range(1, 6):
                path = EXP / f"{name}_{place}_{page}.json"
                if not path.exists():
                    time.sleep(1.2)
                    raw = fetch(
                        "https://api.inaturalist.org/v1/observations",
                        taxon_name=name,
                        quality_grade="research",
                        photos="true",
                        per_page=200,
                        page=page,
                        place_id=place,
                    )
                    result = json.loads(raw)
                    items = []
                    for obs in result["results"]:
                        t = obs.get("taxon") or {}
                        if (
                            t.get("rank") != "species"
                            or t["name"].lower() != name.lower()
                            or obs["quality_grade"] != "research"
                        ):
                            continue
                        for p in obs["photos"]:
                            if p.get("hidden") or not p.get("url"):
                                continue
                            items.append(
                                {
                                    "obs_id": obs["id"],
                                    "user_id": obs["user"]["id"],
                                    "scientific_name": name,
                                    "rank": t["rank"],
                                    "quality_grade": obs["quality_grade"],
                                    "license": p["license_code"],
                                    "attribution": p["attribution"],
                                    "place_guess": obs["place_guess"],
                                    "photo_id": p["id"],
                                    "url": p["url"].replace("/square.", "/large."),
                                    "place_id": place,
                                }
                            )
                            break
                    path.write_text(json.dumps([result["total_results"], items]))
                total, items = json.loads(path.read_text())
                rows.update({i["obs_id"]: i for i in items})
                print(
                    name, place, page, total, len(rows), len({i["user_id"] for i in rows.values()})
                )
                if total <= page * 200 or len({i["user_id"] for i in rows.values()}) >= 140:
                    break
            if len(rows) >= 165 and len({i["user_id"] for i in rows.values()}) >= 90:
                break
        (EXP / f"{name}.json").write_text(json.dumps(list(rows.values())))


def observers():
    ids = sorted(
        {
            int(r["group_id"].split(":")[1])
            for r in map(
                json.loads, Path("data/processed/bioclip2_index.jsonl").read_text().splitlines()
            )
            if r["source"] == "iNaturalist"
        }
    )
    result = {}
    for i in range(0, len(ids), 100):
        path = EXP / f"observers_{i}.json"
        if not path.exists():
            time.sleep(2)
            data = json.loads(
                fetch(
                    "https://api.inaturalist.org/v1/observations",
                    id=",".join(map(str, ids[i : i + 100])),
                    per_page=100,
                )
            )
            path.write_text(json.dumps({str(o["id"]): o["user"]["id"] for o in data["results"]}))
        result.update(json.loads(path.read_text()))
        print(i, len(result))
    if set(map(int, result)) != set(ids):
        raise ValueError("Incomplete observer IDs")
    (EXP / "observers.json").write_text(json.dumps(result))


EXTERNAL = Path.home() / ".hermes/cache/scratch/api_test_animals"


def phash(im):
    block = dctn(np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), float))[
        :8, :8
    ]
    return int.from_bytes(np.packbits(block > np.median(block)).tobytes(), "big")


def download(row):
    time.sleep(0.55)
    try:
        raw = fetch(row["url"])
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=88)
        data = out.getvalue()
        return dict(
            row,
            sha256=hashlib.sha256(data).hexdigest(),
            original_sha256=hashlib.sha256(raw).hexdigest(),
            phash=phash(Image.open(io.BytesIO(data))),
        ), data
    except (ValueError, OSError) as exc:
        print(exc)


def curate():
    frozen = set(json.loads((EXP / "observers.json").read_text()).values())
    users = frozen.copy()
    assignments = {}
    with open("data/iNaturalist/collected_images.csv", newline="") as source:
        old = list(csv.DictReader(source))
    obs = {int(r["observation_id"]) for r in old}
    photos = {int(r["photo_id"]) for r in old}
    hashes = set()
    perceptual = []
    paths = (
        set(Path("data").rglob("*.jpg"))
        | set(EXTERNAL.glob("*.jpg"))
        | {
            Path(r["path"])
            for r in map(
                json.loads, Path("data/processed/bioclip2_index.jsonl").read_text().splitlines()
            )
        }
    )
    for path in sorted(paths):
        hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
        with Image.open(path) as im:
            perceptual.append(phash(im))
    print("Checked", len(paths), "existing images")
    result = []
    with ThreadPoolExecutor(8) as pool:
        for name in SPECIES[:3] + SPECIES[-1:] + SPECIES[3:-1]:
            path = EXP / f"{name}.json"
            items = json.loads(path.read_text())
            accepted = []
            target = 100
            for item in items:
                assert (
                    item["rank"] == "species"
                    and item["scientific_name"] == name
                    and item["quality_grade"] == "research"
                )
            eligible = [
                r
                for r in items
                if r["user_id"] not in (frozen if name == "Melursus ursinus" else users)
                and r["obs_id"] not in obs
                and r["photo_id"] not in photos
            ]
            # Prefer a single record per observer, then keep repeated observers in training.
            first = {}
            for r in eligible:
                first.setdefault(r["user_id"], r)
            ordered = list(first.values()) + [r for r in eligible if first[r["user_id"]] != r]
            cache = EXP / f"{name}.jsonl"

            saved = (
                {r["obs_id"]: r for r in map(json.loads, cache.read_text().splitlines())}
                if cache.exists()
                else {}
            )

            def cached(row, saved=saved):
                p = DATA / f"{row['obs_id']}.jpg"
                if p.exists():
                    data = p.read_bytes()
                    info = saved[row["obs_id"]]
                    assert hashlib.sha256(data).hexdigest() == info["sha256"]
                    return info, data
                return download(row)

            while ordered and len(accepted) < target:
                batch = ordered[: target - len(accepted)]
                ordered = ordered[len(batch) :]
                for response in pool.map(cached, batch):
                    if not response:
                        continue
                    r, data = response
                    if (
                        r["sha256"] in hashes
                        or r["original_sha256"] in hashes
                        or any((r["phash"] ^ h).bit_count() <= 6 for h in perceptual)
                    ):
                        print("duplicate", r["obs_id"])
                        continue
                    p = DATA / f"{r['obs_id']}.jpg"
                    r["path"] = str(p)
                    if not p.exists():
                        with cache.open("a") as f:
                            print(json.dumps(r), file=f)
                        p.write_bytes(data)
                    hashes.update([r["sha256"], r["original_sha256"]])
                    perceptual.append(r["phash"])
                    obs.add(r["obs_id"])
                    photos.add(r["photo_id"])
                    users.add(r["user_id"])
                    accepted.append(r)
                    if len(accepted) % 20 == 0:
                        print(name, len(accepted))
            ids = [r["user_id"] for r in accepted]
            single = sorted({u for u in ids if ids.count(u) == 1 and u not in assignments})
            random.Random(2026).shuffle(single)
            n = max(12, round(len(ids) * 0.15))
            nval = max(0, n - len({u for u in ids if assignments.get(u) == "validation"}))
            ntest = max(0, n - len({u for u in ids if assignments.get(u) == "test"}))
            assert len(single) >= nval + ntest, (name, len(single))
            for r in accepted:
                r["split"] = assignments.setdefault(
                    r["user_id"],
                    "validation"
                    if r["user_id"] in single[:nval]
                    else "test"
                    if r["user_id"] in single[nval : nval + ntest]
                    else "train",
                )
            print(name, len(ids), len(set(ids)), n)
            result.extend(accepted)
    assert len({r["obs_id"] for r in result}) == len(result)
    (DATA / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in result))


if __name__ == "__main__":
    for directory in (DATA, EXP):
        directory.mkdir(exist_ok=True, parents=True)
    observers()
    metadata()
    curate()
