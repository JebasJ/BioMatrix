"""Collect a capped development sample by intersecting AnimalCLAP IDs with GBIF media."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

from .collect_focal_audio import LICENSE, MEDIA, ROOT, fetch
from .collect_focal_audio import OUT as FOCAL
from .collect_focal_check import people
from .collect_india_audio import rows
from .collect_verified_calls import lock

OUT = FOCAL.parent / "animalclap"
INDEX = OUT.parents[1] / "experiments/animalclap_metadata/candidates.csv"
INDEX_SHA = "0bc47405e9a5c79b6c6f65fdbc0a2c88ae3e5c0c7d5a57076c747068ba7b876f"


def source_id(record):
    link = record["source"] or ""
    if link.startswith("https://data.biodiversitydata.nl/xeno-canto/observation/XC"):
        return "xc", link.rsplit("XC", 1)[1]
    if link.startswith("https://www.inaturalist.org/observations/"):
        return "inat", link.rsplit("/", 1)[1]
    return None


def select(candidates, media, excluded, limit=8):
    """Require names and source IDs to agree. Never pick a file using model scores."""
    index = {(r["source"], r["recording_id"]): r for r in candidates}
    pools = defaultdict(list)
    for row in media:
        entry = index.get(source_id(row))
        url = urlparse(row["url"])
        names = people(row["recordist"])
        if (
            not entry
            or entry["species"] != row["species"]
            or entry["license"] not in {"CC0", "CC-BY", "CC-BY-SA", "CC-BY-NC", "CC-BY-NC-SA"}
            or not LICENSE.fullmatch(row["license"])
            or url.scheme != "https"
            or url.hostname not in MEDIA
            or not row["id"].isdigit()
            or len(names) != 1
            or "" in names
            or names & excluded
        ):
            continue
        pools[row["species"]].append({**row, "animalclap_license": entry["license"]})
    selected = []
    seen = set()
    authors = set(excluded)
    for name in sorted(pools, key=lambda s: (len(pools[s]), s)):
        count = 0
        for row in sorted(pools[name], key=lambda r: (r["country"] != "IN", r["id"])):
            key = source_id(row)
            names = people(row["recordist"])
            if key in seen or authors & names:
                continue
            seen.add(key)
            authors.update(names)
            selected.append(row)
            count += 1
            if count == limit:
                break
    return selected


def selection():
    if hashlib.sha256(INDEX.read_bytes()).hexdigest() != INDEX_SHA:
        raise ValueError("Expected the frozen AnimalCLAP training candidate index")
    with INDEX.open(newline="") as stream:
        candidates = list(csv.DictReader(stream))
    names = json.loads((ROOT / "models/birdnet_metrics.json").read_text())["classes"]
    media = [r for n in names for r in json.loads((FOCAL / f"{n}.json").read_text())]
    excluded = set()
    for group in ("focal", "focal_check", "discovery_check", "frog_check"):
        prior = json.loads((OUT.parent / group / "inventory.json").read_text())
        for r in prior["focal"] if group == "frog_check" else prior:
            excluded.update(people(r["recordist"]))
    for kind in ("A", "B"):
        for r in rows(f"type_{kind}_metadata.csv"):
            excluded.update(people(r["author_names"]))
    return select(candidates, media, excluded)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    plan = selection()
    lock(OUT / "plan.json", plan)
    print("Planned", len(plan), Counter(r["species"] for r in plan), flush=True)
    inventory = OUT / "inventory.json"
    frozen = json.loads(inventory.read_text()) if inventory.exists() else None
    wanted = {r["id"] for r in frozen} if frozen is not None else {r["id"] for r in plan}
    targets = [r for r in plan if r["id"] in wanted]
    with ThreadPoolExecutor(3) as pool:
        results = [r for r in pool.map(lambda r: fetch(r, OUT, decode_m4a=True), targets) if r]
    counts = Counter(r["pcm_sha256"] for r in results)
    kept = [r for r in results if counts[r["pcm_sha256"]] == 1]
    if not kept:
        raise ValueError("No usable media")
    lock(inventory, kept)
    print("Decoded", len(results), "Unique", len(kept), Counter(r["species"] for r in kept))


if __name__ == "__main__":
    main()
