"""Collect Indian frog calls outside the frozen BirdNET vocabulary for evaluation."""

import ast
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests

from scripts import collect_discovery_check as birds
from scripts import collect_india_audio as india
from scripts.collect_focal_audio import HEADERS, candidate, fetch
from scripts.collect_verified_calls import lock

OUT = birds.OUT.parent / "frog_check"
LABELS = india.ROOT / "models/birdnet/acoustic-models/v3.0/pt/labels/en_us.txt"
BASE = "https://api.gbif.org/v1"


def vocabulary():
    return {line.split("_", 1)[0] for line in LABELS.read_text().splitlines()}


def page(endpoint, **params):
    for attempt in range(3):
        try:
            r = requests.get(
                f"{BASE}/{endpoint}", headers=HEADERS, timeout=40, params={**params, "limit": 300}
            )
            r.raise_for_status()
            data = r.json()
            if not data["endOfRecords"]:
                raise ValueError(f"Truncated metadata at {endpoint}")
            return data["results"]
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(3)


def aliases(key):
    names = set()
    for row in page(f"species/{key}/synonyms"):
        if row["acceptedKey"] != key or not row.get("canonicalName"):
            raise ValueError("Inconsistent synonym record")
        names.add(row["canonicalName"])
    return sorted(names)


def exclusions():
    authors, urls, digests = birds.exclusions()
    for filename in ("plan.json", "inventory.json"):
        for row in json.loads((birds.OUT / filename).read_text()):
            authors.update(birds.people(row["recordist"]))
            urls.add(row["url"])
            if "pcm_sha256" in row:
                digests.add(row["pcm_sha256"])
    return authors, urls, digests


def contributors(rows):
    names = defaultdict(set)
    for row in rows:
        names[row["species"]].add(row["recordist"].strip().casefold())
    return names


def targets():
    authors, urls, _ = exclusions()
    urls = {u.partition("?")[0] for u in urls}
    result = []
    for item in page("occurrence/search", taxonKey=952, country="IN", mediaType="Sound"):
        n = item.get("species")
        if not n or item.get("order") != "Anura" or item.get("countryCode") != "IN":
            continue
        row = candidate(item, n, n)
        if (
            row
            and row["id"].isdigit()
            and birds.single_contributor(row["recordist"])
            and not birds.people(row["recordist"]) & authors
            and row["url"].partition("?")[0] not in urls
        ):
            result.append({**row, "key": item["speciesKey"]})
    support = contributors(result)
    return sorted([r for r in result if len(support[r["species"]]) >= 2], key=lambda r: r["id"])


def field_targets():
    """Reserve only single-species files with validated amphibian annotations."""
    by_file = defaultdict(list)
    for row in india.rows("type_A_annotations.csv"):
        by_file[india.key(row["media_file_name"])].append(row)
    prior = set()
    for folder in (india.OUT, birds.VERIFIED):
        prior.update(
            r["session"] for r in json.loads((folder / "inventory.json").read_text()).values()
        )
    for kind in ("A", "B"):
        prior.update(
            india.key(r["media_file_name"]).rsplit("_", 1)[0]
            for r in india.rows(f"collected_type_{kind}_metadata.csv")
        )
    results = {}
    for name, events in by_file.items():
        session = name.rsplit("_", 1)[0]
        if session in prior or not all(
            r["validation"] == "1" and "'order': 'Anura'" in r["taxa_info"] for r in events
        ):
            continue
        if len({r["scientific_name"] for r in events}) != 1:
            continue
        info = ast.literal_eval(events[0]["taxa_info"])
        if info["canonicalName"] != events[0]["scientific_name"]:
            raise ValueError("Taxon mismatch")
        results[name] = {
            "species": info["canonicalName"],
            "key": info["speciesKey"],
            "state": name.split("_")[0],
            "session": session,
            "id": name,
            "source": india.URL,
            "license": "CC BY-NC 4.0",
            "events": sorted([float(r["begin_time"]), float(r["end_time"])] for r in events),
        }
    return results


def has_channel(row, synonyms, labels):
    names = {row["species"], *synonyms[str(row["key"])]}
    return bool(names.intersection(labels))


def selection(rows, field, synonyms, labels):
    chosen = [r for r in rows if not has_channel(r, synonyms, labels)]
    timed = {n: r for n, r in field.items() if not has_channel(r, synonyms, labels)}
    if not chosen or not timed:
        raise ValueError("Missing evaluation cohort")
    return {"focal": chosen, "timed": timed}


def retain(decoded, previous):
    """Keep one recording per species and contributor. Drop all PCM duplicates."""
    counts = Counter(r["pcm_sha256"] for r in decoded if r)
    kept = {}
    used = set()
    for r in sorted((r for r in decoded if r), key=lambda r: (r["date"], r["id"]), reverse=True):
        digest = r["pcm_sha256"]
        key = (r["species"], r["recordist"].strip().casefold())
        url = r["url"].partition("?")[0]
        if digest in previous or counts[digest] != 1 or key in kept or url in used:
            continue
        kept[key] = r
        used.add(url)
    support = contributors(kept.values())
    return sorted(
        [r for r in kept.values() if len(support[r["species"]]) >= 2], key=lambda r: r["id"]
    )


def frozen_plan():
    metadata = json.loads((OUT / "metadata.json").read_text())
    if metadata["labels_sha256"] != hashlib.sha256(LABELS.read_bytes()).hexdigest():
        raise ValueError("BirdNET vocabulary changed")
    authors, urls, _ = exclusions()
    urls = {u.partition("?")[0] for u in urls}
    rows = metadata["candidates"]
    if len({r["id"] for r in rows}) != len(rows) or any(
        not r["id"].isdigit()
        or r["country"] != "IN"
        or not birds.single_contributor(r["recordist"])
        or birds.people(r["recordist"]) & authors
        or r["url"].partition("?")[0] in urls
        for r in rows
    ):
        raise ValueError("Repeated or ineligible focal source")
    return selection(rows, field_targets(), metadata["synonyms"], vocabulary())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        if not (OUT / "metadata.json").exists():
            focal = targets()
            field = field_targets()
            keys = sorted({r["key"] for r in [*focal, *field.values()]})
            synonyms = dict(zip(map(str, keys), pool.map(aliases, keys), strict=True))
            lock(
                OUT / "metadata.json",
                {
                    "candidates": focal,
                    "synonyms": synonyms,
                    "labels_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(),
                },
            )
        plan = frozen_plan()
        lock(OUT / "plan.json", plan)
        print("Planned", len(plan["focal"]), len(plan["timed"]), flush=True)
        inventory = OUT / "inventory.json"
        rows = plan["focal"]
        if inventory.exists():
            retained = {r["id"] for r in json.loads(inventory.read_text())["focal"]}
            rows = [r for r in rows if r["id"] in retained]
        field = plan["timed"]
        tasks = [
            pool.submit(india.fetch, state, field, directory=OUT)
            for state in sorted({r["state"] for r in field.values()})
        ]
        decoded = list(pool.map(lambda r: fetch(r, OUT, decode_m4a=True), rows))
        for task in tasks:
            task.result()
    kept = retain(decoded, exclusions()[2])
    if len(contributors(kept)) < 2 or set(contributors(kept)) != set(contributors(plan["focal"])):
        raise ValueError("Insufficient recurrent species")
    lock(inventory, {"focal": kept, "timed": field})
    print("Retained", Counter(r["species"] for r in kept), len(field), "timed files")


if __name__ == "__main__":
    main()
