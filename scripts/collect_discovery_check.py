"""Collect unfamiliar GBIF recordings for external discovery evaluation only."""

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

if __package__:
    from .collect_focal_audio import HEADERS, candidate, fetch
    from .collect_focal_audio import OUT as FOCAL
    from .collect_focal_check import OUT as PRIOR
    from .collect_focal_check import people
    from .collect_india_audio import rows
    from .collect_verified_calls import OUT as VERIFIED
    from .collect_verified_calls import lock
else:
    from collect_focal_audio import HEADERS, candidate, fetch
    from collect_focal_audio import OUT as FOCAL
    from collect_focal_check import OUT as PRIOR
    from collect_focal_check import people
    from collect_india_audio import rows
    from collect_verified_calls import OUT as VERIFIED
    from collect_verified_calls import lock

OUT = FOCAL.parent / "discovery_check"


def search(name):
    path = OUT / f"{name}.json"
    if not path.exists():
        for attempt in range(3):
            try:
                response = requests.get(
                    "https://api.gbif.org/v1/occurrence/search",
                    headers=HEADERS,
                    params={"scientificName": name, "mediaType": "Sound", "limit": 150},
                    timeout=25,
                )
                response.raise_for_status()
                matches = [
                    r for item in response.json()["results"] if (r := candidate(item, name, name))
                ]
                lock(path, matches)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5)
    return json.loads(path.read_text())


def labels():
    records = json.loads((VERIFIED / "inventory.json").read_text())
    return sorted({a[2] for r in records.values() for a in r["annotations"]})


def exclusions():
    prior = [
        r
        for folder in (FOCAL, PRIOR)
        for name in ("inventory.json", "plan.json")
        for r in json.loads((folder / name).read_text())
    ]
    authors = {person for row in prior for person in people(row["recordist"])}
    for kind in ("A", "B"):
        for row in rows(f"type_{kind}_metadata.csv"):
            authors.update(people(row["author_names"]))
    return authors, {r["url"] for r in prior}, {r["pcm_sha256"] for r in prior if "pcm_sha256" in r}


def select(groups, excluded, used, species_count=12, limit=12):
    """Rank species by eligible contributors, then allocate scarce pools first each round."""
    seen = set(excluded) | {"", "unknown", "anonymous", "na"}
    urls = {url.partition("?")[0] for url in used}
    pools = {}
    for label, group in groups.items():
        pool = [
            r
            for r in group
            if len(people(r["recordist"])) == 1
            and not people(r["recordist"]) & seen
            and r["url"].partition("?")[0] not in urls
        ]
        pools[label] = sorted(
            pool, key=lambda r: (r["country"] == "IN", r["date"], r["id"]), reverse=True
        )
    counts = {
        k: len({r["recordist"].strip().casefold() for r in pool}) for k, pool in pools.items()
    }
    chosen = sorted(pools, key=lambda k: (-counts[k], k))[:species_count]
    if len(chosen) != species_count:
        raise ValueError("Insufficient species")
    plan = []
    ids = set()
    for _ in range(limit):
        for label in sorted(chosen, key=lambda k: (counts[k], k)):
            for row in pools[label]:
                author = people(row["recordist"])
                url = row["url"].partition("?")[0]
                if author & seen or url in urls or row["id"] in ids:
                    continue
                if not row["id"].isdigit() or row["species"] != label:
                    raise ValueError("Invalid occurrence")
                plan.append(row)
                ids.add(row["id"])
                seen.update(author)
                urls.add(url)
                break
            else:
                raise ValueError(f"Could not fill pool for {label}")
    return plan


def selection():
    excluded, used, _ = exclusions()
    return select({label: search(label) for label in labels()}, excluded, used)


def single_contributor(name):
    """Drop placeholder and joint credits during quality control, before evaluation."""
    text = name.strip().casefold()
    return text not in {"", "?", "name", "unknown", "anonymous", "na"} and not any(
        part in text for part in (";", "&", " and ")
    )


def retain(plan, results, previous, minimum=8, limit=10):
    """Drop all copies of duplicates and retain the earliest eligible rows in plan order."""
    counts = Counter(r["pcm_sha256"] for r in results if r)
    kept = []
    support = Counter()
    for item, row in zip(plan, results, strict=True):
        if row is None:
            continue
        if any(row[k] != v for k, v in item.items()):
            raise ValueError("Unexpected recording metadata")
        digest = row["pcm_sha256"]
        label = row["species"]
        if (
            not single_contributor(row["recordist"])
            or digest in previous
            or counts[digest] > 1
            or support[label] >= limit
        ):
            continue
        support[label] += 1
        kept.append(row)
    if any(support[item["species"]] < minimum for item in plan):
        raise ValueError(f"Insufficient recordings: {support}")
    return kept


def verify_subset(plan, targets):
    ids = {r["id"] for r in targets}
    planned = [p for p in plan if p["id"] in ids]
    if (
        {p["species"] for p in plan} != {r["species"] for r in targets}
        or len(planned) != len(targets)
        or any(
            any(r.get(k) != v for k, v in p.items()) for p, r in zip(planned, targets, strict=True)
        )
    ):
        raise ValueError("Frozen inventory differs from plan")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = selection()
    lock(OUT / "plan.json", plan)
    print("Plan", Counter(r["species"] for r in plan), flush=True)
    dest = OUT / "inventory.json"
    targets = json.loads(dest.read_text()) if dest.exists() else plan
    verify_subset(plan, targets)
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda r: fetch(r, OUT, decode_m4a=True), targets))
    _, _, previous = exclusions()
    kept = retain(targets, results, previous)
    lock(dest, kept)
    print(
        len(kept),
        "verified",
        sum(r["bytes"] for r in kept),
        "bytes",
        Counter(r["species"] for r in kept),
    )


if __name__ == "__main__":
    main()
