"""Select a separate recording-level benchmark with previously unused contributors."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .collect_focal_audio import OUT as PREVIOUS
    from .collect_focal_audio import ROOT, fetch
    from .collect_india_audio import rows
    from .collect_verified_calls import lock
else:
    from collect_focal_audio import OUT as PREVIOUS
    from collect_focal_audio import ROOT, fetch
    from collect_india_audio import rows
    from collect_verified_calls import lock

OUT = PREVIOUS.parent / "focal_check"


def people(name):
    return {a.strip().casefold() for a in name.split(";")}


def select(candidates, excluded, used, limit=4):
    """Give rare species first pick of contributors. Never use model scores."""
    pools = {}
    for label, group in candidates.items():
        pools[label] = sorted(
            [
                row
                for row in group
                if len(people(row["recordist"])) == 1 and not people(row["recordist"]) & excluded
            ],
            key=lambda row: (row["country"] == "IN", row["date"], row["id"]),
            reverse=True,
        )
    chosen = []
    seen = set(excluded)
    urls = set(used)
    for name in sorted(pools, key=lambda n: (len(pools[n]), n)):
        count = 0
        for row in pools[name]:
            if row["url"] in urls or people(row["recordist"]) & seen:
                continue
            if not row["id"].isdigit() or row["species"] != name:
                raise ValueError("Invalid local occurrence cache")
            seen.update(people(row["recordist"]))
            urls.add(row["url"])
            chosen.append(row)
            count += 1
            if count == limit:
                break
    return chosen


def selection():
    previous = json.loads((PREVIOUS / "inventory.json").read_text())
    authors = {person for row in previous for person in people(row["recordist"])}
    for row in rows("type_A_metadata.csv"):
        authors.update(people(row["author_names"]))
    for row in rows("collected_type_B_metadata.csv"):
        authors.update(people(row["author_names"]))
    labels = json.loads((ROOT / "models/birdnet_metrics.json").read_text())["classes"]
    candidates = {name: json.loads((PREVIOUS / (name + ".json")).read_text()) for name in labels}
    return select(candidates, authors, {r["url"] for r in previous})


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    items = selection()
    lock(OUT / "plan.json", items)
    inventory = OUT / "inventory.json"
    targets = json.loads(inventory.read_text()) if inventory.exists() else items
    with ThreadPoolExecutor(3) as pool:
        results = [r for r in pool.map(lambda row: fetch(row, OUT, decode_m4a=True), targets) if r]
    repeats = Counter(row["pcm_sha256"] for row in results)
    records = [row for row in results if repeats[row["pcm_sha256"]] == 1]
    if not records:
        raise ValueError("No valid focal audio")
    lock(inventory, records)
    print(
        len(items),
        "selected",
        len(records),
        "verified",
        len({r["species"] for r in records}),
        "species",
    )


if __name__ == "__main__":
    main()
