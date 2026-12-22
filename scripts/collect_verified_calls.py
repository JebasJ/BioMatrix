"""Reserve validation-passed Indian bird calls outside the local vocabulary."""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .collect_india_audio import OUT as PRIOR
    from .collect_india_audio import ROOT, STATES, URL, fetch, key, rows
else:
    from collect_india_audio import OUT as PRIOR
    from collect_india_audio import ROOT, STATES, URL, fetch, key, rows

OUT = PRIOR.parent / "verified_calls"
ARCHIVES = {
    **STATES,
    "himachalPradesh": "Himachal_Pradesh",
    "nagaland": "Nagaland",
    "assam": "Assam",
    "haryana": "Haryana",
    "jammuandKashmir": "Jammu_and_Kashmir",
    "telangana": "Telangana",
    "punjab": "Punjab",
    "andamanandNicobarIslands": "Andaman_and_Nicobar_Islands",
}


def eligible(annotations, classes):
    # Exclude the entire file on any failed annotation or possible known species.
    if any(
        r["validation"] == "0" or " ".join(r["scientific_name"].split()[:2]) in classes
        for r in annotations
    ):
        return []
    return [
        [float(r["begin_time"]), float(r["end_time"]), r["scientific_name"]]
        for r in annotations
        if r["validation"] == "1"
        and "'class': 'Aves'" in r["taxa_info"]
        and 0 <= float(r["begin_time"]) < float(r["end_time"])
    ]


def selection():
    previous = json.loads((PRIOR / "inventory.json").read_text())
    sessions = {r["session"] for r in previous.values()}
    for kind in ("A", "B"):
        sessions.update(
            key(r["media_file_name"]).rsplit("_", 1)[0]
            for r in rows(f"collected_type_{kind}_metadata.csv")
        )
    classes = set(json.loads((ROOT / "models/birdnet_metrics.json").read_text())["classes"])
    classes.add("Acritillas indica")
    boxes = defaultdict(list)
    for row in rows("type_A_annotations.csv"):
        boxes[key(row["media_file_name"])].append(row)
    items = {}
    for row in rows("type_A_metadata.csv"):
        name = key(row["media_file_name"])
        session = name.rsplit("_", 1)[0]
        state = session.split("_")[0]
        if session in sessions:
            continue
        labels = eligible(boxes[name], classes)
        if not labels:
            continue
        if state not in ARCHIVES or name in items:
            raise ValueError(f"Unexpected archive or duplicate file: {name}")
        items[name] = {
            "id": name,
            "source": URL,
            "license": "CC BY-NC 4.0",
            "state": state,
            "session": session,
            "recordist": row["author_names"],
            "annotations": labels,
        }
    return items


def lock(path, items):
    if path.exists():
        if json.loads(path.read_text()) != items:
            raise ValueError(f"Frozen inventory changed: {path.name}")
    else:
        path.write_text(json.dumps(items, sort_keys=True, indent=2) + "\n")


def main():
    items = selection()
    if not items:
        raise ValueError("No eligible independent calls")
    OUT.mkdir(exist_ok=True, parents=True)
    lock(OUT / "plan.json", items)
    print("Reserved", len(items), "recordings", flush=True)
    states = sorted({item["state"] for item in items.values()})
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda s: fetch(s, items, directory=OUT, archives=ARCHIVES), states))
    if len({v["sha256"] for v in items.values()}) != len(items):
        raise ValueError("Repeated recordings")
    lock(OUT / "inventory.json", items)
    print(len(items), "verified files", sum(r["bytes"] for r in items.values()), "bytes")


if __name__ == "__main__":
    main()
