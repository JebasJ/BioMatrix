"""Select weakly labelled India Ecoacoustics recordings for a separate field experiment."""

import ast
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import requests
from remotezip import RemoteZip, RemoteZipError

from scripts import collect_india_audio as india
from scripts.collect_focal_check import people
from scripts.collect_verified_calls import lock

OUT = india.OUT.parent / "india_b"
SOURCE = "https://zenodo.org/records/18927866"
ARCHIVES = {"kerala": "Kerala", "karnataka": "Karnataka", "madhyaPradesh": "Madhya_Pradesh"}
SPLITS = {"kerala": "development", "karnataka": "diagnostic", "madhyaPradesh": "holdout"}


def location(row):
    if any(row[k] in ("", "NA") for k in ("latitude", "longitude")):
        return None
    return round(float(row["latitude"]), 4), round(float(row["longitude"]), 4)


def prior_sources():
    previous = [
        row for kind in ("A", "B") for row in india.rows(f"collected_type_{kind}_metadata.csv")
    ]
    earlier = set()
    for name in ("india_a", "verified_calls", "paired_tamil_nadu"):
        earlier.update(json.loads((OUT.parent / name / "inventory.json").read_text()))
    earlier.update(json.loads((OUT.parent / "frog_check/inventory.json").read_text())["timed"])
    previous.extend(
        r for r in india.rows("type_A_metadata.csv") if india.key(r["media_file_name"]) in earlier
    )
    authors = {p for r in previous for p in people(r["author_names"])}
    for name in ("focal", "focal_check", "discovery_check", "frog_check"):
        items = json.loads((OUT.parent / name / "inventory.json").read_text())
        for r in items["focal"] if name == "frog_check" else items:
            authors.update(people(r["recordist"]))
    return (
        {india.key(r["media_file_name"]).rsplit("_", 1)[0] for r in previous},
        {location(r) for r in previous},
        authors,
    )


def label(row):
    species = " ".join(row["scientific_name"].split()[:2])
    return "Iole indica" if species == "Acritillas indica" else species


def sample_by_label(items, limit):
    """Prefer validated and geographically varied files, one per label and site-day."""
    selected = {}
    counts = Counter()
    for item in sorted(items, key=lambda r: (not r["validated"], r["id"])):
        key = (item["site"], item["session"], tuple(item["labels"]))
        selected.setdefault(key, item)
    by_visit = Counter()

    visits = []
    for item in selected.values():
        key = (item["site"], tuple(item["labels"]))
        by_visit[key] += 1
        visits.append((by_visit[key], not item["validated"], item["id"], item))

    for *_, row in sorted(visits):
        if any(counts[lbl] >= limit for lbl in row["labels"]):
            continue
        counts.update(row["labels"])
        yield row


def select(rows, classes, previous):
    sessions, sites, authors = previous
    grouped = defaultdict(list)
    for row in rows:
        name = india.key(row["media_file_name"])
        if name.split("_")[0] in ARCHIVES:
            grouped[name].append(row)
    coords = sorted(
        {location(r) for rows in grouped.values() for r in rows if location(r) is not None}
    )
    candidates = defaultdict(list)
    for name, records in sorted(grouped.items()):
        state, date, _ = name.split("_")
        session = f"{state}_{date}"
        r = records[0]
        if (
            location(r) is None
            or session in sessions
            or location(r) in sites
            or any(t["validation"] == "0" for t in records)
            or len(
                {
                    (location(t), t["author_names"], t["recording_date"], t["media_info"])
                    for t in records
                }
            )
            != 1
            or not 3 <= ast.literal_eval(r["media_info"])["media_length_seconds"] <= 45
        ):
            continue
        names = sorted({label(t) for t in records})
        known = sorted(classes.intersection(names))
        # Same-region distractors from related genera without labelled local species.
        if not known and (
            state != "madhyaPradesh"
            or len(names) != 1
            or names[0].split()[0] not in {n.split()[0] for n in classes}
            or "'class': 'Aves'" not in r["taxa_info"]
        ):
            continue
        repeated = bool(authors.intersection(people(r["author_names"])))
        if SPLITS[state] == "holdout" and repeated:
            continue
        candidates[state, bool(known)].append(
            {
                "id": name,
                "session": session,
                "site": coords.index(location(r)),
                "state": state,
                "split": SPLITS[state],
                "labels": known or names,
                "all_labels": names,
                "local": bool(known),
                "prior_contributor": repeated,
                "validated": all(t["validation"] == "1" for t in records),
                "source": SOURCE,
                "license": "CC BY-NC 4.0",
            }
        )
    return {
        r["id"]: r
        for (_, known), items in candidates.items()
        for r in sample_by_label(items, 20 if known else 8)
    }


def selection():
    path = india.DATA / "type_B_metadata.csv"
    if hashlib.md5(path.read_bytes()).hexdigest() != "05bd404bca48ae247cac0d4eba99c43f":
        raise ValueError("Type B metadata changed")
    classes = set(json.loads((india.ROOT / "models/birdnet_metrics.json").read_text())["classes"])
    metadata = list(india.rows(path.name))
    plan = select(metadata, classes, prior_sources())
    groups = defaultdict(set)
    sites = defaultdict(set)
    for row in metadata:
        rec = plan.get(india.key(row["media_file_name"]))
        if rec:
            groups[rec["split"]].update(people(row["author_names"]))
            sites[rec["split"]].add(rec["site"])
    for values in (groups, sites):
        if sum(map(len, values.values())) != len(set().union(*values.values())):
            raise ValueError("Site or contributor spans Type B partitions")
    return plan


def collect_shard(state, items):
    url = f"{SOURCE}/files/audio_typeB_{ARCHIVES[state]}.zip?download=1"
    for attempt in range(5):
        try:
            with RemoteZip(
                url, timeout=55, initial_buffer_size=1048576, fetcher=india.ChunkFetcher
            ) as archive:
                lookup = defaultdict(list)
                for z in archive.infolist():
                    if not z.is_dir() and not z.filename.startswith("__MACOSX"):
                        lookup[india.key(z.filename)].append(z)
                for rec in items:
                    name = rec["id"]
                    members = lookup[name]
                    if len({(z.file_size, z.CRC) for z in members}) != 1:
                        raise ValueError(f"Missing or conflicting copies for {name}")
                    member = min(members, key=lambda z: z.filename)
                    path = OUT / name
                    if not path.exists():
                        data = archive.read(member)
                        temp = path.with_suffix(".part")
                        temp.write_bytes(data)
                        # Some extensionless members contain AAC. Decode during the offline audit.
                        temp.replace(path)
                    content = path.read_bytes()
                    if len(content) != member.file_size or crc32(content) != member.CRC:
                        raise ValueError(f"Changed recording {name}")
                    rec.update(
                        archive=url,
                        member=member.filename,
                        bytes=len(content),
                        sha256=hashlib.sha256(content).hexdigest(),
                    )
                print(state, len(items), "verified", flush=True)
                return
        except (
            requests.RequestException,
            RemoteZipError,
            india.BadZipFile,
            OSError,
            RuntimeError,
        ) as exc:
            print("Retry", state, str(exc)[:120], flush=True)
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = selection()
    lock(OUT / "plan.json", items)
    print("Planned", Counter(r["state"] for r in items.values()), flush=True)
    with ThreadPoolExecutor(5) as pool:
        tasks = []
        for state, shards in (("kerala", 2), ("madhyaPradesh", 2), ("karnataka", 1)):
            rows = [r for r in items.values() if r["state"] == state]
            tasks.extend(pool.submit(collect_shard, state, rows[i::shards]) for i in range(shards))
        for task in tasks:
            task.result()
    lock(OUT / "inventory.json", items)
    print("Collected", len(items), sum(r["bytes"] for r in items.values()), "bytes")


if __name__ == "__main__":
    main()
