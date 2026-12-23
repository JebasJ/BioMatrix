"""Collect multi-site timed Indian frog soundscapes outside BirdNET's vocabulary."""

import ast
import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import requests
import soundfile as sf
from remotezip import RemoteZip, RemoteZipError

from scripts import collect_frog_check as frogs
from scripts import collect_india_audio as india
from scripts.collect_perch import DESTINATION as PERCH
from scripts.collect_verified_calls import ARCHIVES, lock

OUT = india.OUT.parent / "field_frogs"
META_MD5 = "5f9a4c6289eeea82c39e401367ab210e"
ANN_MD5 = "caa4f3ab785288cd18dc263e26cf245f"
LIMIT = 6


def perch_vocabulary():
    with (PERCH / "labels.csv").open(newline="") as stream:
        return {row[0].strip() for row in csv.reader(stream) if row and row[0] != "inat2024_fsd50k"}


def location(row):
    if any(row[k] in ("", "NA") for k in ("latitude", "longitude")):
        return None
    return round(float(row["latitude"]), 4), round(float(row["longitude"]), 4)


def prior_keys():
    used = {
        india.key(r["media_file_name"])
        for kind in ("A", "B")
        for r in india.rows(f"collected_type_{kind}_metadata.csv")
    }
    for name in ("india_a", "verified_calls", "paired_tamil_nadu"):
        used.update(json.loads((OUT.parent / name / "inventory.json").read_text()))
    used.update(json.loads((OUT.parent / "frog_check/inventory.json").read_text())["timed"])
    return used


def paired_timed_species():
    """Species with an earlier timed field recording. The evaluator checks GPS availability."""
    species = set()
    frog_timed = json.loads((OUT.parent / "frog_check/inventory.json").read_text())["timed"]
    species.update(r["species"] for r in frog_timed.values())
    verified = json.loads((OUT.parent / "verified_calls/inventory.json").read_text())
    for row in india.rows("type_A_annotations.csv"):
        if row["validation"] == "0" or india.key(row["media_file_name"]) not in verified:
            continue
        if "'order': 'Anura'" in row["taxa_info"]:
            species.add(" ".join(row["scientific_name"].split()[:2]))
    return species


def candidate_pool(metadata, annotations, used, bn_vocab):
    """Group pure single-species Anura recordings absent from BirdNET's exact names."""
    by_file = defaultdict(list)
    all_species = defaultdict(set)
    for row in annotations:
        if row["validation"] == "0":
            continue
        name = india.key(row["media_file_name"])
        sp = " ".join(row["scientific_name"].split()[:2])
        if sp:
            all_species[name].add(sp)
        if "'order': 'Anura'" in row["taxa_info"] and " " in sp:
            by_file[name].append(row)

    coords = sorted({location(r) for r in metadata if location(r) is not None})
    candidates = defaultdict(list)
    for row in metadata:
        name = india.key(row["media_file_name"])
        state = name.split("_")[0]
        events = by_file.get(name, [])
        loc = location(row)
        if (
            state not in ARCHIVES
            or name in used
            or not events
            or loc is None
            or len(all_species[name]) != 1
        ):
            continue
        sp = next(iter(all_species[name]))
        if sp in bn_vocab:
            continue
        info = ast.literal_eval(events[0]["taxa_info"])
        media = ast.literal_eval(row["media_info"])
        dur = float(media["media_length_seconds"])
        if dur > 650:
            continue
        boxes = []
        wins180 = set()
        for ev in events:
            a, b = float(ev["begin_time"]), float(ev["end_time"])
            lo, hi = float(ev["low_freq"]), float(ev["high_freq"])
            boxes.append([a, b, lo, hi, sp])
            mid = (a + b) / 2
            if 0 <= a < b and 0 <= mid < 180:
                wins180.add(int(mid // 4))
        if len(wins180) < 2:
            continue
        candidates[sp].append(
            {
                "id": name,
                "species": sp,
                "key": int(info["speciesKey"]),
                "state": state,
                "session": name.rsplit("_", 1)[0],
                "date": row["recording_date"],
                "site": coords.index(loc),
                "recordist": row["author_names"],
                "duration": dur,
                "expected_mb": float(media["byte_size_Mb"]),
                "validated": all(ev["validation"] == "1" for ev in events),
                "source": india.URL,
                "license": "CC BY-NC 4.0",
                "boxes": sorted(boxes),
            }
        )
    return candidates


def select(candidates, synonyms, bn_vocab, perch_vocab, paired_species, limit=LIMIT):
    """Select globally disjoint GPS sites and per-species disjoint dates."""
    eligible = {}
    for sp, items in candidates.items():
        key = str(items[0]["key"])
        names = {sp, *synonyms[key]}
        if names & bn_vocab:
            continue
        site_count = len({r["site"] for r in items}) + (1 if sp in paired_species else 0)
        if site_count < 2:
            continue
        in_perch = bool(names & perch_vocab)
        eligible[sp] = [
            {**r, "in_birdnet": False, "in_perch": in_perch}
            for r in sorted(items, key=lambda x: (not x["validated"], x["expected_mb"], x["id"]))
        ]
    # Allocate rarer species first so each species receives globally unique sites.
    order = sorted(eligible, key=lambda sp: (len({r["site"] for r in eligible[sp]}), sp))
    used_sites = set()
    chosen = {}
    for sp in order:
        used_dates = set()
        picked = 0
        for rec in eligible[sp]:
            if rec["site"] in used_sites or rec["date"] in used_dates or rec["id"] in chosen:
                continue
            used_sites.add(rec["site"])
            used_dates.add(rec["date"])
            chosen[rec["id"]] = rec
            picked += 1
            if picked >= limit:
                break
    return chosen


def load_synonyms(candidates, offline_only=False):
    path = OUT / "synonyms.json"
    if path.exists():
        saved = json.loads(path.read_text())
    else:
        saved = {}
    keys = sorted({str(items[0]["key"]) for items in candidates.values()})
    missing = [k for k in keys if k not in saved]
    if missing:
        if offline_only:
            raise ValueError(f"Missing cached synonyms: {missing}")
        for k in missing:
            saved[k] = frogs.aliases(int(k))
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, sort_keys=True, indent=2) + "\n")
    return saved


def selection(offline_only=False):
    if hashlib.md5((india.DATA / "type_A_metadata.csv").read_bytes()).hexdigest() != META_MD5:
        raise ValueError("Type A metadata changed")
    if hashlib.md5((india.DATA / "type_A_annotations.csv").read_bytes()).hexdigest() != ANN_MD5:
        raise ValueError("Type A annotations changed")
    bn_vocab = frogs.vocabulary()
    perch_vocab = perch_vocabulary()
    metadata = list(india.rows("type_A_metadata.csv"))
    annotations = list(india.rows("type_A_annotations.csv"))
    candidates = candidate_pool(metadata, annotations, prior_keys(), bn_vocab)
    synonyms = load_synonyms(candidates, offline_only=offline_only)
    plan = select(candidates, synonyms, bn_vocab, perch_vocab, paired_timed_species())
    if len({r["site"] for r in plan.values()}) != len(plan):
        raise ValueError("Shared GPS site across field frog recordings")
    return plan


def collect_shard(state, items):
    url = f"{india.URL}/files/audio_typeA_{ARCHIVES[state]}.zip?download=1"
    for attempt in range(5):
        try:
            with RemoteZip(
                url, timeout=80, initial_buffer_size=262144, fetcher=india.ChunkFetcher
            ) as archive:
                lookup = defaultdict(list)
                for z in archive.infolist():
                    if not z.is_dir() and not z.filename.startswith("__MACOSX"):
                        lookup[india.key(z.filename)].append(z)
                for rec in items:
                    name = rec["id"]
                    members = lookup[name]
                    if len(members) != 1:
                        raise ValueError(f"{name} has {len(members)} matching members")
                    member = members[0]
                    path = OUT / name
                    if not path.is_file():
                        blob = archive.read(member)
                        temp = path.with_suffix(".partial")
                        temp.write_bytes(blob)
                        sf.info(str(temp))
                        os.replace(temp, path)
                    content = path.read_bytes()
                    if len(content) != member.file_size or crc32(content) != member.CRC:
                        raise ValueError(f"Archive integrity failure for {name}")
                    rec.update(
                        archive=url,
                        member=member.filename,
                        bytes=len(content),
                        sha256=hashlib.sha256(content).hexdigest(),
                    )
                print("Verified", state, len(items), flush=True)
                return
        except (
            requests.RequestException,
            RemoteZipError,
            india.BadZipFile,
            OSError,
            RuntimeError,
        ) as exc:
            print("Retry", state, type(exc).__name__, str(exc)[:120], flush=True)
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = selection(offline_only=False)
    lock(OUT / "plan.json", items)
    print(
        "Planned",
        len(items),
        "files,",
        Counter(r["species"] for r in items.values()),
        flush=True,
    )
    with ThreadPoolExecutor(4) as pool:
        tasks = []
        for state in sorted({r["state"] for r in items.values()}):
            rows = [r for r in items.values() if r["state"] == state]
            shards = 3 if state == "kerala" else 1
            tasks.extend(pool.submit(collect_shard, state, rows[i::shards]) for i in range(shards))
        for task in tasks:
            task.result()
    if len({r["sha256"] for r in items.values()}) != len(items):
        raise ValueError("Duplicate recording bytes")
    lock(OUT / "inventory.json", items)
    print("Collected", len(items), sum(r["bytes"] for r in items.values()), "bytes")


if __name__ == "__main__":
    main()
