"""Fetch disjoint pairs for a post-deadline research check. No model input is scored here."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.collect_india_audio import URL, fetch, key, rows
from scripts.collect_paired_audio import (
    GHATS,
    PILOT,
    local_files,
    type_a_boxes,
    unique_match,
)
from scripts.collect_paired_audio import OUT as PREVIOUS
from scripts.collect_targeted_audio import session_key
from scripts.collect_verified_calls import lock
from scripts.collect_western_ghats import BASE, download
from src.config import DATA, PROCESSED

OUT = DATA / "expansion/experiments/ghats_repair"
MEDIA = OUT / "media"


def protected_files():
    """Cover production training, open-set calibration and the separate targeted fit."""
    names = set()
    for path in (PROCESSED / "audio_index.jsonl", PROCESSED / "targeted/manifest.jsonl"):
        with path.open() as stream:
            for row in map(json.loads, stream):
                if row["split"] in {"train", "validation"} and row["source"].startswith("Western"):
                    names.add(Path(row["path"]).name)
    return names


def eligible(name, previous, protected):
    return name not in previous and all(
        session_key(name) != session_key(old) and name.split("_")[3:] != old.split("_")[3:]
        for old in protected
    )


def training_exclusions():
    held = {v["western"] for v in plan().values()}
    held.update(p.name for p in (PREVIOUS / "unseen").glob("*.flac"))
    held.update(
        n for n, p in local_files().items() if p.parent.name in {"session_check", "external_test"}
    )
    with (PROCESSED / "audio_index.jsonl").open() as stream:
        held.update(
            Path(r["path"]).name
            for r in map(json.loads, stream)
            if r["split"] in {"validation", "test"} and r["source"].startswith("Western")
        )
    return held


def plan(training=False):
    """Match dates and at least five unique boxes, ignoring species and model scores."""
    by_date = defaultdict(lambda: defaultdict(list))
    with (GHATS / "annotation.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            name = r["Filename"]
            by_date[session_key(name)[1]][name].append(
                [r["Start Time (s)"], r["End Time (s)"], r["Low Freq (Hz)"], r["High Freq (Hz)"]]
            )
    previous = set(local_files()) | PILOT | {p.name for p in (PREVIOUS / "unseen").glob("*.flac")}
    protected = training_exclusions() if training else protected_files()
    metadata = {key(r["media_file_name"]): r for r in rows("type_A_metadata.csv")}
    items = {}
    for alternate, boxes in sorted(type_a_boxes().items()):
        date = alternate.split("_")[1]
        pair = unique_match(boxes, by_date[date])
        if not pair or not eligible(pair[0], previous, protected):
            continue
        name, count = pair
        meta = metadata[alternate]
        if date != meta["recording_date"].replace("-", "") or (PREVIOUS / alternate).exists():
            raise ValueError("Repeated Type A file or conflicting date")
        items[alternate] = {
            "western": name,
            "date": date,
            "shared_boxes": count,
            "state": "tamilNadu",
            "recordist": meta["author_names"],
            "source": URL,
            "license": "CC BY-NC 4.0",
            "western_url": BASE + "soundscape_data.zip?download=1",
            "western_license": "CC BY 4.0",
            "split": "train" if training else "paired_check_only",
        }
    if not items or len({row["western"] for row in items.values()}) != len(items):
        raise ValueError("No pairs or ambiguous assignment")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true")
    training = parser.parse_args().training
    items = plan(training)
    directory = OUT / "training" if training else OUT
    media = directory / "media"
    media.mkdir(exist_ok=True, parents=True)
    lock(directory / "plan.json", items)
    print("Frozen pairs", len(items), flush=True)

    def western(row):
        name = row["western"]
        if not download(name, "soundscape_data.zip", media):
            raise OSError(f"Could not retrieve {name}")
        row["western_sha256"] = hashlib.sha256((media / name).read_bytes()).hexdigest()
        print("Verified", name, flush=True)

    def india(keys):
        batch = {k: items[k].copy() for k in keys}
        fetch("tamilNadu", batch, directory=media)
        for k, v in batch.items():
            items[k].update(v)

    names = list(items)
    with ThreadPoolExecutor(5) as pool:
        jobs = [pool.submit(india, names[i::2]) for i in range(2)]
        jobs += [pool.submit(western, row) for row in items.values()]
        for job in jobs:
            job.result()
    lock(directory / "inventory.json", items)


if __name__ == "__main__":
    main()
