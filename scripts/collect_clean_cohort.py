"""Exhaustively collect all unique Western Ghats <-> India Ecoacoustics Type A pairs."""

import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from scripts.collect_india_audio import URL, fetch, key, rows
from scripts.collect_paired_audio import (
    GHATS,
    local_files,
    shared_boxes,
)
from scripts.collect_paired_audio import OUT as PAIRED_OUT
from scripts.collect_targeted_audio import session_key
from scripts.collect_verified_calls import lock
from scripts.collect_western_ghats import BASE, download
from src.config import DATA, PROCESSED, ROOT

OUT = DATA / "expansion/datasets/clean_aligned"
MEDIA = OUT / "media"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def existing_local_media():
    """Index already-downloaded Western Ghats and Type A files to avoid redundant downloads."""
    wg = dict(local_files())
    for extra in (
        PAIRED_OUT / "unseen",
        DATA / "expansion/experiments/ghats_repair/media",
        DATA / "expansion/experiments/ghats_repair/training/media",
        MEDIA,
    ):
        if extra.exists():
            for p in extra.glob("WGH_*.flac"):
                wg.setdefault(p.name, p)
    ta = {}
    for folder in (
        PAIRED_OUT,
        DATA / "expansion/experiments/ghats_repair/media",
        DATA / "expansion/experiments/ghats_repair/training/media",
        DATA / "expansion/datasets/india_a",
        MEDIA,
    ):
        if folder.exists():
            for p in folder.iterdir():
                if p.is_file() and "_" in p.name and not p.suffix:
                    ta.setdefault(p.name, p)
    return wg, ta


def split_context():
    """Record every Western Ghats file, site-date, and timestamp across prior splits."""
    file_split = {}
    sessions_by_split = defaultdict(set)
    times_by_split = defaultdict(set)
    for manifest in (PROCESSED / "audio_index.jsonl", PROCESSED / "targeted/manifest.jsonl"):
        if not manifest.exists():
            continue
        for row in map(json.loads, manifest.read_text().splitlines()):
            if not row["source"].startswith("Western"):
                continue
            name = Path(row["path"]).name
            sp = row["split"]
            file_split.setdefault(name, sp)
            sessions_by_split[sp].add(session_key(name))
            times_by_split[sp].add(tuple(name.split("_")[3:]))
    for name, path in local_files().items():
        sp = file_split.get(name, path.parent.name)
        file_split.setdefault(name, sp)
        sessions_by_split[sp].add(session_key(name))
        times_by_split[sp].add(tuple(name.split("_")[3:]))
    return file_split, sessions_by_split, times_by_split


def classify_pair(wg_name, file_split, sessions_by_split, times_by_split):
    """Assign each pair a strict zero-leakage cohort role based only on WG metadata."""
    if wg_name in file_split:
        sp = file_split[wg_name]
        if sp == "test":
            return "original_test_pair"
        if sp == "validation":
            return "original_val_pair"
        if sp in ("train", "targeted", "audio", "audio_extra"):
            return "original_train_pair"
        if sp in ("session_check", "external_test"):
            return "reserved_or_additional_pair"
    sd = session_key(wg_name)
    tm = tuple(wg_name.split("_")[3:])
    train_splits = ("train", "targeted", "audio", "audio_extra")
    in_train = any(sd in sessions_by_split[s] or tm in times_by_split[s] for s in train_splits)
    in_val = sd in sessions_by_split["validation"] or tm in times_by_split["validation"]
    in_eval = any(
        sd in sessions_by_split[s] or tm in times_by_split[s]
        for s in ("test", "session_check", "external_test")
    )
    if in_val:
        return "overlap_val_session"
    if in_train and in_eval:
        return "overlap_train_and_eval"
    if in_train:
        return "overlap_train_session"
    if in_eval:
        return "eval_session_pair"
    return "unseen_eval_pair"


def exhaustive_plan():
    """Find every unique same-date box match between WG annotation.csv and Type A."""
    wg_by_date = defaultdict(lambda: defaultdict(list))
    with (GHATS / "annotation.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            name = r["Filename"]
            wg_by_date[session_key(name)[1]][name].append(
                [r["Start Time (s)"], r["End Time (s)"], r["Low Freq (Hz)"], r["High Freq (Hz)"]]
            )
    ta_by_file = defaultdict(list)
    for r in rows("type_A_annotations.csv"):
        if r["validation"] == "0" or not (
            r["begin_time"] and r["end_time"] and r["low_freq"] and r["high_freq"]
        ):
            continue
        ta_by_file[key(r["media_file_name"])].append(
            [r["begin_time"], r["end_time"], r["low_freq"], r["high_freq"]]
        )
    metadata = {key(r["media_file_name"]): r for r in rows("type_A_metadata.csv")}
    file_split, sessions_by_split, times_by_split = split_context()

    items = {}
    for alt, boxes in sorted(ta_by_file.items()):
        state, date, _ = alt.split("_")
        if date not in wg_by_date:
            continue
        hits = []
        for wg_name, wg_boxes in wg_by_date[date].items():
            cnt = shared_boxes(boxes, wg_boxes)
            if cnt:
                hits.append((wg_name, cnt))
        if len(hits) != 1:
            continue
        wg_name, count = hits[0]
        meta = metadata[alt]
        if date != meta["recording_date"].replace("-", ""):
            raise ValueError(f"Date mismatch for {alt}")
        role = classify_pair(wg_name, file_split, sessions_by_split, times_by_split)
        items[alt] = {
            "western": wg_name,
            "state": state,
            "date": date,
            "shared_boxes": count,
            "tier": "high_confidence_ge5" if count >= 5 else "low_box_1_to_4",
            "role": role,
            "recordist": meta["author_names"],
            "source": URL,
            "license": "CC BY-NC 4.0",
            "western_url": BASE + "soundscape_data.zip?download=1",
            "western_license": "CC BY 4.0",
        }
    if len({r["western"] for r in items.values()}) != len(items):
        raise ValueError("Multiple Type A files mapped to the same Western Ghats recording")
    return items


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    items = exhaustive_plan()
    lock(OUT / "plan.json", items)
    wg_local, ta_local = existing_local_media()

    missing_ta = {k: v.copy() for k, v in items.items() if k not in ta_local}
    missing_wg = [v["western"] for v in items.values() if v["western"] not in wg_local]
    print(
        f"Exhaustive WG<->TypeA plan: {len(items)} unique pairs "
        f"(reusing {len(items) - len(missing_ta)} TA, {len(items) - len(missing_wg)} WG; "
        f"downloading {len(missing_ta)} TA, {len(missing_wg)} WG)",
        flush=True,
    )

    if missing_ta or missing_wg:
        ta_keys = sorted(missing_ta)

        def fetch_ta(keys):
            if keys:
                fetch("tamilNadu", {k: missing_ta[k] for k in keys}, directory=MEDIA)

        def fetch_wg(name):
            if not download(name, "soundscape_data.zip", MEDIA):
                raise OSError(f"Could not download {name}")
            print("Verified WG", name, flush=True)

        with ThreadPoolExecutor(5) as pool:
            jobs = [pool.submit(fetch_ta, ta_keys[i::2]) for i in range(2)]
            jobs += [pool.submit(fetch_wg, name) for name in sorted(missing_wg)]
            for job in jobs:
                job.result()

    wg_local, ta_local = existing_local_media()
    inventory = {}
    for alt, rec in sorted(items.items()):
        ta_path = ta_local[alt]
        wg_path = wg_local[rec["western"]]
        ta_info = sf.info(ta_path)
        wg_info = sf.info(wg_path)
        inventory[alt] = {
            **rec,
            "type_a_path": str(ta_path.relative_to(ROOT)),
            "western_path": str(wg_path.relative_to(ROOT)),
            "type_a_sha256": sha256(ta_path),
            "western_sha256": sha256(wg_path),
            "type_a_rate": ta_info.samplerate,
            "type_a_frames": ta_info.frames,
            "western_rate": wg_info.samplerate,
            "western_frames": wg_info.frames,
        }
    lock(OUT / "inventory.json", inventory)
    print("Wrote", OUT / "inventory.json", "total pairs:", len(inventory), flush=True)


if __name__ == "__main__":
    main()
