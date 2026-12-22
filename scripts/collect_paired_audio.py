"""Collect matching Tamil Nadu releases for a read-only audio pairing audit."""

import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

if __package__:
    from .collect_audio_check import OUT as RESERVED
    from .collect_india_audio import OUT as INDIA
    from .collect_india_audio import ROOT, URL, fetch, key, rows
    from .collect_verified_calls import lock
    from .collect_western_ghats import download
else:
    from collect_audio_check import OUT as RESERVED
    from collect_india_audio import OUT as INDIA
    from collect_india_audio import ROOT, URL, fetch, key, rows
    from collect_verified_calls import lock
    from collect_western_ghats import download

GHATS = ROOT / "data/Western_Ghats"
OUT = INDIA.parent / "paired_tamil_nadu"
MIN_SHARED = 5
# These were inspected before the new session check, even if the pilot cache is absent.
PILOT = {
    "WGH_1029_042_20201130_095000.flac",
    "WGH_1047_043_20200319_061500.flac",
    "WGH_0387_008_20200325_084000.flac",
}


def shared_indices(first, second):
    """Return one-to-one pairs using the precision of the Western Ghats release."""

    def usable(boxes):
        x = np.asarray(boxes, dtype=float).reshape(-1, 4)
        a, b, low, high = x.T
        valid = (a >= 0) & (a < b) & (b <= 240.05) & (low >= 0) & (low < high) & (high <= 16000)
        return np.flatnonzero(valid), x[valid]

    (i, x), (j, y) = usable(first), usable(second)
    delta = np.abs(x[:, None, :] - y[None, :, :])
    # Times in tenths of a second, frequencies in integer Hz. Allow one unit of rounding.
    match = (delta <= [0.100001, 0.100001, 1.000001, 1.000001]).all(axis=2)
    a, b = np.where(match & (match.sum(1) == 1)[:, None] & (match.sum(0) == 1))
    return list(zip(i[a].tolist(), j[b].tolist(), strict=True))


def shared_boxes(first, second):
    return len(shared_indices(first, second))


def unique_match(boxes, candidates):
    """Require a unique annotation pattern among *all* recordings from that date."""
    matches = []
    for name, other in candidates.items():
        count = shared_boxes(boxes, other)
        if count:
            matches.append((name, count))
    if len(matches) == 1 and matches[0][1] >= MIN_SHARED:
        return matches[0]
    return None


def local_files():
    paths = [*GHATS.glob("*/WGH_*.flac"), *RESERVED.glob("WGH_*.flac")]
    files = {p.name: p for p in paths if p.parent.name != "unlabelled"}
    if len(files) != sum(p.parent.name != "unlabelled" for p in paths):
        raise ValueError("Ambiguous source recordings")
    return files


def new_session(name, used_sessions, used_times, counts):
    _, _, site, date, time = name.split("_")
    stamp = (date, time)
    return (site, date) not in used_sessions and stamp not in used_times and counts[stamp] == 1


def type_a_boxes():
    india = defaultdict(list)
    for r in rows("type_A_annotations.csv"):
        name = key(r["media_file_name"])
        if name.startswith("tamilNadu_2020") and r["validation"] != "0":
            india[name].append([r["begin_time"], r["end_time"], r["low_freq"], r["high_freq"]])
    return india


def selection(unseen=False):
    by_date = defaultdict(lambda: defaultdict(list))
    with (GHATS / "annotation.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            name = r["Filename"]
            by_date[name.split("_")[3]][name].append(
                [r["Start Time (s)"], r["End Time (s)"], r["Low Freq (Hz)"], r["High Freq (Hz)"]]
            )
    india = type_a_boxes()
    local = local_files()
    previous = set(local) | PILOT
    for folder in (GHATS / "unlabelled", OUT.parent / "ghats_pilot"):
        previous.update(p.name for p in folder.glob("WGH_*.flac"))
    sessions = {tuple(n.split("_")[2:4]) for n in previous}
    times = {tuple(n.split("_")[3:]) for n in previous}
    counts = Counter(tuple(n.split("_")[3:]) for group in by_date.values() for n in group)
    items = {}
    for r in rows("type_A_metadata.csv"):
        name = key(r["media_file_name"])
        if name not in india:
            continue
        date = name.split("_")[1]
        if date != r["recording_date"].replace("-", "") or name in items:
            raise ValueError("Inconsistent Type A identifier")
        pair = unique_match(india[name], by_date[date])
        if pair and (new_session(pair[0], sessions, times, counts) if unseen else pair[0] in local):
            items[name] = {
                "state": "tamilNadu",
                "recordist": r["author_names"],
                "date": r["recording_date"],
                "source": URL,
                "license": "CC BY-NC 4.0",
                "split": "audit_only",
                "western_ghats": pair[0],
                "shared_boxes": pair[1],
            }
    if not items or len({r["western_ghats"] for r in items.values()}) != len(items):
        raise ValueError("Expected distinct paired recordings")
    return items


def western_paths(items, unseen):
    if unseen:
        return {v["western_ghats"]: OUT / "unseen" / v["western_ghats"] for v in items.values()}
    return local_files()


def record_inventory(items, unseen):
    paths = western_paths(items, unseen)
    for row in items.values():
        with paths[row["western_ghats"]].open("rb") as f:
            row["western_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    lock(OUT / ("unseen_inventory.json" if unseen else "inventory.json"), items)


def main():
    (OUT / "unseen").mkdir(exist_ok=True, parents=True)
    current = selection()
    unseen = selection(unseen=True)
    lock(OUT / "plan.json", current)
    lock(OUT / "unseen_plan.json", unseen)
    items = {**current, **unseen}
    names = sorted(items)
    print("Collecting", len(names), "paired recordings", flush=True)

    def collect(keys):
        fetch("tamilNadu", {k: items[k] for k in keys}, directory=OUT)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(collect, [names[::2], names[1::2]]))
    for name in western_paths(unseen, True):
        if not download(name, "soundscape_data.zip", OUT / "unseen"):
            raise RuntimeError(f"Missing Western Ghats recording {name}")
    record_inventory(current, False)
    record_inventory(unseen, True)
    print(len(items), "files,", sum(r["bytes"] for r in items.values()), "bytes")


if __name__ == "__main__":
    main()
