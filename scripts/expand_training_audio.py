"""Collect additional training-only soundscapes without changing the original holdout."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect_western_ghats import download

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Western_Ghats"


def session(filename):
    parts = Path(filename).stem.split("_")
    return parts[-3], parts[-2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=80)
    args = parser.parse_args()
    selection_path = DATA / "supplemental_selection.json"
    holdout = DATA / "external_test" / "selection.json"
    reserved = {session(f) for f in json.loads(holdout.read_text())} if holdout.exists() else set()
    targets = DATA / "targeted/selection.json"
    if targets.exists():
        reserved.update(session(f) for f in json.loads(targets.read_text())["filenames"])
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if any(session(f) in reserved for f in selection["filenames"]):
            raise ValueError(
                "Supplemental training overlaps reserved evaluation or target sessions"
            )
        directory = DATA / "audio_extra"
        directory.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            completed = list(
                pool.map(
                    lambda name: download(name, "soundscape_data.zip", directory),
                    selection["filenames"],
                )
            )
        print(
            "Restored training recordings:",
            sum(name is not None for name in completed),
            "/",
            len(completed),
            flush=True,
        )
        return
    audit = json.loads((ROOT / "data/processed/audit.json").read_text())
    known = set(audit["classes"]["audio"])
    with (DATA / "species.csv").open(newline="") as f:
        names = {
            r["Species eBird Code"]: r["Scientific Name"].capitalize() for r in csv.DictReader(f)
        }
    base = [
        json.loads(line)
        for line in (ROOT / "data/processed/manifest.jsonl").read_text().splitlines()
        if "Western Ghats" in line
    ]
    forbidden = {
        session(Path(row["path"]).name)
        for row in base
        if row["source"] == "Western Ghats" and row["split"] in ("validation", "test")
    }
    forbidden.update(reserved)
    original = {p.name for p in (DATA / "audio").glob("*.flac")}
    coverage = Counter()
    seen = set()
    for row in base:
        if row["split"] == "train" and row["kind"] == "known":
            for name in row["labels"]:
                pair = (name, row["group_id"])
                if pair not in seen:
                    coverage[name] += 1
                    seen.add(pair)
    candidates = defaultdict(Counter)
    all_labels = Counter()
    with (DATA / "annotation.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name = names.get(row["Species eBird Code"], "Unidentified biological observation")
            filename = row["Filename"]
            if filename in original or session(filename) in forbidden:
                continue
            all_labels[filename] += 1
            if name in known:
                candidates[filename][name] += 1
    selected = []
    while candidates and len(selected) < args.count:

        def score(filename):
            count = candidates[filename]
            return (
                sum((min(n, 25) / 25 + 1) / (coverage[name] + 2) for name, n in count.items())
                * (sum(count.values()) / all_labels[filename]) ** 0.35
            )

        filename = max(sorted(candidates), key=score)
        selected.append(filename)
        coverage.update(candidates.pop(filename).keys())
    print("Additional training recordings selected:", len(selected), flush=True)
    directory = DATA / "audio_extra"
    directory.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        succeeded = list(
            pool.map(lambda name: download(name, "soundscape_data.zip", directory), selected)
        )
    saved = [filename for filename in succeeded if filename]
    (DATA / "supplemental_selection.json").write_text(
        json.dumps(
            {
                "filenames": saved,
                "excluded_validation_test_site_date_sessions": sorted(forbidden),
                "known_species": sorted(known),
            },
            indent=2,
        )
    )
    print(
        "Additional training recordings downloaded:",
        len(saved),
        "/",
        len(selected),
        flush=True,
    )


if __name__ == "__main__":
    main()
