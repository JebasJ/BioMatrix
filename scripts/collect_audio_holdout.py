"""Collect one additional annotated recording per unseen Western Ghats site/date."""

import argparse
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect_western_ghats import ROOT, download


def select(count):
    def key(name):
        return tuple(Path(name).stem.split("_")[-3:-1])

    existing = {
        key(p.name)
        for sub in ["audio", "audio_extra", "unlabelled", "targeted"]
        for p in (ROOT / sub).glob("*.flac")
    }
    targeted = ROOT / "targeted/selection.json"
    if targeted.exists():
        existing.update(key(f) for f in json.loads(targeted.read_text())["filenames"])
    with (ROOT / "annotation.csv").open() as handle:
        available = sorted({r["Filename"] for r in csv.DictReader(handle)})
    rng = random.Random(2026)
    rng.shuffle(available)
    result = []
    for name in available:
        if key(name) in existing:
            continue
        if Path(name).name != name or not name.endswith(".flac"):
            raise ValueError("Unexpected archive member")
        result.append(name)
        existing.add(key(name))
        if len(result) == count:
            break
    if len(result) < count:
        raise ValueError("Insufficient distinct sessions")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    out = ROOT / "external_test"
    out.mkdir(exist_ok=True)
    selection = out / "selection.json"
    if selection.exists():
        names = json.loads(selection.read_text())
        if len(names) != args.count:
            parser.error("The saved selection already contains a different number of recordings")
        if any(Path(name).name != name or not name.endswith(".flac") for name in names):
            raise ValueError("Invalid recording name in the saved selection")
    else:
        names = select(args.count)
        selection.write_text(json.dumps(names, indent=2))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda name: download(name, "soundscape_data.zip", out), names))
    print(sum(bool(name) for name in results), "/", len(names))
    if None in results:
        raise SystemExit("Incomplete external set, retry this command")


if __name__ == "__main__":
    main()
