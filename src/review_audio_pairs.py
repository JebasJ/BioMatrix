"""Create a blind listening exercise from the training portion of the pairing audit."""

import csv
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.collect_paired_audio import shared_indices, type_a_boxes

from .audit_audio_pairs import RATE, REPORT, checked_pairs, read
from .audit_timing import annotation_boxes
from .batch import offline
from .config import MODELS, ROOT, SEED
from .prepare import canonical, read_rows
from .targeted_audio import FOLDER
from .train_calls import load_inputs, session, session_splits

ARCHIVE = FOLDER / "paired_review.zip"
KEY = REPORT.parent / "listening_key.json"

INSTRUCTIONS = """BioMatrix listening review

Each pair has two four-second WAV files. The marked interval is the same in both.
Start at a comfortable volume. Listen to each file twice. In a copy of review.csv,
rate the sound in the marked interval for A and B independently. Use clear, faint,
unclear or silent. Both files may sound the same. Note overlap, background noise
or a call outside the interval in notes. You do not need to identify the species.
For an independent check, finish all pairs before comparing notes with teammates.
Keep this exercise separate from training and model evaluation.

Sources and changes
Vijay Ramesh, Stefan Kahl, Viral Joshi, Meghana Srivathsa, Akshay Anand, Chiti Arvind,
Harikrishnan CP, Suyash Sawant, Robin V V and Holger Klinck (2025). A collection of
fully-annotated soundscape recordings from the Western Ghats in India.
https://zenodo.org/records/16881041
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/

India Ecoacoustics Network Type A, Tamil Nadu.
Recordists Vijay Ramesh, Alayna Trejo and Meghana Srivathsa.
https://zenodo.org/records/18743214
CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/

Both sources were cropped to the same times, converted to 32 kHz mono PCM and
peak normalized for listening. Use for noncommercial review. Keep attribution.
"""


def training_files(rows, splits, blocked):
    return {
        Path(r["path"]).name
        for r, split in zip(rows, splits, strict=True)
        if r["split"] == split == "train"
        and r["kind"] == "known"
        and r["source"].startswith("Western Ghats")
    } - set(blocked)


def choose(pairs, allowed, western, india, codes):
    """Pick one shared event per training session without reading model scores or audio."""
    options = defaultdict(list)
    for path, other in pairs.items():
        if path.name not in allowed:
            continue
        group = session({"source": "Western Ghats", "path": path.name})
        events = western[path.name]
        matches = shared_indices([box[:4] for box in events], india[other.name])
        for i, _ in matches:
            a, b, _, _, code = events[i]
            mid = (a + b) / 2
            if not (code in codes and 2 <= mid <= 238 and 0.2 <= round(b - a, 3) <= 2):
                continue
            overlap = sum(start < b and end > a for start, end, *_ in events) - 1
            options[group].append((overlap, abs(b - a - 0.75), path, other, a, b, code))
    return [min(options[k])[2:] for k in sorted(options)]


def clip(path, offset):
    start = round(offset * RATE)
    x = read(path)[start : start + 4 * RATE]
    if len(x) != 4 * RATE or not np.isfinite(x).all():
        raise ValueError("Invalid review interval")
    peak = float(np.abs(x).max())
    if peak > 0:
        x = x * (0.8 / peak)
    out = io.BytesIO()
    sf.write(out, x, RATE, format="WAV", subtype="PCM_16")
    return out.getvalue()


def build(trials, archive, key):
    if not trials:
        raise ValueError("No eligible training sessions")
    rng = random.Random(SEED)
    trials = list(trials)
    rng.shuffle(trials)
    sides = ["AB", "BA"] * ((len(trials) + 1) // 2)
    sides = sides[: len(trials)]
    rng.shuffle(sides)
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["pair", "start_s", "end_s", "sound_A", "sound_B", "notes"])
    mapping = {}
    temp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w") as bundle:

        def add(name, content):
            bundle.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)

        for i, ((path, other, a, b, code), order) in enumerate(zip(trials, sides, strict=True), 1):
            offset = (a + b) / 2 - 2
            label = f"pair_{i:02d}"
            mapping[label] = {
                "western": path.name,
                "type_a": other.name,
                "western_side": order[0],
                "start_s": a,
                "end_s": b,
                "reference_code": code,
            }
            writer.writerow([label, round(a - offset, 3), round(b - offset, 3), "", "", ""])
            for side in "AB":
                add(f"{label}_{side}.wav", clip(path if side == order[0] else other, offset))
        add("review.csv", text.getvalue())
        add("README.txt", INSTRUCTIONS)
    temp.replace(archive)
    key.write_text(json.dumps(mapping, indent=2) + "\n")


def main():
    rows, classes = load_inputs()
    blocked = json.loads((MODELS / "birdnet_screened/birdnet_metrics.json").read_text())[
        "quarantined_files"
    ]
    allowed = training_files(rows, session_splits(rows), blocked)
    codes = {
        r["Species eBird Code"]
        for r in read_rows("Western_Ghats/species.csv")
        if canonical(r["Scientific Name"]) in classes
    }
    trials = choose(checked_pairs(False), allowed, annotation_boxes(), type_a_boxes(), codes)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    build(trials, ARCHIVE, KEY)
    print(len(trials), "training sessions in", ARCHIVE.relative_to(ROOT))


if __name__ == "__main__":
    with offline():
        main()
