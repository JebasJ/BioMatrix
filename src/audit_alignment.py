"""Test a shared timing error without using model predictions or rewriting labels."""

import json
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import rankdata

from .audit_timing import (
    CUTOFF,
    FPS,
    RATE,
    ROOT,
    annotation_boxes,
    annotation_mask,
    shift_scores,
    spectral_peaks,
    timing_percentile,
)
from .batch import offline
from .check_audio_sessions import checked_files
from .config import MODELS
from .review_calls import choose_examples
from .targeted_audio import FOLDER, valid_box
from .train_calls import load_inputs, session, session_splits

SCALES = (1.0, 0.8, 1.25, 44100 / 48000, 48000 / 44100)
MAX_SHIFT = 30 * FPS


def clock_trials(peaks, boxes, duration):
    """Use the same events at every scale. Positive lag means sound follows labels."""
    # Exclude only from this diagnostic any events that would be truncated by scaling.
    common = [b for b in boxes if valid_box(b, duration, RATE) and b[1] * max(SCALES) <= duration]
    if not common:
        return None
    ranks = []
    for scale in SCALES:
        scaled = [(a * scale, b * scale, *rest) for a, b, *rest in common]
        scores = shift_scores(peaks, annotation_mask(scaled, duration))
        if np.ptp(scores) <= 1e-6:
            return None
        percentiles = (rankdata(scores) - 0.5) / len(scores)
        ranks.append(percentiles[np.arange(-MAX_SHIFT, MAX_SHIFT + 1)])
    return np.array(ranks)


def best_clock(trials):
    mean = trials.mean(axis=0)
    # Break ties in favor of unscaled timestamps, then smaller absolute shifts.
    choices = np.argwhere(mean == mean.max())
    return min(map(tuple, choices), key=lambda ix: (ix[0], abs(ix[1] - MAX_SHIFT)))


def evaluate_clock(trials, choice):
    scale, lag = choice
    aligned = trials[:, scale, lag]
    return {
        "files": len(trials),
        "scale": SCALES[scale],
        "lag_seconds": (int(lag) - MAX_SHIFT) / FPS,
        "original_strong": int((trials[:, 0, MAX_SHIFT] >= CUTOFF).sum()),
        "transformed_strong": int((aligned >= CUTOFF).sum()),
        "upper_bound_strong_any_shared_transform": int((trials >= CUTOFF).sum(0).max()),
        "original_mean_rank": float(trials[:, 0, MAX_SHIFT].mean()),
        "transformed_mean_rank": float(aligned.mean()),
    }


def review_call(peaks, boxes, duration, call):
    a, b = call["start"], call["end"]
    selected = [box for box in boxes if box[:2] == (a, b) and valid_box(box, duration, RATE)]
    if len(selected) != 1:
        raise ValueError("Review clip must identify a single annotation")
    concurrent = [box for box in boxes if box != selected[0] and box[0] < b and box[1] > a]
    return {
        "band_power_percentile": call["percentile"],
        "spectral_peak_percentile": timing_percentile(peaks, annotation_mask(selected, duration)),
        "other_annotations_overlapping": len(concurrent),
    }


def main():
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, _ = load_inputs()
    splits = session_splits(rows)
    held = {session(r) for r, split in zip(rows, splits) if split in ("test", "validation")}
    reserved, _, _ = checked_files()
    ann = annotation_boxes()
    blocked = set(
        json.loads((MODELS / "birdnet_screened/birdnet_metrics.json").read_text())[
            "quarantined_files"
        ]
    )
    review = json.loads((FOLDER / "audit.json").read_text())["files"]
    clips = {name: (i, call) for i, (_, name, call) in enumerate(choose_examples(review), 1)}
    diagnostics = {}
    trials = defaultdict(list)
    full = defaultdict(list)
    for path in sorted([*ROOT.glob("*/WGH_*.flac"), *reserved]):
        if path.parent.name == "unlabelled":
            continue
        boxes = ann[path.name]
        peaks, duration = spectral_peaks(path, device)
        rank = timing_percentile(peaks, annotation_mask(boxes, duration))
        full[round(duration)].append(rank)
        if path.name in clips:
            i, call = clips[path.name]
            diagnostics[f"call_{i:02d}"] = review_call(peaks, boxes, duration, call)
        if path.name in blocked:
            continue
        if round(duration) == 300:
            role = "five_minute_control"
        elif path in reserved:
            role = "reserved"
        elif (
            path.parent.name in {"audio", "audio_extra", "targeted"}
            and session({"source": "Western Ghats", "path": path.name}) not in held
        ):
            role = "development"
        else:
            continue
        ranks = clock_trials(peaks, boxes, duration)
        if ranks is not None:
            trials[role].append(ranks)
    if len(diagnostics) != 12:
        raise ValueError("Incomplete review exercise")
    choice = best_clock(np.stack(trials["development"]))
    report = {
        "full_recordings": {
            k: {"total": len(v), "strong": sum(x is not None and x >= CUTOFF for x in v)}
            for k, v in full.items()
        },
        "scales": SCALES,
        "positive_control": evaluate_clock(
            np.stack(trials["five_minute_control"]),
            best_clock(np.stack(trials["five_minute_control"])),
        ),
        "clock": {k: evaluate_clock(np.stack(v), choice) for k, v in trials.items()},
        "training_clips": diagnostics,
    }
    out = MODELS / "audio_review"
    out.mkdir(exist_ok=True)
    (out / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["clock"]))


if __name__ == "__main__":
    with offline():
        main()
