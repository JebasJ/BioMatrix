"""Estimate how much isolating annotated known calls can help unfamiliar-call detection."""

import json
from collections import Counter

import joblib
import numpy as np
import torch
from scipy.signal import istft, stft
from threadpoolctl import threadpool_limits

from scripts.collect_wabad import OUT as WABAD
from src.batch import offline
from src.birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from src.config import MODELS
from src.evaluate_acoustic import interval
from src.evaluate_monotonic import encode_clips
from src.field_audio import minute, timed_references, valid

from .alerts import OUT, RATE

FFT = 1024
HOP = 256


def target_mask(freq, time, boxes, origin):
    mask = np.zeros((len(freq), len(time)), dtype=bool)
    for start, end, low, high, _ in boxes:
        mask |= (
            (freq[:, None] >= low)
            & (freq[:, None] <= high)
            & (time[None, :] + origin >= start)
            & (time[None, :] + origin < end)
        )
    return mask


def contrast(clip, start, local, unfamiliar):
    """Suppress only annotated bins exclusive to local calls, or shift the same mask."""
    freq, time, spectrum = stft(clip, RATE, nperseg=FFT, noverlap=FFT - HOP)
    local_mask = target_mask(freq, time, local, start)
    unknown_mask = target_mask(freq, time, unfamiliar, start)
    remove = local_mask & ~unknown_mask
    control = np.roll(remove, round(2 * RATE / HOP), axis=1)
    signals = []
    for mask in (remove, control):
        modified = spectrum.copy()
        modified[mask] = 0
        _, wave = istft(modified, RATE, nperseg=FFT, noverlap=FFT - HOP)
        signals.append(wave[: len(clip)].astype(np.float32))
    count = int(local_mask.sum())
    return signals, count, int((local_mask & unknown_mask).sum())


def compare(rows, original, candidate):
    hit = candidate == "unknown"
    base = original == "unknown"
    groups = np.array([r["session"] for r in rows])
    return {
        "decisions": dict(Counter(candidate.tolist())),
        "retained_original_alerts": int((base & hit).sum()),
        "new_alerts": int((~base & hit).sum()),
        "alert_rate_change_95pct": interval(hit.astype(float) - base, groups),
    }


def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    classes = set(bundle["classes"])
    encoder = BirdnetEncoder(
        "cuda" if torch.cuda.is_available() else "cpu",
        bundle["classes"],
        BIRDNET_ALIASES,
        separate_human=True,
    )
    inventory = json.loads((WABAD / "inventory.json").read_text())
    rows, original, treated, control = [], [], [], []
    for name, record in sorted(inventory.items()):
        audio = minute(name)
        boxes = [box for box in record["boxes"] if valid(box)]
        for labels in timed_references(boxes, classes):
            if labels["kind"] != "mixed":
                continue
            start = labels["start"]
            clip = audio[RATE * start : RATE * (start + 4)]
            same_window = [b for b in boxes if b[0] < start + 4 and b[1] > start]
            variants, total, joint = contrast(
                clip,
                start,
                [b for b in same_window if b[-1] in classes],
                [b for b in same_window if b[-1] not in classes],
            )
            original.append(clip)
            treated.append(variants[0])
            control.append(variants[1])
            rows.append(
                {
                    "recording": name,
                    "session": record["session"],
                    "start": start,
                    "local_bins": total,
                    "shared_bins": joint,
                }
            )
    baseline = encode_clips(original, encoder, bundle)["base"]
    a = encode_clips(treated, encoder, bundle)["base"]
    b = encode_clips(control, encoder, bundle)["base"]
    grouped = {
        "default": compare(rows, baseline, baseline),
        "annotation_mask": compare(rows, baseline, a),
        "shifted_mask": compare(rows, baseline, b),
    }
    print(len(rows), grouped, flush=True)
    for i, row in enumerate(rows):
        row.update(default=str(baseline[i]), annotation_mask=str(a[i]), shifted_mask=str(b[i]))
    report = {
        "scope": "Reference masks are an experimental upper-information diagnostic. Inference cannot use them.",
        "windows": len(rows),
        "shared_window_count": sum(row["shared_bins"] > 0 for row in rows),
        "summary": grouped,
        "cases": rows,
    }
    (OUT / "mixed_calls.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
