"""Test whether labeled time-frequency regions coincide with local spectrogram peaks."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
import torch

from .config import MODELS
from .evaluate_acoustic import external_inputs, extra_rows, original_inputs
from .prepare import read_rows
from .targeted_audio import ROOT, valid_box

OUT = MODELS / "acoustic_targeted"
CUTOFF = 0.95
RATE = 32000
FPS = 20
BAND_HZ = 125


def shift_scores(spectrogram, mask):
    """Cross-correlate box masks with spectral energy at all circular lags."""
    if spectrogram.shape != mask.shape:
        raise ValueError("Spectrogram and annotations must share the same grid")
    centered = mask - mask.mean(axis=1, keepdims=True)
    cross = np.fft.rfft(spectrogram) * np.conj(np.fft.rfft(centered))
    return np.fft.irfft(cross.sum(axis=0), n=mask.shape[1])


def timing_percentile(spectrogram, mask):
    """Rank the true alignment against every circular shift of the same boxes."""
    values = shift_scores(spectrogram, mask)
    if np.ptp(values) <= 1e-6:
        return None
    ties = np.isclose(values, values[0], rtol=1e-6, atol=1e-6)
    return float(np.mean((values < values[0]) & ~ties) + 0.5 * np.mean(ties))


def spectral_peaks(path, device):
    samples, rate = sf.read(path, dtype="float32")
    if rate != RATE or samples.ndim != 1:
        raise ValueError(f"Expected mono 32 kHz input for {path.name}")
    return waveform_peaks(samples, device)


def waveform_peaks(samples, device):
    """Apply the same timing diagnostic to an already resampled 32 kHz waveform."""
    duration = len(samples) / RATE
    frames = round(duration * FPS)
    # 32 kHz, 1024-point FFT, 10 ms hop. Pool to 125 Hz by 50 ms.
    wave = torch.from_numpy(samples).to(device)
    spec = torch.stft(
        wave, 1024, 320, window=torch.hann_window(1024, device=device), return_complex=True
    )
    peaks = (
        spec[:384, : frames * 5].abs().reshape(96, 4, frames, 5).amax((1, 3)).clamp_min(1e-6).log()
    )
    peaks -= peaks.median(1, keepdim=True).values
    peaks = peaks.clamp(-1, 3)
    peaks -= peaks.mean(0, keepdim=True)
    peaks /= peaks.std(1, keepdim=True).clamp_min(0.15)
    return peaks.cpu().numpy(), duration


def annotation_mask(boxes, duration):
    mask = np.zeros((96, round(duration * FPS)), np.float32)
    for box in boxes:
        if not valid_box(box, duration, RATE):
            continue
        start, end, low, high, _ = box
        mask[
            int(low // BAND_HZ) : int(high // BAND_HZ) + 1, round(start * FPS) : round(end * FPS)
        ] = 1
    return mask


def inspect_file(path, boxes, device):
    peaks, duration = spectral_peaks(path, device)
    percentile = timing_percentile(peaks, annotation_mask(boxes, duration))
    return {"seconds": round(duration), "alignment_percentile": percentile}


def breakdown(rows, default, targeted, classes, files):
    results = defaultdict(Counter)
    recordings = defaultdict(set)
    for i, row in enumerate(rows):
        if row["kind"] != "known" or not row["source"].startswith("Western Ghats"):
            continue
        name = Path(row["path"]).name
        rank = files[name]["alignment_percentile"]
        group = "unscored" if rank is None else "strong" if rank >= CUTOFF else "other"
        recordings[group].add(name)
        results[group]["windows"] += 1
        for key, scores in (("default_hits", default), ("targeted_hits", targeted)):
            results[group][key] += int(classes[scores[i].argmax()] in row["labels"])
    return {k: {"recordings": len(recordings[k]), **counts} for k, counts in results.items()}


def annotation_boxes():
    boxes = defaultdict(list)
    for row in read_rows("Western_Ghats/annotation.csv"):
        boxes[row["Filename"]].append(
            (
                float(row["Start Time (s)"]),
                float(row["End Time (s)"]),
                float(row["Low Freq (Hz)"]),
                float(row["High Freq (Hz)"]),
                row["Species eBird Code"],
            )
        )
    return boxes


def main():
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    boxes = annotation_boxes()
    files = {}
    for sub in ("audio", "audio_extra", "targeted", "external_test"):
        for path in sorted((ROOT / sub).glob("*.flac")):
            if path.name in files:
                raise ValueError(f"Repeated source file: {path.name}")
            files[path.name] = inspect_file(path, boxes[path.name], device)
        print("Inspected", len(files), "recordings", flush=True)
    durations = defaultdict(Counter)
    for item in files.values():
        summary = durations[item["seconds"]]
        summary["files"] += 1
        value = item["alignment_percentile"]
        summary["unscored"] += int(value is None)
        summary["strong"] += int(value is not None and value >= CUTOFF)
    report = {"cutoff": CUTOFF, "durations": durations, "files": files}
    model = joblib.load(OUT / "birdnet_transfer.joblib")
    classes = model["classes"]
    rows, default, targeted = original_inputs(OUT)
    report["original"] = breakdown(rows, default[0], targeted[0], classes, files)
    external = extra_rows(classes)
    default, targeted = external_inputs(external, model, device)
    report["external"] = breakdown(external, default[0], targeted[0], classes, files)
    (OUT / "timing.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
