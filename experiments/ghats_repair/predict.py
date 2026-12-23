"""Compare frozen recognition policies on the first four minutes of one local recording."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.audio_rank import DISPLAY_FLOOR, load_references
from src.batch import offline
from src.birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from src.call_detector import RATE, SAMPLES
from src.config import MODELS
from src.evaluate_monotonic import encode_clips
from src.features import decode_audio

from .recognition import methods


def review(scores, decision, classes):
    # Scores from different policies are uncalibrated. Never name a noise detection.
    order = np.argsort(-scores, kind="stable")[:3]
    candidates = [
        {"species": classes[i], "score": round(float(scores[i]), 6)}
        for i in order
        if decision != "noise" and scores[i] >= DISPLAY_FLOOR
    ]
    return {
        "decision": str(decision),
        "identified": candidates[0]["species"] if decision == "known" and candidates else None,
        "candidates": candidates,
    }


def predict(path):
    samples = decode_audio(path, max_seconds=240, sample_rate_target=RATE, local_only=True)
    starts = range(0, len(samples), SAMPLES)
    clips = [samples[start : start + SAMPLES] for start in starts]
    clips[-1] = np.pad(clips[-1], (0, SAMPLES - len(clips[-1])))
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    classes = bundle["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = BirdnetEncoder(device, classes, BIRDNET_ALIASES, separate_human=True)
    if not encoder.matched.all():
        raise ValueError("Incomplete species mapping")
    bank = load_references(classes, encoder.model_path)
    ev = encode_clips(clips, encoder, bundle)
    outputs = methods(ev, bank, bundle["calibration"]["noise_threshold"])
    for i, start in enumerate(starts):
        yield {
            "start_s": start / RATE,
            "end_s": min(start + SAMPLES, len(samples)) / RATE,
            "noise_score": round(float(ev["noise"][i]), 6),
            "silent": bool(ev["silent"][i]),
            "policies": {
                key: review(scores[i], decision[i], classes)
                for key, (scores, decision) in outputs.items()
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    path = parser.parse_args().audio.expanduser().resolve()
    if not path.is_file():
        parser.error("Expected a local audio file")
    torch.set_num_threads(3)
    with offline(), threadpool_limits(limits=1):
        for record in predict(path):
            print(json.dumps(record, allow_nan=False, sort_keys=True))
