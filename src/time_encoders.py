"""Time one frozen audio encoder in a fresh process, excluding file decoding and local heads."""

import argparse
import hashlib
import json
import resource
import time

import numpy as np
import torch

from .acoustic import window_batches
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .config import SEED
from .perch import OUT, PerchEncoder
from .train_calls import load_inputs


def run(name, device):
    torch.set_num_threads(4)
    rows, classes = load_inputs()
    indices = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    sample = np.random.default_rng(SEED).choice(indices, 120, replace=False)
    clips = [clip for _, batch in window_batches(rows, indices=sample) for clip in batch]
    digest = hashlib.sha256()
    for clip in clips:
        digest.update(clip.tobytes())
    if name == "bird":
        model = BirdnetEncoder(torch.device(device), classes, BIRDNET_ALIASES)
        runtime = f"{torch.__version__}/{device}"

        def encode(batch):
            return model.encode(batch, 32000, return_context=True)
    else:
        model = PerchEncoder(classes, device)
        runtime = model.runtime
        encode = model.encode
    results = {
        "model": name,
        "runtime": runtime,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "audio_sha256": digest.hexdigest(),
        "clips": len(clips),
    }
    for size in (1, 12):
        for _ in range(3):
            encode(clips[:size])
        times = []
        for i in range(0, len(clips), size):
            start = time.perf_counter()
            encode(clips[i : i + size])  # Both encoders return NumPy arrays on the host.
            times.append(time.perf_counter() - start)
        results[f"batch_{size}"] = {
            "median_ms": float(np.median(times) * 1000),
            "p95_ms": float(np.quantile(times, 0.95) * 1000),
            "windows_per_second": len(clips) / sum(times),
        }
    results["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    OUT.mkdir(exist_ok=True, parents=True)
    text = json.dumps(results, indent=2)
    (OUT / f"time_{name}_{device}.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["bird", "perch"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    with offline():
        run(args.name, args.device)
