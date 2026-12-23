"""Time the offline JSONL path on fixed validation media, without hosted calls."""

import argparse
import hashlib
import json
import random
import resource
import time
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

from .batch import BATCH_AUDIO_VARIANTS, offline, process
from .config import MODELS, PROCESSED, SEED


def workloads(rows, sizes=(100, 1000)):
    """Use a distinct warm-up and nested prefixes, with no repeats per workload."""
    rng = random.Random(SEED)
    pools = {}
    for kind in ("audio", "image"):
        pool = sorted(
            (r for r in rows if r["split"] == "validation" and r["modality"] == kind),
            key=lambda r: r["id"],
        )
        rng.shuffle(pool)
        pools[kind] = pool

    def take(kind):
        if not pools[kind]:
            raise ValueError(f"Insufficient validation {kind} for benchmark")
        return pools[kind].pop()

    def make(kind, number):
        record = {"id": number}
        if kind != "image":
            record["sample_id"] = take("audio")["id"]
        if kind != "audio":
            record["image_path"] = take("image")["path"]
        return kind, json.dumps(record)

    cold = make("paired", -1)
    workload = []
    for _ in range(max(sizes) // 20):
        block = ["audio"] * 14 + ["image"] * 5 + ["paired"]
        rng.shuffle(block)
        for kind in block:
            workload.append(make(kind, len(workload)))
    if any(n <= 0 or n % 20 for n in sizes):
        raise ValueError("Sizes must be positive multiples of 20")
    return cold, {n: workload[:n] for n in sizes}


def instrument(method, times):
    @wraps(method)
    def timed(*args, **kwargs):
        start = time.perf_counter()
        result = method(*args, **kwargs)
        times.append(time.perf_counter() - start)
        return result

    return timed


def measure(workload, torch, model_times, models=None):
    import numpy as np

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for values in model_times.values():
        values.clear()
    digest = hashlib.sha256()
    durations = defaultdict(list)
    cpu = time.process_time()
    start = time.perf_counter()
    for kind, line in workload:
        before = time.perf_counter()
        result = process(line, models=models)
        if "error" in result:
            raise RuntimeError(f"Row {result['id']} failed: {result['error']}")
        digest.update((json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode())
        durations[kind].append(time.perf_counter() - before)
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu

    def stats(values):
        return {
            "count": len(values),
            "median_ms": 1000 * float(np.median(values)),
            "p95_ms": 1000 * float(np.percentile(values, 95)),
        }

    return {
        "rows": len(workload),
        "errors": 0,
        "output_sha256": digest.hexdigest(),
        "seconds": elapsed,
        "rows_per_second": len(workload) / elapsed,
        "cpu_seconds": cpu,
        "peak_rss_kib_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
        "latency": {key: stats(v) for key, v in durations.items()},
        "model_calls": {key: stats(v) for key, v in model_times.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-prefix", action="store_true", help="Time the previous audio path")
    parser.add_argument(
        "--audio-variant",
        choices=BATCH_AUDIO_VARIANTS,
        help="Benchmark an explicit audio variant in an isolated report directory",
    )
    args = parser.parse_args()
    with (PROCESSED / "manifest.jsonl").open() as stream:
        cold, batches = workloads(list(map(json.loads, stream)))
    with offline(), ExitStack() as stack:
        start = time.perf_counter()
        import numpy as np
        import torch

        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        from .inference import WildlifeModels

        models = WildlifeModels(audio_variant=args.audio_variant) if args.audio_variant else None
        if args.read_prefix:
            from .features import decode_audio

            def previous(path, *, start_seconds, **kwargs):
                samples = decode_audio(path, **kwargs)
                return samples[int(start_seconds * kwargs["sample_rate_target"]) :]

            stack.enter_context(patch("src.features.decode_audio", previous))
        result = process(cold[1], models=models)
        if "error" in result:
            raise RuntimeError(result["error"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        report = {
            "cold_pair_seconds": time.perf_counter() - start,
            "seed": SEED,
            "read_prefix": args.read_prefix,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
            "scope": "Validation media. Warm prefixes overlap. Serial JSONL including decoding and serialization, excluding output file writes. Pairs are for timing only.",
            "warm": {},
        }
        times = {}
        for method in ("analyze_audio", "analyze_image"):
            original = getattr(WildlifeModels, method)
            calls = []
            times[method] = calls
            stack.enter_context(patch.object(WildlifeModels, method, instrument(original, calls)))
        for size, batch in batches.items():
            report["warm"][size] = measure(batch, torch, times, models)
            print(size, report["warm"][size], flush=True)
        name = "batch_prefix.json" if args.read_prefix else "batch_seek.json"
        directory = MODELS
        if args.audio_variant:
            report["audio_variant"] = args.audio_variant
            directory = MODELS / "audio_review" / args.audio_variant
            directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
