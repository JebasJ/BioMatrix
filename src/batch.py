"""Local, ordered JSONL prediction. Timing goes to stderr only."""

import argparse
import json
import os
import resource
import socket
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from .config import PRODUCTION_AUDIO, ROOT, SEED, WINDOW_SECONDS

AUDIO_VARIANTS = ("baseline", "guarded_birdnet", "margin_review", "screened_full", "noise_review")
BATCH_AUDIO_VARIANTS = (PRODUCTION_AUDIO, *AUDIO_VARIANTS, "reference_rank", "reference_review")


@contextmanager
def offline():
    def deny(*args, **kwargs):
        raise RuntimeError("Network disabled during local inference")

    with (
        patch.dict(
            os.environ,
            {
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            },
        ),
        patch.object(socket.socket, "connect", deny),
        patch.object(socket.socket, "connect_ex", deny),
        patch.object(socket, "getaddrinfo", deny),
    ):
        yield


@lru_cache(maxsize=1)
def catalog():
    from .prepare import load_manifest

    return {r.id: r for r in load_manifest()}


def sources(row):
    if not isinstance(row, dict) or type(row.get("id")) not in (str, int):
        raise ValueError("Expected an object with a string or integer id")
    for name, limit in (("latitude", 90), ("longitude", 180)):
        v = row.get(name)
        if v is not None and (type(v) not in (int, float) or not -limit <= v <= limit):
            raise ValueError(f"Invalid {name}")
    if row.get("timestamp") is not None:
        datetime.fromisoformat(row["timestamp"])
    paths = {}
    for kind in ("audio", "image"):
        path = row.get(kind + "_path")
        if path is not None:
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"Invalid {kind} path")
            paths[kind] = Path(path).resolve()
    item = None
    if row.get("sample_id") is not None:
        item = catalog().get(row["sample_id"])
        if item is None:
            raise ValueError("Unknown sample_id")
        if item.modality in paths:
            raise ValueError("Duplicate source for modality")
        paths[item.modality] = ROOT / item.path
    if not paths:
        raise ValueError("No observation supplied")
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(str(path))
    return paths, item


def predict(row, *, models=None, investigate=False, sensitivity=False):
    paths, item = sources(row)
    from .features import decode_audio, open_image
    from .fusion import fuse
    from .inference import get_models

    if models is None:
        models = get_models()
    evidence = []
    wave = image = None
    if "audio" in paths:
        sample = item if item and item.modality == "audio" else None
        start = sample.offset if sample else 0
        duration = (sample.duration or WINDOW_SECONDS) if sample else 60
        wave = decode_audio(
            paths["audio"],
            max_seconds=start + duration,
            sample_rate_target=32000,
            local_only=True,
            start_seconds=start,
        )
        evidence.append(models.analyze_audio(wave, 32000))
    if "image" in paths:
        image = open_image(paths["image"])
        image.thumbnail((1600, 1600))
        evidence.append(models.analyze_image(image))
    context = (row.get("latitude"), row.get("longitude"), row.get("timestamp"))
    if investigate or sensitivity:
        from .investigation import investigate as explain_evidence

        prediction, report = explain_evidence(evidence, *context, models=models)
        if sensitivity:
            from .sensitivity import add_sensitivity

            add_sensitivity(report, evidence, models, wave, image)
        return prediction, report
    return fuse(evidence, *context)


def process(line, use_adaption=False, *, models=None, investigate=False, sensitivity=False):
    identity = None
    try:
        row = json.loads(line)
        if isinstance(row, dict) and type(row.get("id")) in (str, int):
            identity = row["id"]
        with offline():
            result = predict(row, models=models, investigate=investigate, sensitivity=sensitivity)
            prediction, review = result if investigate or sensitivity else (result, None)
        if use_adaption:
            from .adaption_explain import explain

            prediction = explain(prediction)
        output = {"id": identity, **prediction.model_dump(mode="json")}
        if review is not None:
            output["investigation"] = review
        return output
    except Exception as exc:  # noqa: BLE001 - isolate decoder and model failures per row
        message = (
            str(exc)
            if type(exc) in (ValueError, FileNotFoundError, json.JSONDecodeError)
            else "Cannot process observation"
        )
        return {"id": identity, "error": {"code": type(exc).__name__, "message": message}}


def run(
    source, destination, use_adaption=False, *, models=None, investigate=False, sensitivity=False
):
    if source.resolve() == destination.resolve() or (
        destination.exists() and source.samefile(destination)
    ):
        raise ValueError("Choose a separate output file")
    start = time.perf_counter()
    count = errors = 0
    with source.open("rb") as handle, destination.open("w", encoding="utf8") as output:
        for line in handle:
            result = process(
                line, use_adaption, models=models, investigate=investigate, sensitivity=sensitivity
            )
            count += 1
            errors += int("error" in result)
            output.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    stats = {
        "rows": count,
        "errors": errors,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(json.dumps(stats), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--use-adaption", action="store_true")
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Include investigation with audio muting and image occlusion checks",
    )
    parser.add_argument(
        "--investigate",
        action="store_true",
        help="Include offline evidence, single-sensor decisions and review guidance",
    )
    parser.add_argument(
        "--audio-variant",
        choices=BATCH_AUDIO_VARIANTS,
        default=PRODUCTION_AUDIO,
        help="Use one audio model for this batch only. Use baseline for the historical BirdNET model.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    os.environ["BIOMATRIX_DEVICE"] = args.device
    with offline():
        import numpy as np
        import torch

        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        models = None
        if args.audio_variant != PRODUCTION_AUDIO:
            from .inference import WildlifeModels

            models = WildlifeModels(audio_variant=args.audio_variant)
    run(
        args.input,
        args.output,
        args.use_adaption,
        models=models,
        investigate=args.investigate,
        sensitivity=args.sensitivity,
    )


if __name__ == "__main__":
    main()
