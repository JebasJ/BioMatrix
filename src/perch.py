"""Extract Perch 2.0 features for the local four-second audio benchmarks."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from scipy.special import expit

from scripts.collect_perch import DESTINATION, FILES, verify

from .acoustic import window_batches
from .audio_expansion import EXPERIMENT
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES
from .evaluate_acoustic import extra_rows
from .train_calls import load_inputs

OUT = EXPERIMENT.parent / "perch"
PREPROCESS = "mono32k-4s-center-peak025-pad-v1"


def prepare_clips(clips):
    """Limit both encoders to the same 4 s, then center in Perch's 5 s input."""
    audio = np.asarray(clips, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[1] != 128000 or not np.isfinite(audio).all():
        raise ValueError("Expected finite 4 s mono clips at 32 kHz")
    audio = audio - audio.mean(axis=1, keepdims=True)
    audio *= 0.25 / np.maximum(np.abs(audio).max(axis=1, keepdims=True), 1e-8)
    return np.pad(audio, ((0, 0), (16000, 16000)))


def label_indices(classes, labels):
    result = []
    for name in classes:
        match = name if name in labels else BIRDNET_ALIASES.get(name)
        if labels.count(match) != 1:
            raise ValueError(f"Missing or ambiguous Perch label: {name}")
        result.append(labels.index(match))
    if len(result) != len(set(result)):
        raise ValueError("Duplicate Perch target")
    return np.array(result)


class PerchEncoder:
    def __init__(self, classes, device="cpu", model_dir=DESTINATION):
        import onnxruntime as ort

        for name in FILES:
            verify(model_dir / name)
        labels = (model_dir / "labels.csv").read_text().splitlines()[1:]
        self.indices = label_indices(classes, labels)
        self.other = np.ones(len(labels), bool)
        self.other[self.indices] = False
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if (
                not torch.cuda.is_available()
                or "CUDAExecutionProvider" not in ort.get_available_providers()
            ):
                raise RuntimeError("CUDA requires a GPU build of ONNX Runtime")
            providers.insert(
                0, ("CUDAExecutionProvider", {"use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC"})
            )
        self.session = ort.InferenceSession(
            str(model_dir / "perch_v2.onnx"), sess_options=options, providers=providers
        )
        if device == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Unexpected ONNX Runtime CPU fallback")
        self.runtime = f"{ort.__version__}/{self.session.get_providers()[0]}"

    def encode(self, clips):
        embeddings, logits = self.session.run(
            ["embedding", "label"], {"inputs": prepare_clips(clips)}
        )
        if not np.isfinite(embeddings).all() or not np.isfinite(logits).all():
            raise ValueError("Nonfinite Perch outputs")
        # Monotone scores for the existing transfer code, not calibrated probabilities.
        prior = expit(logits[:, self.indices])
        outside = logits[:, self.other].max(axis=1, keepdims=True)
        return prior, embeddings, outside


def datasets():
    rows, classes = load_inputs()
    expansion = list(map(json.loads, (EXPERIMENT / "manifest.jsonl").read_text().splitlines()))
    return classes, {"original": rows, "expansion": expansion, "additional": extra_rows(classes)}


def fingerprint(rows, classes):
    info = [PREPROCESS, FILES, classes, [(r["id"], r["path"], r["offset"]) for r in rows]]
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def extract(encoder, name, rows, classes):
    path = OUT / f"{name}.npz"
    expected = fingerprint(rows, classes)
    if path.exists():
        with np.load(path) as saved:
            if saved["fingerprint"].item() != expected:
                raise ValueError(f"Input changed for {name}. Move the old cache before refitting.")
            print("Cached", name, len(rows), saved["runtime"].item(), flush=True)
            return
    start = time.perf_counter()
    priors, embeddings, contexts, order = [], [], [], []
    for indices, clips in window_batches(rows, batch_size=12):
        prior, embedding, context = encoder.encode(clips)
        priors.append(prior)
        embeddings.append(embedding)
        contexts.append(context)
        order.extend(indices)
        if len(order) % 600 == 0:
            print(
                name,
                len(order),
                "/",
                len(rows),
                round(time.perf_counter() - start, 1),
                "s",
                flush=True,
            )
    if sorted(order) != list(range(len(rows))):
        raise ValueError("Missing or repeated clips")
    restore = np.argsort(order)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        fingerprint=expected,
        runtime=encoder.runtime,
        indices=encoder.indices,
        ids=[r["id"] for r in rows],
        classes=classes,
        prior=np.concatenate(priors)[restore],
        embeddings=np.concatenate(embeddings)[restore],
        context=np.concatenate(contexts)[restore],
    )
    tmp.replace(path)
    print("Saved", name, len(order), round(time.perf_counter() - start, 1), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with offline():
        classes, groups = datasets()
        encoder = PerchEncoder(classes, args.device)
        print(encoder.runtime, "mapped", len(encoder.indices), flush=True)
        for name, rows in groups.items():
            extract(encoder, name, rows, classes)


if __name__ == "__main__":
    main()
