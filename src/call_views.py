"""Compare time-local BirdNET views without giving inference any annotation times."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .acoustic import window_batches
from .audio_expansion import EXPERIMENT
from .config import ROOT, SEED
from .train_calls import boxes

CACHE = EXPERIMENT.parent / "call_views"
RATE = 32000


def encoder_digest(encoder):
    with Path(encoder.model_path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def short_views(clips):
    """Three two-second views with 50% overlap, padded symmetrically to three seconds."""
    x = np.asarray(clips, dtype=np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != 4 * RATE or not np.isfinite(x).all():
        raise ValueError("Expected finite four-second mono 32 kHz clips")
    windows = np.stack([x[:, i * RATE : (i + 2) * RATE] for i in range(3)], axis=1)
    return np.pad(windows, ((0, 0), (0, 0), (RATE // 2, RATE // 2)))


def overlaps(row, annotations, offset, duration):
    """Intersect only existing training labels, using the manifest overlap requirement."""
    if row["split"] != "train" or row["kind"] != "known":
        raise ValueError("Training labels only")
    for species, start, end, *_ in annotations:
        if species not in row["labels"] or end <= start:
            continue
        left = max(start, row["offset"] + offset)
        right = min(end, row["offset"] + offset + duration)
        if right - left < min(0.15, (end - start) * 0.5):
            continue
        yield species, right - left, (left + right) * 0.5 - row["offset"]


def centered_index(row, annotations):
    """Target the midpoint of the longest visible labelled interval in a training window."""
    choices = [(length, -middle) for _, length, middle in overlaps(row, annotations, 0, 4)]
    if not choices:
        raise ValueError(f"Missing training annotation for {row['id']}")
    center = -max(choices)[1]
    return int(np.argmin(np.abs(np.array([1.0, 2.0, 3.0]) - center)))


def training_crops(rows, classes):
    """Shuffle offsets within each file so control and treatment have equal crop counts."""
    ann = boxes(classes)
    indices = []
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        name = Path(row["path"]).name
        indices.append(centered_index(row, ann[name]))
        groups[name].append(i)
    centered = np.array(indices)
    control = centered.copy()
    rng = np.random.default_rng(SEED)
    for name in sorted(groups):
        idx = groups[name]
        control[idx] = rng.permutation(centered[idx])

    def targets(positions):
        local = []
        for row, start in zip(rows, positions, strict=True):
            items = ann[Path(row["path"]).name]
            present = {sp for sp, _, _ in overlaps(row, items, int(start), 2)}
            local.append([sp in present for sp in classes])
        return np.array(local, dtype=bool)

    return {"centered": (centered, targets(centered)), "shuffled": (control, targets(control))}


def extract(encoder, clips):
    views = short_views(clips).reshape(-1, 3 * RATE)
    with torch.inference_mode():
        probabilities, embeddings = encoder.model(torch.from_numpy(views).to(encoder.device))
    scores = probabilities[:, encoder.indices].cpu().numpy()
    return scores.reshape(len(clips), 3, -1), embeddings.cpu().numpy().reshape(len(clips), 3, -1)


def fingerprint(rows, classes, indices, weights):
    paths = sorted({r["path"] for r in rows})
    files = {}
    for path in paths:
        with (ROOT / path).open("rb") as f:
            files[path] = hashlib.file_digest(f, "sha256").hexdigest()
    config = [
        "two-second-half-overlap-pad-v1",
        RATE,
        weights,
        indices,
        classes,
        files,
        [(r["id"], r["path"], r["offset"]) for r in rows],
    ]
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def features(name, rows, encoder, classes, weights):
    """Cache label-blind crops on the data volume. Rebuild on signal or model changes."""
    if not rows or not encoder.matched.all() or len(set(encoder.indices)) != len(classes):
        raise ValueError("Missing rows or ambiguous BirdNET mapping")
    key = fingerprint(rows, classes, encoder.indices, weights)
    path = CACHE / f"{name}.npz"
    if path.exists():
        with np.load(path) as f:
            if f["fingerprint"].item() == key:
                return f["prior"], f["embeddings"]
    print("Encoding", name, len(rows), flush=True)
    batches, order = [], []
    for ids, clips in window_batches(rows, batch_size=8):
        batches.append(extract(encoder, clips))
        order.extend(ids)
    if sorted(order) != list(range(len(rows))):
        raise ValueError("Unaligned BirdNET inputs")
    index = np.argsort(order)
    prior, embeddings = [np.concatenate(v)[index] for v in zip(*batches)]
    CACHE.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, prior=prior, embeddings=embeddings, fingerprint=key)
    temp.replace(path)
    return prior, embeddings
