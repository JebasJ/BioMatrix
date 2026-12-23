"""Find similar four-second calls across independent sessions without class scores."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from .features import audio_quality
from .open_set import unit_vectors

WIDTH = 4 * 32000


@dataclass
class Recording:
    id: str | int
    group: str | None
    path: Path | None
    offset: float
    vectors: np.ndarray
    fingerprints: list[bytes | None]
    eligible: np.ndarray | None = None


def recording_clips(samples):
    """Preserve the audio grid, including silent windows, for stable user timestamps."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected finite, nonempty mono audio")
    clips = np.pad(samples, (0, -len(samples) % WIDTH)).reshape(-1, WIDTH)
    fingerprints = [hashlib.sha256(x.tobytes()).digest() if x.any() else None for x in clips]
    return clips, fingerprints


def index_recording(encoder, samples, *, id, group=None, path=None, offset=0, noise_bundle=None):
    clips, fingerprints = recording_clips(samples)
    # TorchScript specializes the graph after the first batch of each size.
    # Keep one execution path so scores don't depend on which file came first.
    with torch.jit.optimized_execution(False):
        chunks = []
        for i in range(0, len(clips), 8):
            opts = (
                {"return_context": True}
                if noise_bundle and noise_bundle.get("use_global_context")
                else {}
            )
            chunks.append(encoder.encode(clips[i : i + 8], sample_rate=32000, **opts))
    vectors = np.concatenate([c[1] for c in chunks])
    if len(vectors) != len(clips) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding output")
    eligible = None
    if noise_bundle is not None:
        # The frozen classifier expects raw embeddings and the original BirdNET context.
        features = vectors
        if noise_bundle.get("use_global_context"):
            features = np.column_stack((vectors, np.concatenate([c[2] for c in chunks])))
        noise = noise_bundle["noise_classifier"].predict_proba(features)[:, 1]
        quality = np.array([audio_quality(x) for x in resample_poly(clips, 1, 2, axis=1)])
        eligible = (noise < noise_bundle["calibration"]["noise_threshold"]) & (quality >= 0.025)
    return Recording(id, group, path, offset, unit_vectors(vectors), fingerprints, eligible)


def find_matches(query, window, gallery, limit=5):
    """Max cosine per recording, then keep only the strongest match per session."""
    if limit < 1 or not 0 <= window < len(query.vectors):
        raise ValueError("Invalid limit or query window")
    if query.fingerprints[window] is None:
        raise ValueError("Silent query window")
    exclude = set(query.fingerprints) - {None}
    candidates = []
    for item in gallery:
        if (
            item.id == query.id
            or (query.path is not None and item.path == query.path)
            or (query.group is not None and item.group == query.group)
            or not exclude.isdisjoint(item.fingerprints)
        ):
            continue
        scores = np.clip(item.vectors @ query.vectors[window], -1, 1)
        valid = np.array([h is not None for h in item.fingerprints])
        if valid.any():
            i = int(np.where(valid, scores, -np.inf).argmax())
            candidates.append((float(scores[i]), item, i))
    matches, groups, seen = [], set(), set()
    for score, item, i in sorted(candidates, key=lambda x: -x[0]):
        if item.group in groups or item.fingerprints[i] in seen:
            continue
        if item.group is not None:
            groups.add(item.group)
        seen.add(item.fingerprints[i])
        matches.append({"id": item.id, "start_s": item.offset + 4 * i, "cosine": score})
        if len(matches) == limit:
            break
    return matches
