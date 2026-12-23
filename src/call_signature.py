"""Label-free spectral and temporal features for comparing four-second calls."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from .open_set import unit_vectors


def signature(clip):
    """Pool foreground pitch bands and envelope modulation rates independently."""
    samples = np.asarray(clip, dtype=np.float32)
    if samples.shape != (128000,) or not np.isfinite(samples).all():
        raise ValueError("Expected four finite seconds of mono audio at 32 kHz")
    peak = float(np.abs(samples).max())
    if peak == 0:
        return np.zeros(114, dtype=np.float32)
    # A Hann frame spans 32 ms with an 8 ms step. Pool four bins per 125 Hz band.
    frames = np.lib.stride_tricks.sliding_window_view(samples / peak, 1024)[::256]
    bins = np.abs(rfft(frames * np.hanning(1024).astype(np.float32), axis=1))[:, 8:264]
    bands = np.linalg.norm(bins.reshape(len(frames), 64, 4), axis=2)
    # Remove the persistent floor in each band. Keep short, repeated events.
    active = np.maximum(bands - np.quantile(bands, 0.2, axis=0), 0)
    envelope = np.sqrt(active)
    spectrum = gaussian_filter1d(np.mean(active, axis=0), 0.7)
    centered = (envelope - envelope.mean(axis=0)) * np.hanning(len(frames))[:, None]
    # 125 frames/s, 500-point FFT. Ignore DC and slow fades below 1 Hz.
    modulation = np.abs(rfft(centered, n=500, axis=0)[4:204])
    rates = np.linalg.norm(modulation.reshape(50, -1), axis=1)
    return unit_vectors(
        np.concatenate([unit_vectors(x[None, :])[0] for x in (spectrum, rates)])[None, :]
    )[0]


def signature_features(clips, embeddings):
    if len(clips) != len(embeddings) or not len(clips) or not np.isfinite(embeddings).all():
        raise ValueError("Missing or invalid aligned embeddings")
    signal = np.stack([signature(clip) for clip in clips])
    return {
        "signature": signal,
        "whole_signature": unit_vectors(np.column_stack((unit_vectors(embeddings), signal))),
    }


def disjoint_pairs(similarity, groups, budget=5):
    """Highest cosine first, using each recording session at most once."""
    if (
        similarity.shape != (len(groups), len(groups))
        or not np.isfinite(similarity).all()
        or budget < 1
    ):
        raise ValueError("Invalid pair scores or budget")
    left, right = np.triu_indices(len(groups), 1)
    used = set()
    pairs = []
    for pos in np.argsort(-similarity[left, right], kind="stable"):
        i, j = int(left[pos]), int(right[pos])
        if groups[i] == groups[j] or groups[i] in used or groups[j] in used:
            continue
        used.update((groups[i], groups[j]))
        pairs.append((i, j))
        if len(pairs) == budget:
            break
    return pairs
