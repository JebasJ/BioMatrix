"""Batch inference for the original classifier and the acoustic experiment."""

from collections import defaultdict

import numpy as np
import torch

from .birdnet_features import acoustic_scores, combined_probabilities, outside_score
from .call_detector import RATE, SAMPLES, CallDetector, call_spectra, predict_calls
from .config import ROOT
from .features import decode_audio
from .open_set import assess


def window_batches(rows, batch_size=12, indices=None):
    """Decode each recording once and return original row indices with padded clips."""
    paths = defaultdict(list)
    for i in range(len(rows)) if indices is None else indices:
        paths[rows[i]["path"]].append(i)
    ids, clips = [], []
    for path, members in paths.items():
        wave = decode_audio(ROOT / path, sample_rate_target=RATE)
        for i in members:
            start = round(rows[i]["offset"] * RATE)
            clip = wave[start : start + SAMPLES]
            ids.append(i)
            clips.append(np.pad(clip, (0, SAMPLES - len(clip))))
            if len(ids) == batch_size:
                yield ids, clips
                ids, clips = [], []
    if ids:
        yield ids, clips


def load_detector(bundle, device):
    model = CallDetector(len(bundle["classes"]))
    model.load_state_dict({k: torch.from_numpy(v) for k, v in bundle["call_state"].items()})
    return model.to(device).eval()


def score_windows(bundle, prior, embedding, context, matched, calls=None):
    if calls is None:
        scores = combined_probabilities(
            bundle["classifier"], embedding, prior, matched, bundle["weight"]
        )
        novelty = None
    else:
        scores = acoustic_scores(bundle, embedding, prior, calls)
        novelty = outside_score(prior, context)
    noise_features = (
        np.concatenate([embedding, context], axis=1) if context is not None else embedding
    )
    noise = bundle["noise_classifier"].predict_proba(noise_features)[:, 1]
    novelty, outcomes = assess(
        scores,
        embedding,
        noise,
        bundle["prototypes"],
        bundle["calibration"],
        bundle.get("novelty_model"),
        context,
        novelty,
    )
    return scores, noise, novelty, outcomes


def encode_windows(encoder, clips, detector=None, context=True, *, global_scores=None):
    """Both models see the same four-second, mono 32 kHz clips."""
    options = {"global_scores": global_scores} if global_scores is not None else {}
    result = encoder.encode(clips, 32000, return_context=context, **options)
    prior, embedding = result[:2]
    calls = None
    if detector is not None:
        wave = torch.as_tensor(np.stack(clips), device=encoder.device, dtype=torch.float32)
        calls = predict_calls(detector, call_spectra(wave).half())
    return prior, embedding, result[2] if context else None, calls


def legacy_inputs(prior, context, legacy_matched):
    """Reconstruct the original outside maximum for previously unmapped species."""
    original = prior.copy()
    outside = context.copy()
    if not legacy_matched.all():
        outside[:, 0] = np.maximum(outside[:, 0], original[:, ~legacy_matched].max(1))
        original[:, ~legacy_matched] = 0
    return original, outside


def transfer_features(x, prior, head):
    from sklearn.preprocessing import normalize

    from .birdnet_features import score_logits

    local = normalize(x) @ head["weight"].T + head["bias"]
    local = (local - head["mean"]) / head["std"]
    bird = score_logits(prior)
    # Shared coefficients across classes limit overfitting to class frequencies.
    return np.stack(
        (bird, local, bird - bird.max(1, keepdims=True), local - local.max(1, keepdims=True)),
        axis=-1,
    )


def transfer_scores(x, prior, model):
    """Rank species with the externally augmented head, independently of rejection."""
    from scipy.special import expit

    return expit(transfer_features(x, prior, model["head"]) @ model["coef"] + model["bias"])
