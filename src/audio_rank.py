"""Optional known-call reranking with a bank of training-only BirdNET examples."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .birdnet_features import BIRDNET_ALIASES
from .config import MODELS

OUT = MODELS / "audio_rank"
RADIUS = 15  # non-overlapping four-second windows on each side
TEMPERATURE = 0.02
DISPLAY_FLOOR = 0.025


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_references(classes, encoder_path, *, head_path=None):
    """Check the vocabulary and encoder, plus the screened head if used for ranking."""
    with np.load(OUT / "references.npz", allow_pickle=False) as bank:
        if (
            bank["classes"].tolist() != classes
            or str(bank["encoder_sha256"]) != digest(encoder_path)
            or (head_path is not None and str(bank["head_sha256"]) != digest(head_path))
            or bank["targets"].shape != (len(bank["embeddings"]), len(classes))
        ):
            raise ValueError(
                "Incompatible audio reference bank. Rebuild with src.evaluate_audio_rank"
            )
        return bank["embeddings"], bank["targets"]


def load_ranker(classes, encoder_path):
    import joblib

    path = MODELS / "birdnet_screened" / "birdnet_transfer.joblib"
    x, y = load_references(classes, encoder_path, head_path=path)
    model = joblib.load(path)
    if model["classes"] != classes or model.get("aliases") != BIRDNET_ALIASES:
        raise ValueError("Expected matching screened BirdNET vocabulary")
    return model["classifier"], x, y


def reference_votes(embeddings, references, targets):
    """Distribute one vote per query across focal recordings by cosine similarity."""
    x, bank, y = map(np.asarray, (embeddings, references, targets))
    if (
        x.ndim != 2
        or bank.ndim != 2
        or y.ndim != 2
        or not len(x)
        or not len(bank)
        or x.shape[1] != bank.shape[1]
        or len(bank) != len(y)
        or y.shape[1] < 2
        or not all(np.isfinite(a).all() for a in (x, bank, y))
        or not np.isin(y, [0, 1]).all()
        or not (y.sum(1) == 1).all()
    ):
        raise ValueError("Expected aligned embeddings and one species per reference recording")

    def unit(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    return softmax((unit(x) @ unit(bank).T) / TEMPERATURE, axis=1) @ y


def neighborhood(votes, radius=RADIUS):
    """Average over one contiguous stream. Never join files or overlapping strides."""
    if radius < 0 or votes.ndim != 2 or not len(votes):
        raise ValueError("Expected a nonempty sequence and a nonnegative radius")
    prefix = np.pad(np.cumsum(votes, axis=0, dtype=np.float64), ((1, 0), (0, 0)))
    i = np.arange(len(votes))
    left, right = np.maximum(i - radius, 0), np.minimum(i + radius + 1, len(votes))
    return (prefix[right] - prefix[left]) / (right - left)[:, None]


def rank_scores(prior, ridge, votes):
    """Use recurring matches to reinforce current BirdNET evidence. Scores are uncalibrated."""
    if (
        prior.ndim != 2
        or not len(prior)
        or prior.shape[1] < 2
        or prior.shape != ridge.shape
        or prior.shape != votes.shape
        or not all(
            np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1.000001
            for x in (prior, ridge, votes)
        )
    ):
        raise ValueError("Invalid or unaligned species evidence")
    support = votes / np.maximum(votes.max(axis=1, keepdims=True), 1e-8)
    return (np.sqrt(prior) * (1 + 2 * support) + 0.35 * ridge) / 3.35


def rerank_known(original, proposed, outcomes):
    """Keep rejection, empty predictions and the original confidence ceiling intact."""
    decisions = np.asarray(outcomes)
    if (
        original.ndim != 2
        or original.shape != proposed.shape
        or decisions.shape != (len(original),)
        or not all(
            np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (original, proposed)
        )
    ):
        raise ValueError("Invalid or unaligned reranking inputs")
    peak = original.max(1)
    new_peak = proposed.max(1)
    change = (decisions == "known") & (peak >= DISPLAY_FLOOR) & (new_peak >= DISPLAY_FLOOR)
    result = original.copy()
    cap = np.minimum(1, peak[change] / new_peak[change])
    result[change] = np.minimum(proposed[change] * cap[:, None], peak[change, None])
    return result
