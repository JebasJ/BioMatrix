"""Optional accept/review decisions on top of frozen production BirdNET scores."""

from typing import NamedTuple

import numpy as np

from .birdnet_features import score_logits


class ReviewPolicy(NamedTuple):
    minimum_gap: float
    rescue_confidence: float
    outside_logit_gap: float


# Validation-only search in evaluate_audio_review.select_policy.
MARGIN_REVIEW = ReviewPolicy(0.10, 0.50, 0.0)


def review_decisions(scores, prior, context, outcomes, policy=MARGIN_REVIEW):
    """Keep the original ranking. Only move between known and ambiguous.

    The prior and outside maximum here use the mapped vocabulary. The original
    classifier and novelty score still use their exact-name inputs.
    """
    status = np.asarray(outcomes, dtype="U10")
    if (
        scores.ndim != 2
        or scores.shape[1] < 2
        or prior.shape != scores.shape
        or context.shape != (len(status), 2)
        or status.shape != (len(scores),)
        or not all(np.isfinite(x).all() for x in (scores, prior, context))
    ):
        raise ValueError("Invalid or unaligned review evidence")
    top = scores.argmax(axis=1)
    first = scores[np.arange(len(top)), top]
    gap = first - np.partition(scores, -2, axis=1)[:, -2]
    supported = (
        (top == prior.argmax(axis=1))
        & (first >= policy.rescue_confidence)
        & (score_logits(prior.max(1)) - score_logits(context[:, 0]) > policy.outside_logit_gap)
    )
    result = status.copy()
    result[(status == "known") & (gap < policy.minimum_gap)] = "ambiguous"
    result[(status == "ambiguous") & (gap >= policy.minimum_gap) & supported] = "known"
    return result.tolist()


class NoisePolicy(NamedTuple):
    minimum_score: float
    minimum_logit_gap: float


# Selected on validation by evaluate_noise.select_policy with no new noise false alarms.
NOISE_REVIEW = NoisePolicy(0.25, 2.5)


def wildlife_evidence(prior, context):
    """Contrast nonlocal animal scores with local species, human and equipment scores."""
    if (
        prior.ndim != 2
        or prior.shape[1] == 0
        or context.shape != (len(prior), 4)
        or not all(np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all() for x in (prior, context))
    ):
        raise ValueError("Invalid wildlife evidence")
    animal = context[:, 2]
    competitor = np.maximum.reduce([prior.max(axis=1), context[:, 1], context[:, 3]])
    return animal, score_logits(animal) - score_logits(competitor)


def recover_unknowns(outcomes, novelty, calibration, evidence, policy=NOISE_REVIEW):
    """Only let strong nonlocal animal evidence overturn a noise veto for review."""
    status = np.asarray(outcomes, dtype="U10")
    animal, gap = evidence
    if status.ndim != 1 or any(
        values.shape != status.shape or not np.isfinite(values).all()
        for values in (animal, gap, novelty)
    ):
        raise ValueError("Unaligned noise decisions")
    recovered = (
        (status == "noise")
        & (novelty >= calibration["novelty_threshold"] + calibration["ambiguous_margin"])
        & (animal >= policy.minimum_score)
        & (gap >= policy.minimum_logit_gap)
    )
    return np.where(recovered, "unknown", status).tolist()
