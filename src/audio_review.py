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


class ReferencePolicy(NamedTuple):
    minimum_vote: float
    minimum_gap: float
    minimum_prior: float
    rescue_prior: float


# Frozen before test replay. See evaluate_reference_review.select_policy.
REFERENCE_REVIEW = ReferencePolicy(0.005, 0.05, 0.05, 0.30)


def reference_decisions(
    scores, prior, context, votes, outcomes, policy=REFERENCE_REVIEW, *, notes=None
):
    """Review the original leader without changing any species or novelty score."""
    status = np.asarray(outcomes)
    if (
        scores.ndim != 2
        or not len(scores)
        or scores.shape[1] < 2
        or scores.shape != prior.shape
        or scores.shape != votes.shape
        or context.shape != (len(scores), 2)
        or status.shape != (len(scores),)
        or not np.isin(status, ["known", "unknown", "ambiguous", "noise"]).all()
        or not all(
            np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1.000001
            for x in (scores, prior, context, votes)
        )
    ):
        raise ValueError("Invalid or unaligned reference evidence")
    top = scores.argmax(1)
    idx = np.arange(len(scores)), top
    peak = scores[idx]
    gap = peak - np.partition(scores, -2, axis=1)[:, -2]
    support = prior[idx]
    keep = (
        (gap >= policy.minimum_gap)
        & (support >= policy.minimum_prior)
        & (votes[idx] >= policy.minimum_vote)
    )
    # Rescue needs direct BirdNET agreement and a larger gap. A similar
    # reference alone can never promote a rejected or ambiguous call.
    rescue = (
        (gap >= 0.10)
        & (support >= policy.rescue_prior)
        & (top == prior.argmax(1))
        & (support > context[:, 0])
    )
    result = status.astype("U10")
    result[(status == "known") & ~(keep & (peak >= 0.15))] = "ambiguous"
    result[(status == "ambiguous") & rescue & (peak >= 0.15)] = "known"
    if notes is not None and len(result) == 1 and status[0] in ("known", "ambiguous"):
        checks = [("score", peak[0], 0.15)]
        if status[0] == "known":
            checks.extend(
                [
                    ("gap", gap[0], policy.minimum_gap),
                    ("BirdNET support", support[0], policy.minimum_prior),
                    ("reference vote", votes[idx][0], policy.minimum_vote),
                ]
            )
        else:
            checks.extend(
                [("gap", gap[0], 0.10), ("BirdNET support", support[0], policy.rescue_prior)]
            )
        details = [f"{key} {value:.5f} (minimum {minimum:g})" for key, value, minimum in checks]
        if status[0] == "ambiguous":
            agrees = top[0] == prior[0].argmax() and support[0] > context[0, 0]
            details.append(
                f"BirdNET leads locally and beats outside score {context[0, 0]:.5f} ({'yes' if agrees else 'no'})"
            )
        decision = (
            f"changed {status[0]} to {result[0]}"
            if result[0] != status[0]
            else f"retained {status[0]}"
        )
        notes.append(f"Reference review {decision}. " + ", ".join(details) + ".")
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
