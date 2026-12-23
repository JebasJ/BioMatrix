"""Mapped bird recognition with separately protected unfamiliar and noise decisions."""

from typing import NamedTuple

import numpy as np

from .acoustic import legacy_inputs, score_windows
from .audio_rank import reference_votes
from .monotonic_review import monotonic_scores


class SpeciesPolicy(NamedTuple):
    prior_weight: float
    reference_gain: float
    minimum_prior: float | None
    outside_gap: float | None


# Selected on the original validation split by src.evaluate_audio_production.
POLICY = SpeciesPolicy(0.35, 2.0, None, None)


def preserve_peak(scores, peak):
    return scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-12) * peak


def apply_policy(baseline, prior, context, votes, outcomes, policy):
    """Rank with mapped acoustic evidence and gate known decisions independently."""
    statuses = np.asarray(outcomes, dtype="U10")
    if (
        baseline.ndim != 2
        or baseline.shape[1] < 2
        or prior.shape != baseline.shape
        or votes.shape != baseline.shape
        or statuses.shape != (len(baseline),)
        or not all(np.isfinite(x).all() for x in (baseline, prior, votes))
    ):
        raise ValueError("Misaligned or invalid audio scores")

    peak = baseline.max(axis=1, keepdims=True)
    local = prior.max(axis=1, keepdims=True)
    # When acoustic scores approach zero, their relative differences are unreliable.
    weight = policy.prior_weight * np.minimum(1, local / 0.05)
    mixed = (1 - weight) * preserve_peak(baseline, 1) + weight * preserve_peak(prior, 1)
    multi = preserve_peak(mixed, peak)
    boosted = mixed * (1 + policy.reference_gain * preserve_peak(votes, 1))
    proposed = preserve_peak(boosted, peak)

    # Single-label reference softmax boosts only one species and would otherwise divide
    # secondary co-calling species by (1 + reference_gain). Restore secondary scores
    # supported by both baseline and mapped-blended evidence without changing the
    # winner or shrinking any >=0.10 decisive fusion margin.
    order = np.argsort(-proposed, axis=1, kind="stable")
    winner = order[:, 0]
    runner = order[:, 1]
    rows_idx = np.arange(len(proposed))
    top_v = proposed[rows_idx, winner]
    sec_v = proposed[rows_idx, runner]
    cap = np.where(
        top_v - sec_v >= 0.10,
        np.maximum(sec_v, top_v - 0.10),
        np.maximum(top_v - 1e-4, 0.0),
    )
    floor = np.minimum(multi, baseline)
    proposed = np.maximum(proposed, np.minimum(floor, cap[:, None]))
    proposed[rows_idx, winner] = top_v

    # Keep the original four review hypotheses strictly in ranks 0..3 on unfamiliar
    # segments (preserving segment review limit=4), while keeping rank 5+ non-zero
    # below rank 4 so recording-level candidates (limit=5) retain overlapping calls.
    for i in np.flatnonzero(statuses == "unknown"):
        orig4 = np.argsort(-baseline[i], kind="stable")[:4]
        mask4 = np.zeros(baseline.shape[1], dtype=bool)
        mask4[orig4] = True
        in4 = preserve_peak(np.where(mask4, proposed[i], 0.0)[None, :], peak[i : i + 1])[0]
        floor4 = float(in4[orig4].min())
        rest = np.where(~mask4, proposed[i], 0.0)
        if rest.max() > 0 and floor4 > 0:
            rest = np.minimum(rest, floor4 * 0.99)
        proposed[i] = np.where(mask4, in4, rest)
    proposed[statuses == "noise"] = baseline[statuses == "noise"]

    if policy.minimum_prior is not None and policy.outside_gap is not None:
        _, gap = monotonic_scores(prior, context)
        support = prior[rows_idx, proposed.argmax(axis=1)]
        # An uncertain name may be deferred. An unfamiliar alert cannot be promoted.
        statuses[
            (statuses == "known") & ((support < policy.minimum_prior) | (gap > policy.outside_gap))
        ] = "ambiguous"
    return proposed, statuses.tolist()


def guarded_scores(bundle, prior, embeddings, context, exact_matched, bank, policy):
    """Keep the original novelty/noise score inputs and use mapped ranking for names."""
    original, outside = legacy_inputs(prior, context[:, :2], exact_matched)
    baseline, noise, novelty, outcomes = score_windows(
        bundle, original, embeddings, outside, exact_matched
    )
    votes = reference_votes(embeddings, *bank)
    scores, decisions = apply_policy(baseline, prior, context, votes, outcomes, policy)
    return scores, noise, novelty, decisions
