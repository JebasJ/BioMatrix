"""Experimental four-second recognition. The production classifier stays unchanged."""

from typing import NamedTuple

import numpy as np

from src.audio_rank import reference_votes
from src.monotonic_review import monotonic_decisions, monotonic_scores


class Policy(NamedTuple):
    reference_gain: float
    min_vote: float
    rescue: float


# Selected on the validation replay. The new paired recordings are for evaluation only.
FROZEN = Policy(2.0, 0.10, 0.30)


def reference_review(ev, votes, policy=FROZEN):
    """Use training exemplars to rank weak calls. A vote cannot increase peak confidence."""
    prior = ev["prior"]
    base = ev["scores"]
    if (
        votes.shape != prior.shape
        or base.shape != prior.shape
        or prior.ndim != 2
        or prior.shape[1] < 2
        or np.asarray(ev["base"]).shape != (len(base),)
        or not all(
            np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all() for x in (base, prior, votes)
        )
    ):
        raise ValueError("Invalid or misaligned reference evidence")
    local, gap = monotonic_scores(prior, ev["context"])
    clear = (local >= 0.30) & (local - np.partition(prior, -2)[:, -2] >= 0.10)
    support = votes / np.maximum(votes.max(1, keepdims=True), 1e-12)
    proposal = base * (1 + policy.reference_gain * support)
    scaled = proposal / np.maximum(proposal.max(1, keepdims=True), 1e-12)
    scores = np.where(clear[:, None], base, scaled * base.max(1, keepdims=True))
    top = scores.argmax(1)
    margin = scores.max(1) - np.partition(scores, -2)[:, -2]
    confirmed = (
        (top == prior.argmax(1))
        & (gap < 0)
        & (margin >= 0.10)
        & (votes[np.arange(len(top)), top] >= policy.min_vote)
        & (scores.max(1) >= 0.15)
    )
    decision = np.array(ev["base"], dtype="U10", copy=True)
    decision[(decision == "known") & ~(confirmed & (local >= 0.15))] = "ambiguous"
    biological = decision != "noise"
    decision[biological & confirmed & (local >= policy.rescue)] = "known"
    decision[biological & ((local < 0.02) | (gap >= 1))] = "unknown"
    return scores, decision


def methods(ev, bank, noise_cutoff):
    prior = ev["prior"]
    mapped = monotonic_decisions(prior, prior, ev["context"], ev["noise"], noise_cutoff)
    return {
        "default": (ev["scores"], ev["base"]),
        "mapped_bn_mono": (prior, np.where(ev["silent"], "noise", mapped)),
        "reference_guard": reference_review(ev, reference_votes(ev["embedding"], *bank)),
    }
