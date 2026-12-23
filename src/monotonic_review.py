"""Validation-selected monotonic open-set review policies for frozen BirdNET outputs."""

from typing import NamedTuple

import numpy as np
from sklearn.metrics import f1_score

from .birdnet_features import score_logits


class MonotonicPolicy(NamedTuple):
    tau_local: float
    tau_gap: float
    amb_local: float
    amb_gap: float
    min_species: float
    min_margin: float
    low_local_as_unknown: bool


# Frozen from 1,063-row validation selection in select_monotonic_policy.
MONOTONIC_UNKNOWN = MonotonicPolicy(0.02, 1.0, 0.05, 0.5, 0.15, 0.10, True)
MONOTONIC_CAUTIOUS = MonotonicPolicy(0.15, 2.0, 0.05, 0.5, 0.15, 0.10, False)


def monotonic_scores(prior, context):
    """Return local evidence max and outside-animal vs local logit margin."""
    prior = np.asarray(prior, dtype=np.float32)
    context = np.asarray(context, dtype=np.float32)
    if (
        prior.ndim != 2
        or prior.shape[1] == 0
        or context.ndim != 2
        or context.shape[0] != len(prior)
        or context.shape[1] < 3
        or not np.isfinite(prior).all()
        or not np.isfinite(context).all()
    ):
        raise ValueError("Invalid prior or 4-channel context inputs")
    mapped_local = prior.max(axis=1)
    outside_animal = context[:, 2]
    logit_gap = score_logits(outside_animal) - score_logits(mapped_local)
    return mapped_local, logit_gap


def monotonic_decisions(scores, prior, context, noise, noise_threshold, policy=MONOTONIC_UNKNOWN):
    """Apply sign-guaranteed open-set gating without changing species rankings.

    Higher local BirdNET evidence never increases novelty; higher outside-animal
    evidence never decreases novelty; noise rejection remains isolated in its own gate;
    and a 'known' outcome always clears the species display floor and margin.
    """
    scores = np.asarray(scores, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    if (
        scores.ndim != 2
        or scores.shape[1] < 2
        or noise.shape != (len(scores),)
        or not np.isfinite(scores).all()
        or not np.isfinite(noise).all()
    ):
        raise ValueError("Invalid or unaligned scores or noise inputs")
    mapped_local, logit_gap = monotonic_scores(prior, context)
    if len(mapped_local) != len(scores):
        raise ValueError("Prior length mismatch")
    top = scores.max(axis=1)
    margin = top - np.partition(scores, -2, axis=1)[:, -2]
    result = np.full(len(scores), "known", dtype="U10")
    ambiguous = (
        (mapped_local < policy.tau_local + policy.amb_local)
        | (logit_gap >= policy.tau_gap - policy.amb_gap)
        | (top < policy.min_species)
        | (margin < policy.min_margin)
    )
    unknown = logit_gap >= policy.tau_gap
    if policy.low_local_as_unknown:
        unknown = unknown | (mapped_local < policy.tau_local)
    result[ambiguous] = "ambiguous"
    result[unknown] = "unknown"
    result[noise >= noise_threshold] = "noise"
    return result.tolist()


def select_monotonic_policy(
    scores,
    prior,
    context,
    noise,
    kinds,
    noise_threshold,
    *,
    low_local_as_unknown=True,
    max_false_unknown=0.20,
    amb_local=0.05,
    amb_gap=0.5,
    min_species=0.15,
    min_margin=0.10,
):
    """Select (tau_local, tau_gap) strictly on validation with the standard false-unknown cap."""
    kinds = np.asarray(kinds)
    bio = kinds != "noise"
    known = kinds == "known"
    unknown_target = kinds[bio] == "unknown"
    best = None
    for tau_local in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15):
        for tau_gap in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            policy = MonotonicPolicy(
                tau_local,
                tau_gap,
                amb_local,
                amb_gap,
                min_species,
                min_margin,
                low_local_as_unknown,
            )
            decisions = np.asarray(
                monotonic_decisions(scores, prior, context, noise, noise_threshold, policy)
            )
            if (decisions[known] == "unknown").mean() > max_false_unknown:
                continue
            uf1 = f1_score(
                unknown_target,
                decisions[bio] == "unknown",
                average="macro",
                zero_division=0,
            )
            unknown_accepted = int(((decisions == "known") & (kinds == "unknown")).sum())
            rank = (round(float(uf1), 4), -unknown_accepted, tau_local, tau_gap)
            if best is None or rank > best[0]:
                best = (rank, policy)
    if best is None:
        raise ValueError("No monotonic policy met the validation false-unknown cap")
    return best[1]
