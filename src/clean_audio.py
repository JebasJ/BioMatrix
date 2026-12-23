"""Validation-selected clean pretrained audio ranking and dual-encoder open-set gates."""

from typing import NamedTuple

import numpy as np
from scipy.special import expit
from sklearn.metrics import f1_score

from .birdnet_features import score_logits
from .monotonic_review import monotonic_scores

# Fixed global offset aligning Perch 2.0 raw logits (~+0.5 mean) to BirdNET 3.0 (~-7.2 mean).
PERCH_LOGIT_SHIFT = 7.7


class DualMonotonicPolicy(NamedTuple):
    tau_local: float
    tau_gap: float
    amb_local: float
    amb_gap: float
    min_species: float
    min_margin: float
    perch_weight: float
    low_local_as_unknown: bool


# Frozen from 307-group 1,063-row validation selection in select_dual_policy.
DUAL_MONOTONIC_UNKNOWN = DualMonotonicPolicy(0.02, 2.0, 0.05, 0.5, 0.15, 0.10, 0.5, True)
DUAL_MONOTONIC_CAUTIOUS = DualMonotonicPolicy(0.15, 2.0, 0.05, 0.5, 0.15, 0.10, 0.5, False)


def dual_open_set_signals(bn_prior, bn_context, perch_prior, perch_outside_logit, perch_weight=0.5):
    """Combine mapped BirdNET and Perch open-set margins without fitted species weights."""
    bn_local, bn_gap = monotonic_scores(bn_prior, bn_context)
    perch_prior = np.asarray(perch_prior, dtype=np.float32)
    perch_outside = np.asarray(perch_outside_logit, dtype=np.float32).reshape(-1)
    if (
        perch_prior.ndim != 2
        or perch_prior.shape != np.asarray(bn_prior).shape
        or len(perch_outside) != len(bn_local)
        or not np.isfinite(perch_prior).all()
        or not np.isfinite(perch_outside).all()
        or not 0.0 <= perch_weight <= 1.0
    ):
        raise ValueError("Invalid or misaligned Perch open-set inputs")
    perch_local_logit = score_logits(perch_prior).max(axis=1)
    perch_gap = perch_outside - perch_local_logit
    perch_local = expit(perch_local_logit - PERCH_LOGIT_SHIFT)
    dual_local = np.maximum(bn_local, perch_local)
    dual_gap = (1.0 - perch_weight) * bn_gap + perch_weight * perch_gap
    return dual_local, dual_gap


def dual_monotonic_decisions(
    scores,
    bn_prior,
    bn_context,
    perch_prior,
    perch_outside_logit,
    noise,
    noise_threshold,
    policy=DUAL_MONOTONIC_UNKNOWN,
):
    """Sign-guaranteed dual-encoder open-set gate with zero empty-candidate known outputs."""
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
    dual_local, dual_gap = dual_open_set_signals(
        bn_prior, bn_context, perch_prior, perch_outside_logit, policy.perch_weight
    )
    if len(dual_local) != len(scores):
        raise ValueError("Encoder batch length mismatch")
    top = scores.max(axis=1)
    margin = top - np.partition(scores, -2, axis=1)[:, -2]
    result = np.full(len(scores), "known", dtype="U10")
    ambiguous = (
        (dual_local < policy.tau_local + policy.amb_local)
        | (dual_gap >= policy.tau_gap - policy.amb_gap)
        | (top < policy.min_species)
        | (margin < policy.min_margin)
    )
    unknown = dual_gap >= policy.tau_gap
    if policy.low_local_as_unknown:
        unknown = unknown | (dual_local < policy.tau_local)
    result[ambiguous] = "ambiguous"
    result[unknown] = "unknown"
    result[noise >= noise_threshold] = "noise"
    return result.tolist()


def select_dual_policy(
    scores,
    bn_prior,
    bn_context,
    perch_prior,
    perch_outside_logit,
    noise,
    kinds,
    noise_threshold,
    *,
    perch_weight=0.5,
    low_local_as_unknown=True,
    max_false_unknown=0.20,
    amb_local=0.05,
    amb_gap=0.5,
    min_species=0.15,
    min_margin=0.10,
):
    """Select (tau_local, tau_gap) strictly on validation under the 20% false-unknown cap."""
    kinds = np.asarray(kinds)
    bio = kinds != "noise"
    known = kinds == "known"
    unknown_target = kinds[bio] == "unknown"
    best = None
    for tau_local in (0.02, 0.04, 0.06, 0.08, 0.10, 0.15):
        for tau_gap in (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            policy = DualMonotonicPolicy(
                tau_local,
                tau_gap,
                amb_local,
                amb_gap,
                min_species,
                min_margin,
                perch_weight,
                low_local_as_unknown,
            )
            decisions = np.asarray(
                dual_monotonic_decisions(
                    scores,
                    bn_prior,
                    bn_context,
                    perch_prior,
                    perch_outside_logit,
                    noise,
                    noise_threshold,
                    policy,
                )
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
        raise ValueError("No dual monotonic policy met the validation false-unknown cap")
    return best[1]
