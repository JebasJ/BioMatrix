"""Clean alignment-verified audio scoring and hybrid monotonic open-set gating."""

from typing import NamedTuple

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score

from .acoustic import legacy_inputs, score_windows
from .clean_audio import dual_open_set_signals
from .monotonic_review import monotonic_scores


class CleanHybridPolicy(NamedTuple):
    """Monotonic open-set gate with bounded rescue of clear local calls.

    - Environmental noise / silence is preserved from the existing noise gate.
    - Negligible local support (local < tau_local) or strong outside-animal margin
      (gap >= tau_gap) is always flagged unknown (monotone open-set safety).
    - Clear, uncontested local calls (local >= tau_rescue and gap <= tau_rescue_gap
      and score >= min_species and margin >= min_margin) are accepted as known,
      rescuing clean field birds even when the legacy WG novelty head mis-flagged them.
    - Existing baseline unknown flags on weak/ambiguous windows (tau_local <= local
      < tau_rescue) are preserved, protecting Western Ghats prototype novelty recall.
    - Zero empty-candidate known outputs: any known decision must clear min_species
      and min_margin.
    """

    tau_local: float
    tau_gap: float
    tau_rescue: float
    tau_rescue_gap: float
    amb_local: float
    amb_gap: float
    min_species: float
    min_margin: float
    use_dual: bool


# Frozen from clean_cal (310 disjoint timing-verified groups) in src.evaluate_clean_pipeline.
CLEAN_HYBRID_BN = CleanHybridPolicy(0.02, 2.0, 0.10, -0.5, 0.05, 0.5, 0.15, 0.10, False)
CLEAN_HYBRID_DUAL = CleanHybridPolicy(0.02, 3.0, 0.10, 0.0, 0.05, 0.5, 0.15, 0.10, True)


def _open_set_signals(bn_prior, bn_context, perch_prior, perch_out, use_dual):
    if use_dual:
        if perch_prior is None or perch_out is None:
            raise ValueError("Dual policy requires Perch prior and outside logits")
        return dual_open_set_signals(bn_prior, bn_context, perch_prior, perch_out, perch_weight=0.5)
    return monotonic_scores(bn_prior, bn_context)


def clean_hybrid_decisions(
    scores,
    bn_prior,
    bn_context,
    base_outcomes,
    noise,
    noise_threshold,
    policy=CLEAN_HYBRID_BN,
    *,
    perch_prior=None,
    perch_out=None,
):
    """Combine monotonic outside-animal gating, prototype unknown preservation, and clear-call rescue."""
    scores = np.asarray(scores, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    base = np.asarray(base_outcomes, dtype="U10")
    if (
        scores.ndim != 2
        or scores.shape[1] < 2
        or noise.shape != (len(scores),)
        or base.shape != (len(scores),)
        or not np.isfinite(scores).all()
        or not np.isfinite(noise).all()
    ):
        raise ValueError("Invalid or unaligned clean hybrid gate inputs")

    local, gap = _open_set_signals(bn_prior, bn_context, perch_prior, perch_out, policy.use_dual)
    if len(local) != len(scores):
        raise ValueError("Encoder batch length mismatch")

    top = scores.max(axis=1)
    margin = top - np.partition(scores, -2, axis=1)[:, -2]

    # Start from a monotonic known/ambiguous/unknown baseline
    result = np.full(len(scores), "known", dtype="U10")
    ambiguous = (
        (local < policy.tau_local + policy.amb_local)
        | (gap >= policy.tau_gap - policy.amb_gap)
        | (top < policy.min_species)
        | (margin < policy.min_margin)
    )
    result[ambiguous] = "ambiguous"

    # Preserve legacy prototype-based unknown flags unless the local call is clearly
    # uncontested (local >= tau_rescue and gap <= tau_rescue_gap and decisive score/margin).
    rescued = (
        (local >= policy.tau_rescue)
        & (gap <= policy.tau_rescue_gap)
        & (top >= policy.min_species)
        & (margin >= policy.min_margin)
    )
    keep_base_unknown = (base == "unknown") & ~rescued
    mono_unknown = (local < policy.tau_local) | (gap >= policy.tau_gap)
    result[keep_base_unknown | mono_unknown] = "unknown"

    # Noise gate always takes precedence (including silence handled by caller).
    result[noise >= noise_threshold] = "noise"
    return result.tolist()


def augment_overlap_candidates(prior_2v, subview_scores, *, preserve_margin=0.10):
    """Boost secondary overlapping species strictly below lead top-1, decisive margin, and credible-set cutoff."""
    base = np.asarray(prior_2v, dtype=np.float32).copy()
    sub = np.asarray(subview_scores, dtype=np.float32)
    if base.shape != sub.shape or base.ndim != 2 or not np.isfinite(sub).all():
        raise ValueError("Invalid overlap sub-view candidate inputs")
    rows = np.arange(len(base))
    lead_idx = base.argmax(axis=1)
    lead_val = base[rows, lead_idx]
    # Preserve top-1 lead/confidence, decisive() margin (0.10), and fusion credible_sets
    # (max(0.25, lead * 0.65)) on known-eligible windows while still clearing the 0.025 review floor.
    known_cap = np.minimum(
        lead_val - preserve_margin - 1e-4,
        np.maximum(0.25, lead_val * 0.65) - 1e-4,
    )
    cap = np.where(lead_val >= 0.15, known_cap, lead_val - 1e-4)
    cap = np.maximum(0.0, cap)[:, None]
    boosted = np.maximum(base, np.minimum(sub, cap))
    boosted[rows, lead_idx] = lead_val
    return boosted.astype(np.float32)


def clean_hybrid_scores(
    bundle,
    prior,
    embeddings,
    context,
    exact_matched,
    policy=CLEAN_HYBRID_BN,
    *,
    subview_scores=None,
):
    """Score windows with mapped BirdNET 3.0 and the clean-calibrated hybrid open-set gate."""
    original, outside = legacy_inputs(prior, context[:, :2], exact_matched)
    _, noise, novelty, base_out = score_windows(
        bundle, original, embeddings, outside, exact_matched
    )
    noise_t = bundle["calibration"]["noise_threshold"]
    decisions = clean_hybrid_decisions(prior, prior, context, base_out, noise, noise_t, policy)
    scores = (
        augment_overlap_candidates(prior, subview_scores)
        if subview_scores is not None
        else np.asarray(prior, dtype=np.float32)
    )
    return scores, noise, novelty, decisions


def select_clean_hybrid_policy(
    scores,
    bn_prior,
    bn_context,
    base_outcomes,
    noise,
    kinds,
    noise_threshold,
    *,
    use_dual=False,
    perch_prior=None,
    perch_out=None,
    max_false_unknown=0.20,
    min_known_accept_rate=0.40,
):
    """Select CleanHybridPolicy strictly on a clean alignment-verified calibration split."""
    kinds = np.asarray(kinds)
    known = kinds == "known"
    unknown = kinds == "unknown"
    bio = kinds != "noise"
    if not known.any() or not unknown.any():
        raise ValueError(
            "Calibration split must contain both known and unknown biological examples"
        )
    scores = np.asarray(scores, dtype=np.float32)

    gap_grid = (
        (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0) if use_dual else (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
    )
    rescue_gap_grid = (1.5, 1.0, 0.5, 0.0) if use_dual else (1.0, 0.5, 0.0, -0.5)
    best = None
    for tau_local in (0.02, 0.04, 0.06, 0.10):
        for tau_gap in gap_grid:
            for tau_rescue in (0.10, 0.15, 0.25, 0.35):
                for tau_rgap in rescue_gap_grid:
                    if tau_rgap >= tau_gap:
                        continue
                    pol = CleanHybridPolicy(
                        tau_local,
                        tau_gap,
                        tau_rescue,
                        tau_rgap,
                        0.05,
                        0.5,
                        0.15,
                        0.10,
                        use_dual,
                    )
                    dec = np.asarray(
                        clean_hybrid_decisions(
                            scores,
                            bn_prior,
                            bn_context,
                            base_outcomes,
                            noise,
                            noise_threshold,
                            pol,
                            perch_prior=perch_prior,
                            perch_out=perch_out,
                        )
                    )
                    k_fu = float((dec[known] == "unknown").mean())
                    k_acc = float((dec[known] == "known").mean())
                    if k_fu > max_false_unknown or k_acc < min_known_accept_rate:
                        continue
                    u_rec = float((dec[unknown] == "unknown").mean())
                    u_fk = float((dec[unknown] == "known").mean())
                    uf1 = float(
                        f1_score(
                            kinds[bio] == "unknown",
                            dec[bio] == "unknown",
                            average="macro",
                            zero_division=0,
                        )
                    )
                    # Objective: balance unknown macro F1, low unfamiliar false-known rate,
                    # and high known acceptance on clean aligned calibration calls.
                    obj = uf1 + 0.5 * k_acc - 1.0 * u_fk
                    rank = (round(obj, 4), round(u_rec, 4), -u_fk, round(k_acc, 4))
                    if best is None or rank > best[0]:
                        best = (rank, pol)
    if best is None:
        raise ValueError("No CleanHybridPolicy satisfied clean calibration constraints")
    return best[1]


def fit_clean_ridge(embeddings, targets, groups):
    """Fit a balanced per-species ridge classifier strictly on clean timing-verified windows."""
    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(targets, dtype=bool)
    g = np.asarray(groups)
    # Group-balanced sample weights so one dense recording cannot dominate the linear head
    counts = {}
    for grp in g:
        counts[grp] = counts.get(grp, 0) + 1
    weights = np.array([1.0 / np.sqrt(counts[grp]) for grp in g], dtype=np.float64)
    weights /= weights.mean()

    models = []
    for c in range(y.shape[1]):
        yc = y[:, c].astype(int)
        if yc.sum() < 2 or yc.sum() == len(yc):
            models.append(None)
            continue
        clf = RidgeClassifier(alpha=10.0, class_weight="balanced")
        clf.fit(x, yc, sample_weight=weights)
        models.append(clf)
    return models


def predict_clean_ridge(models, embeddings):
    """Convert ridge decision margins via sigmoid into independent multilabel probabilities."""
    x = np.asarray(embeddings, dtype=np.float32)
    out = np.zeros((len(x), len(models)), dtype=np.float32)
    for c, clf in enumerate(models):
        if clf is None:
            continue
        raw = np.clip(clf.decision_function(x), -20.0, 20.0)
        out[:, c] = 1.0 / (1.0 + np.exp(-raw))
    return out


def blend_clean_scores(prior, ridge_scores, alpha=0.20):
    """Preserve BirdNET multilabel sigmoids while lightly incorporating clean-aligned ridge."""
    prior = np.asarray(prior, dtype=np.float32)
    ridge_scores = np.asarray(ridge_scores, dtype=np.float32)
    if prior.shape != ridge_scores.shape or not 0.0 <= alpha <= 1.0:
        raise ValueError("Invalid clean score blend inputs")
    # Multiply/blend gently in probability space so absent species stay near 0 and co-calls survive
    return ((1.0 - alpha) * prior + alpha * np.sqrt(np.maximum(prior * ridge_scores, 0.0))).astype(
        np.float32
    )
