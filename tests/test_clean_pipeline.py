"""Unit tests for clean alignment disposition, zero-leakage role tagging, and hybrid open-set gating."""

import numpy as np
import pytest
from scipy.special import expit

from scripts.collect_clean_cohort import classify_pair
from src.clean_alignment import disposition
from src.clean_pipeline import (
    CLEAN_HYBRID_BN,
    CLEAN_HYBRID_DUAL,
    blend_clean_scores,
    clean_hybrid_decisions,
    fit_clean_ridge,
    predict_clean_ridge,
    select_clean_hybrid_policy,
)


def test_disposition_and_zero_leakage_role_classification():
    assert disposition(0.96, 0.99) == "retain"
    assert disposition(0.40, 0.98) == "replace"
    assert disposition(0.40, 0.80) == "unresolved"
    with pytest.raises(ValueError):
        disposition(1.2, 0.5)

    file_split = {
        "WGH_0001_001_20200310_070000.flac": "train",
        "WGH_0002_002_20200311_070000.flac": "validation",
        "WGH_0003_003_20200312_070000.flac": "test",
        "WGH_0004_004_20200313_070000.flac": "session_check",
    }
    sessions = {
        "train": {("001", "20200310")},
        "targeted": set(),
        "audio": set(),
        "audio_extra": set(),
        "validation": {("002", "20200311")},
        "test": {("003", "20200312")},
        "session_check": {("004", "20200313")},
        "external_test": set(),
    }
    times = {
        "train": {("20200310", "070000.flac")},
        "targeted": set(),
        "audio": set(),
        "audio_extra": set(),
        "validation": {("20200311", "070000.flac")},
        "test": {("20200312", "070000.flac")},
        "session_check": {("20200313", "070000.flac")},
        "external_test": set(),
    }
    assert (
        classify_pair("WGH_0003_003_20200312_070000.flac", file_split, sessions, times)
        == "original_test_pair"
    )
    assert (
        classify_pair("WGH_0099_002_20200311_080000.flac", file_split, sessions, times)
        == "overlap_val_session"
    )
    assert (
        classify_pair("WGH_0098_003_20200312_080000.flac", file_split, sessions, times)
        == "eval_session_pair"
    )
    assert (
        classify_pair("WGH_0097_001_20200310_080000.flac", file_split, sessions, times)
        == "overlap_train_session"
    )
    assert (
        classify_pair("WGH_0096_099_20200501_080000.flac", file_split, sessions, times)
        == "unseen_eval_pair"
    )


def test_clean_hybrid_gate_rescues_clear_calls_and_preserves_open_set_safety():
    # Row 0: clear known bird, even though legacy base wrongly marked unknown -> RESCUED to known
    # Row 1: weak/ambiguous legacy unknown (0.02 <= local < 0.25) -> PRESERVED as unknown
    # Row 2: BirdNET-absent frog (tiny local, legacy wrongly called known) -> FLAGGED unknown
    # Row 3: strong outside animal beating local (legacy called known) -> FLAGGED unknown
    # Row 4: moderate local (0.12) below min_species 0.15, legacy called known -> ambiguous (no empty known)
    # Row 5: noise >= threshold -> noise overrides everything
    scores = np.array(
        [
            [0.72, 0.04],
            [0.18, 0.05],
            [0.10, 0.05],
            [0.30, 0.05],
            [0.12, 0.01],
            [0.85, 0.02],
        ],
        dtype=np.float32,
    )
    bn_prior = np.array(
        [
            [0.72, 0.01],
            [0.14, 0.01],
            [0.005, 0.002],
            [0.20, 0.01],
            [0.12, 0.01],
            [0.85, 0.01],
        ],
        dtype=np.float32,
    )
    bn_ctx = np.array(
        [
            [0.04, 0.01, 0.04, 0.01],
            [0.12, 0.01, 0.12, 0.01],
            [0.01, 0.01, 0.01, 0.01],
            [0.75, 0.01, 0.75, 0.01],
            [0.02, 0.01, 0.02, 0.01],
            [0.05, 0.80, 0.05, 0.01],
        ],
        dtype=np.float32,
    )
    base = ["unknown", "unknown", "known", "known", "known", "known"]
    noise = np.array([0.02, 0.05, 0.04, 0.04, 0.02, 0.97], dtype=np.float32)

    out = clean_hybrid_decisions(scores, bn_prior, bn_ctx, base, noise, 0.95, CLEAN_HYBRID_BN)
    assert out == ["known", "unknown", "unknown", "unknown", "ambiguous", "noise"]

    # Dual mode: Perch strong outside logit catches row 0 if Perch outside >> local
    pe_prior = expit(np.array([[3.0, 0.0]] * 6, dtype=np.float32))
    pe_out = np.array([12.0, 6.0, 2.5, 11.0, 3.0, 6.0], dtype=np.float32)
    out_dual = clean_hybrid_decisions(
        scores,
        bn_prior,
        bn_ctx,
        base,
        noise,
        0.95,
        CLEAN_HYBRID_DUAL,
        perch_prior=pe_prior,
        perch_out=pe_out,
    )
    assert out_dual[0] == "unknown"
    assert out_dual[5] == "noise"

    with pytest.raises(ValueError):
        clean_hybrid_decisions(scores, bn_prior, bn_ctx, base, noise, 0.95, CLEAN_HYBRID_DUAL)
    with pytest.raises(ValueError):
        clean_hybrid_decisions(scores[:2], bn_prior, bn_ctx, base, noise, 0.95, CLEAN_HYBRID_BN)


def test_select_clean_hybrid_policy_and_clean_ridge_blend():
    scores = np.array(
        [[0.75, 0.04]] * 10 + [[0.08, 0.04]] * 10 + [[0.01, 0.01]] * 5,
        dtype=np.float32,
    )
    bn_prior = np.array(
        [[0.75, 0.01]] * 10 + [[0.005, 0.002]] * 10 + [[0.001, 0.001]] * 5,
        dtype=np.float32,
    )
    bn_ctx = np.array(
        [[0.04, 0.0, 0.04, 0.0]] * 10
        + [[0.80, 0.0, 0.80, 0.0]] * 10
        + [[0.05, 0.50, 0.05, 0.0]] * 5,
        dtype=np.float32,
    )
    base = ["unknown"] * 5 + ["known"] * 15 + ["noise"] * 5
    noise = np.array([0.02] * 20 + [0.98] * 5, dtype=np.float32)
    kinds = ["known"] * 10 + ["unknown"] * 10 + ["noise"] * 5

    pol = select_clean_hybrid_policy(scores, bn_prior, bn_ctx, base, noise, kinds, 0.95)
    out = np.array(clean_hybrid_decisions(scores, bn_prior, bn_ctx, base, noise, 0.95, pol))
    assert (out[:10] == "known").mean() == 1.0
    assert (out[10:20] == "unknown").mean() == 1.0
    assert (out[20:] == "noise").mean() == 1.0

    # Clean ridge fits cleanly even with a missing species column (<2 positives)
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(20, 8)).astype(np.float32)
    emb[:10, 0] += 3.0
    emb[10:, 1] += 3.0
    y = np.zeros((20, 3), dtype=bool)
    y[:10, 0] = True
    y[10:, 1] = True
    y[0, 2] = True  # only 1 positive -> None model
    groups = [f"g{i // 2}" for i in range(20)]
    models = fit_clean_ridge(emb, y, groups)
    assert models[2] is None
    probs = predict_clean_ridge(models, emb)
    assert probs.shape == (20, 3)
    assert (probs[:, 2] == 0).all()
    assert probs[:10, 0].mean() > probs[10:, 0].mean() + 0.3
    assert probs[10:, 1].mean() > probs[:10, 1].mean() + 0.3
    blended = blend_clean_scores(np.full((20, 3), 0.5, dtype=np.float32), probs, alpha=0.25)
    assert np.isfinite(blended).all() and (blended >= 0).all() and (blended <= 1).all()
