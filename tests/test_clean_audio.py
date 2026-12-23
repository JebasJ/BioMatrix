"""Unit tests for clean pretrained audio open-set signals and dual monotonic gating."""

import numpy as np
import pytest
from scipy.special import expit

from src.clean_audio import (
    DUAL_MONOTONIC_CAUTIOUS,
    DUAL_MONOTONIC_UNKNOWN,
    PERCH_LOGIT_SHIFT,
    dual_monotonic_decisions,
    dual_open_set_signals,
    select_dual_policy,
)
from src.evaluate_clean_audio import window_summary
from src.monotonic_review import monotonic_scores


def test_dual_monotonic_gate_handles_known_unknown_human_noise_and_empty_known():
    # Row 0: strong local species in both BirdNET and Perch -> known
    # Row 1: BirdNET- and Perch-absent unfamiliar call (tiny local, low outside, low noise)
    #        -> unknown under DUAL_MONOTONIC_UNKNOWN, ambiguous under DUAL_MONOTONIC_CAUTIOUS
    # Row 2: moderate BirdNET local but strong Perch outside animal -> unknown
    # Row 3: human speech only (bn_context[:, 3] high, animal channel low, Perch local high) -> known
    # Row 4: environmental noise >= threshold -> noise overrides everything
    # Row 5: strong encoder local scores, but displayed top score < 0.15 -> ambiguous (never empty known)
    scores = np.array(
        [
            [0.72, 0.05],
            [0.08, 0.06],
            [0.35, 0.05],
            [0.60, 0.05],
            [0.80, 0.05],
            [0.12, 0.01],
        ],
        dtype=np.float32,
    )
    bn_prior = np.array(
        [
            [0.70, 0.01],
            [0.003, 0.002],
            [0.25, 0.01],
            [0.55, 0.01],
            [0.70, 0.01],
            [0.40, 0.01],
        ],
        dtype=np.float32,
    )
    bn_context = np.array(
        [
            [0.05, 0.01, 0.05, 0.01],
            [0.01, 0.01, 0.01, 0.01],
            [0.30, 0.01, 0.30, 0.01],
            [0.92, 0.01, 0.03, 0.92],
            [0.05, 0.85, 0.05, 0.01],
            [0.02, 0.01, 0.02, 0.01],
        ],
        dtype=np.float32,
    )
    # Perch raw logits aligned via PERCH_LOGIT_SHIFT (+7.7)
    perch_local_logits = np.array(
        [
            [8.5, 0.0],
            [2.0, 0.0],
            [4.0, 0.0],
            [8.0, 0.0],
            [8.5, 0.0],
            [8.0, 0.0],
        ],
        dtype=np.float32,
    )
    perch_prior = expit(perch_local_logits).astype(np.float32)
    perch_out = np.array([6.0, 2.5, 11.5, 6.0, 6.0, 6.0], dtype=np.float32)
    noise = np.array([0.02, 0.05, 0.05, 0.02, 0.97, 0.02], dtype=np.float32)

    out_u = dual_monotonic_decisions(
        scores, bn_prior, bn_context, perch_prior, perch_out, noise, 0.95, DUAL_MONOTONIC_UNKNOWN
    )
    out_c = dual_monotonic_decisions(
        scores, bn_prior, bn_context, perch_prior, perch_out, noise, 0.95, DUAL_MONOTONIC_CAUTIOUS
    )
    assert out_u == ["known", "unknown", "unknown", "known", "noise", "ambiguous"]
    assert out_c == ["known", "ambiguous", "unknown", "known", "noise", "ambiguous"]


def test_dual_open_set_signals_are_monotonic_and_reject_bad_inputs():
    bn_prior = np.array([[0.10, 0.01], [0.60, 0.01], [0.10, 0.01]], dtype=np.float32)
    bn_ctx = np.array(
        [[0.20, 0.0, 0.20, 0.0], [0.20, 0.0, 0.20, 0.0], [0.20, 0.0, 0.20, 0.0]],
        dtype=np.float32,
    )
    pe_prior = expit(np.array([[4.0, 0.0], [4.0, 0.0], [9.0, 0.0]], dtype=np.float32))
    pe_out_low = np.array([6.0, 6.0, 6.0], dtype=np.float32)
    pe_out_high = np.array([10.0, 10.0, 10.0], dtype=np.float32)

    local_low, gap_low = dual_open_set_signals(bn_prior, bn_ctx, pe_prior, pe_out_low)
    _, gap_high = dual_open_set_signals(bn_prior, bn_ctx, pe_prior, pe_out_high)

    # Higher BirdNET local (row 1 vs 0) or Perch local (row 2 vs 0) increases dual_local and lowers gap
    assert local_low[1] > local_low[0]
    assert local_low[2] > local_low[0]
    assert gap_low[1] < gap_low[0]
    assert gap_low[2] < gap_low[0]
    # Higher Perch outside logit strictly increases dual_gap
    assert np.all(gap_high > gap_low)
    # perch_weight = 0.0 recovers exact BirdNET monotonic logit gap
    _, bn_gap = monotonic_scores(bn_prior, bn_ctx)
    _, zero_w_gap = dual_open_set_signals(bn_prior, bn_ctx, pe_prior, pe_out_low, perch_weight=0.0)
    assert np.allclose(zero_w_gap, bn_gap)
    assert np.isclose(local_low[2], expit(9.0 - PERCH_LOGIT_SHIFT), atol=1e-4)

    with pytest.raises(ValueError):
        dual_open_set_signals(bn_prior, bn_ctx, pe_prior[:2], pe_out_low)
    with pytest.raises(ValueError):
        dual_open_set_signals(bn_prior, bn_ctx, pe_prior, pe_out_low, perch_weight=1.5)
    with pytest.raises(ValueError):
        dual_open_set_signals(bn_prior, bn_ctx, pe_prior, np.array([6.0, np.nan, 6.0]))
    with pytest.raises(ValueError):
        dual_monotonic_decisions(
            np.array([[0.5], [0.5], [0.5]], dtype=np.float32),
            bn_prior,
            bn_ctx,
            pe_prior,
            pe_out_low,
            np.zeros(3, dtype=np.float32),
            0.95,
        )


def test_select_dual_policy_respects_false_unknown_cap():
    scores = np.array(
        [[0.8, 0.05]] * 9 + [[0.1, 0.05]] * 1 + [[0.1, 0.05]] * 10 + [[0.01, 0.01]] * 5,
        dtype=np.float32,
    )
    bn_prior = np.array(
        [[0.7, 0.01]] * 9 + [[0.005, 0.001]] * 11 + [[0.001, 0.001]] * 5,
        dtype=np.float32,
    )
    bn_ctx = np.array(
        [[0.05, 0.0, 0.05, 0.0]] * 10 + [[0.8, 0.0, 0.8, 0.0]] * 10 + [[0.05, 0.5, 0.05, 0.0]] * 5,
        dtype=np.float32,
    )
    pe_prior = expit(
        np.array([[8.5, 0.0]] * 9 + [[2.0, 0.0]] * 11 + [[1.0, 0.0]] * 5, dtype=np.float32)
    )
    pe_out = np.array([5.5] * 10 + [10.5] * 10 + [4.0] * 5, dtype=np.float32)
    noise = np.array([0.02] * 20 + [0.98] * 5, dtype=np.float32)
    kinds = ["known"] * 10 + ["unknown"] * 10 + ["noise"] * 5

    pol = select_dual_policy(scores, bn_prior, bn_ctx, pe_prior, pe_out, noise, kinds, 0.95)
    out = np.array(
        dual_monotonic_decisions(scores, bn_prior, bn_ctx, pe_prior, pe_out, noise, 0.95, pol)
    )
    assert (out[:10] == "unknown").mean() <= 0.20
    assert (out[10:20] == "unknown").mean() == 1.0
    assert (out[20:] == "noise").mean() == 1.0

    # Impossible cap (0% false unknown when all known examples have strong outside logit) raises
    with pytest.raises(ValueError):
        select_dual_policy(
            scores,
            bn_prior,
            bn_ctx,
            pe_prior,
            np.full(25, 25.0, dtype=np.float32),
            noise,
            kinds,
            0.95,
            max_false_unknown=0.0,
        )


def test_window_summary_separates_named_wrong_and_empty_known():
    scores = np.array(
        [
            [0.80, 0.05],  # known hit, named
            [0.05, 0.60],  # known miss, named
            [0.10, 0.02],  # known hit by argmax, but below 0.15 floor -> empty_known
            [0.10, 0.02],  # unfamiliar accepted below 0.15 floor -> empty_known
            [0.50, 0.02],  # unfamiliar flagged unknown
        ],
        dtype=np.float32,
    )
    outcomes = np.array(["known", "known", "known", "known", "unknown"])
    y = np.array(
        [
            [True, False],
            [True, False],
            [True, False],
            [False, False],
            [False, False],
        ],
        dtype=bool,
    )
    kinds = ["known", "known", "known", "unknown", "unknown"]
    summary = window_summary(scores, outcomes, 0.15, y, kinds)
    assert summary["accepted_known"] == 4
    assert summary["correct_named_known"] == 1
    assert summary["wrong_named_known"] == 1
    assert summary["empty_known"] == 2
    assert summary["unknown_accepted"] == 1
    assert summary["unknown_named_accepted"] == 0
    assert summary["unknown_recall"] == pytest.approx(0.5)
