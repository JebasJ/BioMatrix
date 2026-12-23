"""Unit tests for clean alignment disposition, zero-leakage role tagging, and hybrid open-set gating."""

import numpy as np
import pytest
from scipy.special import expit

from scripts.collect_clean_cohort import classify_pair
from src.clean_alignment import disposition
from src.clean_pipeline import (
    CLEAN_HYBRID_BN,
    CLEAN_HYBRID_DUAL,
    augment_overlap_candidates,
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


def test_augment_overlap_candidates_boosts_secondary_without_changing_top1():
    prior_2v = np.array([[0.72, 0.015, 0.005], [0.005, 0.002, 0.001]], dtype=np.float32)
    subviews = np.array([[0.88, 0.85, 0.002], [0.002, 0.20, 0.001]], dtype=np.float32)
    boosted = augment_overlap_candidates(prior_2v, subviews)
    # Top-1 index and confidence remain strictly identical to 2-view prior
    np.testing.assert_array_equal(boosted.argmax(axis=1), prior_2v.argmax(axis=1))
    np.testing.assert_allclose(boosted.max(axis=1), prior_2v.max(axis=1))
    # Secondary overlapping species in row 0 is rescued strictly below top-1, decisive margin, and credible cutoff
    assert 0.025 < boosted[0, 1] < 0.72 - 0.10
    assert boosted[0, 1] < max(0.25, 0.72 * 0.65)
    # Absent/unfamiliar row 1 stays capped below 2-view floor (no false known escalation)
    assert boosted[1, 1] < 0.005
    with pytest.raises(ValueError):
        augment_overlap_candidates(prior_2v, subviews[:, :2])


def test_overlap_boosting_preserves_multimodal_decisive_and_conflict_deferral(
    empty_occurrence_sample,
):
    from src.fusion import GATE, decisive, fuse
    from src.schemas import Candidate, ModalityEvidence

    classes = ["Psilopogon viridis", "Pycnonotus jocosus", "Dicrurus paradiseus"]
    prior_2v = np.array([[0.72, 0.015, 0.005]], dtype=np.float32)
    subviews = np.array([[0.88, 0.85, 0.002]], dtype=np.float32)
    boosted = augment_overlap_candidates(prior_2v, subviews)

    def make_audio(scores, *, margin=None):
        cands = [
            Candidate(species=classes[j], confidence=float(scores[j]), modalities=["audio"])
            for j in np.argsort(-scores)
            if float(scores[j]) >= 0.025
        ]
        return ModalityEvidence(
            modality="audio",
            classification="known",
            candidates=cands,
            confidence=float(scores.max()),
            novelty_score=0.10,
            noise_score=0.05,
            quality=0.50,
            decision_margin=margin,
        )

    a_pre = make_audio(prior_2v[0])
    # Both without explicit decision_margin (via margin-preserving cap) AND with decision_margin
    a_boost_cap = make_audio(boosted[0])
    pre_margin = float(a_pre.candidates[0].confidence) - (
        float(a_pre.candidates[1].confidence) if len(a_pre.candidates) > 1 else 0.0
    )
    a_boost_meta = make_audio(boosted[0], margin=pre_margin)

    assert decisive(a_pre, *GATE[:2]) is True
    assert decisive(a_boost_cap, *GATE[:2]) is True
    assert decisive(a_boost_meta, *GATE[:2]) is True
    # Even under a stricter custom margin (e.g. 0.40), decision_margin preserves exact invariance
    assert decisive(a_pre, 0.35, 0.40) is True
    assert decisive(a_boost_meta, 0.35, 0.40) is True

    # Investigation report distinguishes displayed candidate gap (~0.2521) from pre-boost decision_margin (0.7200)
    from src.investigation import sensor_report

    rep_boost = sensor_report(a_boost_meta, None)
    assert rep_boost["passes_gate"] is True
    assert rep_boost["gap"] == pytest.approx(0.72 - float(boosted[0, 1]), abs=1e-4)
    assert rep_boost["decision_margin"] == pytest.approx(0.72, abs=1e-4)
    assert rep_boost["decision_margin"] > rep_boost["gap"] + 0.40

    # Conflicting decisive image must remain deferred (conflict=True, classification="ambiguous")
    # even when the image matches the boosted overlapping species or a third species!
    for img_species in ("Muntiacus muntjak", "Pycnonotus jocosus"):
        img = ModalityEvidence(
            modality="image",
            classification="known",
            candidates=[Candidate(species=img_species, confidence=0.92, modalities=["image"])],
            confidence=0.92,
            novelty_score=0.10,
            noise_score=0.02,
            quality=0.80,
        )
        p_pre = fuse([a_pre, img])
        p_cap = fuse([a_boost_cap, img])
        p_meta = fuse([a_boost_meta, img])
        assert p_pre.conflict is True and p_pre.classification == "ambiguous"
        assert p_cap.conflict == p_pre.conflict and p_cap.classification == p_pre.classification
        assert p_meta.conflict == p_pre.conflict and p_meta.classification == p_pre.classification


def test_audio_known_basis_removes_known_cocaller_direction_and_excludes_eval_sessions():
    from src.discovery import audio_known_basis, project_out_basis

    classes = ["Sp0", "Sp1", "Sp2", "Sp3"]
    d = 8
    train_emb = np.vstack([np.eye(d, dtype=np.float32)[:4]] * 2)
    train_rows = [
        {
            "kind": "known",
            "labels": [classes[i % 4]],
            "group_id": f"WGH_000{i}_001_2020010{1 + (i // 4)}_070000.flac",
        }
        for i in range(8)
    ]
    basis = audio_known_basis(train_emb, train_rows, classes, rank=4)
    assert basis is not None and basis.shape == (4, d)

    # Mixed unknown call = strong known co-caller (dim 0) + unfamiliar bird (dim 5)
    mixed = np.array([[0.9, 0, 0, 0, 0, 0.4, 0, 0]], dtype=np.float32)
    proj = project_out_basis(mixed, basis)
    assert abs(float(proj[0, 0])) < 1e-5
    assert float(proj[0, 5]) > 0.999

    # Excluding site-day session "ghats:001:20200101" removes row 0;
    # because Sp0 only existed in the excluded session, its vector must NOT enter the basis.
    excl_emb = np.vstack(
        [
            np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32),  # session 20200101 (excluded)
            np.array([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=np.float32),  # session 20200102 (kept)
            np.array([[0, 0, 1, 0, 0, 0, 0, 0]], dtype=np.float32),  # session 20200102 (kept)
            np.array([[0, 0, 0, 1, 0, 0, 0, 0]], dtype=np.float32),  # session 20200102 (kept)
            np.array([[0, 0, 0, 0, 1, 0, 0, 0]], dtype=np.float32),  # session 20200102 (kept)
        ]
    )
    excl_rows = [
        {
            "kind": "known",
            "labels": ["Sp0"],
            "source": "Western Ghats",
            "path": "WGH_0001_001_20200101_070000.flac",
            "group_id": "WGH_0001_001_20200101_070000.flac",
        },
        {
            "kind": "known",
            "labels": ["Sp1"],
            "source": "Western Ghats",
            "path": "WGH_0002_001_20200102_070000.flac",
            "group_id": "WGH_0002_001_20200102_070000.flac",
        },
        {
            "kind": "known",
            "labels": ["Sp2"],
            "source": "Western Ghats",
            "path": "WGH_0003_001_20200102_070000.flac",
            "group_id": "WGH_0003_001_20200102_070000.flac",
        },
        {
            "kind": "known",
            "labels": ["Sp3"],
            "source": "Western Ghats",
            "path": "WGH_0004_001_20200102_070000.flac",
            "group_id": "WGH_0004_001_20200102_070000.flac",
        },
        {
            "kind": "known",
            "labels": ["Sp4"],
            "source": "Western Ghats",
            "path": "WGH_0005_001_20200102_070000.flac",
            "group_id": "WGH_0005_001_20200102_070000.flac",
        },
    ]
    basis_excl = audio_known_basis(
        excl_emb,
        excl_rows,
        ["Sp0", "Sp1", "Sp2", "Sp3", "Sp4"],
        rank=4,
        exclude_sessions={"ghats:001:20200101"},
    )
    assert basis_excl is not None
    # Dimension 0 (from excluded session) must be completely orthogonal to the fitted basis
    assert np.allclose(basis_excl[:, 0], 0.0, atol=1e-6)
