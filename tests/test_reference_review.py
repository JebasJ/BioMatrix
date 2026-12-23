"""Offline regression tests for the optional audio reference review."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import audio_rank, inference
from src.audio_review import REFERENCE_REVIEW, reference_decisions
from src.audio_transfer import Samples
from src.batch import BATCH_AUDIO_VARIANTS
from src.check_audio_rank import check_review
from src.evaluate_monotonic import grouped_novelty
from src.evaluate_reference_review import OUT, select_policy


def test_joint_support_and_direct_rescue_do_not_relabel_unknowns():
    decisions = ["known"] * 5 + ["ambiguous"] * 4 + ["unknown", "noise"]
    scores = np.tile([0.7, 0.1], (len(decisions), 1))
    scores[1] = [0.7, 0.68]
    scores[2] = [0.13, 0.01]
    scores[8] = [0.7, 0.62]
    prior = np.tile([0.8, 0.2], (len(decisions), 1))
    prior[3] = [0.04, 0.01]
    prior[6] = [0.4, 0.6]
    votes = prior.copy()
    votes[4:6] = [0.004, 0.996]
    context = np.tile([0.5, 0.05], (len(decisions), 1))
    context[7, 0] = 0.8
    before = scores.copy()
    out = reference_decisions(scores, prior, context, votes, decisions)
    assert out == ["known"] + ["ambiguous"] * 4 + ["known"] + ["ambiguous"] * 3 + [
        "unknown",
        "noise",
    ]
    assert decisions[1] == "known" and decisions[5] == "ambiguous"
    np.testing.assert_array_equal(before, scores)
    # Converting a short numpy string dtype must not truncate "ambiguous".
    assert reference_decisions(scores[1:2], prior[:1], context[:1], votes[:1], ["known"]) == [
        "ambiguous"
    ]


def test_reference_review_rejects_missing_misaligned_or_invalid_evidence():
    p = np.eye(2)
    for votes in (p[:1], p * np.nan, p * 1.1, -p):
        with pytest.raises(ValueError, match="reference evidence"):
            reference_decisions(p, p, p, votes, ["known", "unknown"])
    with pytest.raises(ValueError, match="reference evidence"):
        reference_decisions(p, p, p, p, ["known", "missing"])


def test_reference_bank_checks_encoder_and_species_without_screened_classifier(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(audio_rank, "OUT", tmp_path)
    encoder = tmp_path / "model"
    encoder.write_bytes(b"version one")
    np.savez(
        tmp_path / "references.npz",
        encoder_sha256=audio_rank.digest(encoder),
        classes=["A", "B"],
        embeddings=np.eye(2),
        targets=np.eye(2),
    )
    x, y = audio_rank.load_references(["A", "B"], encoder)
    np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="Incompatible"):
        audio_rank.load_references(["B", "A"], encoder)
    encoder.write_bytes(b"version two")
    with pytest.raises(ValueError, match="Incompatible"):
        audio_rank.load_references(["A", "B"], encoder)


def test_both_validation_scenarios_must_improve_without_more_false_accepts():
    rows = [{"split": "validation", "kind": k} for k in ("known", "unknown", "noise")]
    scores = np.tile([0.8, 0.05], (3, 1))
    sample = Samples(
        rows,
        None,
        scores.copy(),
        np.full((3, 2), 0.2),
        np.array([[True, False], [False, True], [False, False]]),
    )
    votes = np.array([[0.9, 0.1], [0.0, 1.0], [0.5, 0.5]])
    original = ["known", "known", "noise"]
    grouped = ["ambiguous", "unknown", "noise"]
    _, n = select_policy(sample, scores, votes, original, grouped)
    assert n > 0
    # Strong prior agreement would promote a mixed unfamiliar call under every policy.
    grouped[1] = "ambiguous"
    with pytest.raises(ValueError, match="No validation improvement"):
        select_policy(sample, scores, votes, original, grouped)
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="exclusively"):
        select_policy(sample, scores, votes, original, grouped)
    with pytest.raises(ValueError, match="exclusively"):
        grouped_novelty({}, rows, None, {})


def test_recording_name_comes_from_accepted_windows_and_silence_still_wins(monkeypatch):
    assert "reference_review" in BATCH_AUDIO_VARIANTS
    assert inference.WildlifeModels(device="cpu").audio_variant == "baseline"
    model = inference.WildlifeModels("reference_review", device="cpu")
    model._audio_loaded = model._audio_meta_loaded = True
    model._audio_classes = ["A", "B"]
    model._birdnet = SimpleNamespace(exact_matched=np.ones(2, bool))
    model._transfer = {"use_global_context": True}
    model._review_bank = (np.eye(2), np.eye(2))
    scores = np.array([[0.70, 0.10], [0.04, 0.93]])
    monkeypatch.setattr(
        inference,
        "encode_windows",
        lambda *args: (scores, np.array([[1, 0], [1, 0]]), np.zeros((2, 2)), None),
    )
    monkeypatch.setattr(
        inference,
        "score_windows",
        lambda *args: (scores, np.zeros(2), np.ones(2) * 0.3, ["known", "known"]),
    )
    signal = np.random.default_rng(123).normal(0, 0.1, 8 * 32000).astype(np.float32)
    result = model.analyze_audio(signal)
    assert [s.classification for s in result.segments] == ["known", "ambiguous"]
    assert result.segments[1].candidates[0].species == "B"
    assert result.classification == "known" and result.candidates[0].species == "A"
    assert result.confidence == 0.7
    assert model.analyze_audio(np.zeros_like(signal)).classification == "noise"


def test_cli_checker_rejects_promoted_unknown_and_empty_accept():
    def item(kind, candidates):
        seg = {"classification": kind, "candidates": candidates}
        return {**seg, "modalities": [{"segments": [seg]}]}

    names = [{"species": "A"}]
    check_review(item("known", names), item("ambiguous", names))
    with pytest.raises(ValueError, match="unknown"):
        check_review(item("unknown", names), item("known", names))
    with pytest.raises(ValueError, match="empty"):
        check_review(item("ambiguous", []), item("known", []))


def test_frozen_reference_review_report_preserves_all_unknown_and_noise_decisions():
    if not OUT.exists():
        pytest.skip("Requires the local reference review results")
    report = json.loads(OUT.read_text())
    assert report["policy"] == REFERENCE_REVIEW._asdict()
    for cohort in (
        "validation",
        "validation_grouped",
        "original",
        "additional",
        "timed",
        "reserved",
    ):
        row = report[cohort]
        base = row["default"]
        new = row["reference_review"]
        assert not row["unknown_or_noise_changed"]
        assert new["accepted"] == base["accepted"] + row["promoted"] - row["demoted"]
        assert new["correct_accepted"] == (
            base["correct_accepted"] - row["correct_lost"] + row["correct_recovered"]
        )
        assert new["wrong_accepted"] == new["accepted"] - new["correct_accepted"]


def test_single_clip_explains_the_cutoff_and_keeps_confidence_uncalibrated():
    from src.investigation import sensor_report
    from src.schemas import ModalityEvidence

    votes = np.array([[0.00857, 0.99143]])
    prior = np.array([[0.202, 0.1]])
    notes = []
    for gap, expected in ((0.04977, "ambiguous"), (0.05025, "known")):
        scores = np.array([[0.155, 0.155 - gap]])
        result = reference_decisions(scores, prior, np.zeros((1, 2)), votes, ["known"], notes=notes)
        assert result == [expected] and f"gap {gap:.5f}" in notes[-1]
    item = ModalityEvidence(
        modality="audio",
        classification="ambiguous",
        confidence=0.155,
        quality=0.7,
        noise_score=0.0,
        novelty_score=0.09,
        notes=[notes[0]],
    )
    report = sensor_report(item, SimpleNamespace(audio_variant="reference_review"))
    assert report["calibration"] is None
    assert "changed known to ambiguous" in report["decision_evidence"]
    assert "reference vote 0.00857" in report["decision_evidence"]
    notes.clear()
    result = reference_decisions(
        np.array([[0.8, 0.2]]), prior, np.zeros((1, 2)), votes, ["unknown"], notes=notes
    )
    assert result == ["unknown"] and not notes


def test_reference_review_prediction_is_independent_of_first_clip():
    from src.batch import offline, predict
    from src.config import PROCESSED

    if not (
        (audio_rank.OUT / "references.npz").exists() and (PROCESSED / "manifest.jsonl").exists()
    ):
        pytest.skip("Requires local test clips, reference bank and BirdNET")
    borderline = {"id": "gap", "sample_id": "ghats:WGH_0464_012_20201213_173500.flac:94.0"}
    other = {"id": "unrelated", "sample_id": "ghats:WGH_0003_001_20181128_071000.flac:0.0"}
    with offline():
        model = inference.WildlifeModels("reference_review")
        first = predict(borderline, models=model, investigate=True)
        predict(other, models=model)
        last = predict(borderline, models=model, investigate=True)
        assert first == last
        assert "gap " in first[1]["sensors"][0]["decision_evidence"]


def test_combined_ranking_is_validation_only_and_preserves_abstentions():
    from src.evaluate_reference_review import compare_ranking

    rows = [{"split": "validation", "kind": kind} for kind in ("known", "unknown", "noise")]
    values = np.tile([0.9, 0.1], (3, 1))
    sample = Samples(rows, None, values, np.zeros((3, 2)), np.array([[True, False]] * 3))
    decisions = ["known", "unknown", "noise"]
    report = compare_ranking(sample, values, values, values, decisions)
    for arm in report.values():
        assert arm["correct_accepted"] == arm["accepted"] == arm["top1"] == 1
        assert arm["unknown_by_decision"] == {"unknown": 1}
    rows[-1]["split"] = "test"
    with pytest.raises(ValueError, match="exclusively"):
        compare_ranking(sample, values, values, values, decisions)
