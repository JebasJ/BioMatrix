"""Regression tests for the optional wildlife-versus-background review policy."""

import json

import numpy as np
import pytest

from src.audio_review import NOISE_REVIEW, recover_unknowns, wildlife_evidence
from src.batch import offline
from src.birdnet_features import BirdnetEncoder
from src.config import DATA, MODELS
from src.evaluate_noise import Trial, paired_change, report, select_policy, validation_controls
from src.features import decode_audio
from src.inference import WildlifeModels

CAL = {"novelty_threshold": 0.43, "ambiguous_margin": 0.035}


def test_human_separation_preserves_both_legacy_context_columns():
    encoder = BirdnetEncoder.__new__(BirdnetEncoder)
    encoder.human_index = None
    encoder.noise_indices = [1]
    encoder.outside_indices = [2, 3]
    scores = np.array([[0.1, 0.2, 0.9, 0.01], [0.2, 0.3, 0.01, 0.8]])
    old = encoder.context_scores(scores)
    encoder.human_index = 2
    encoder.outside_indices = [3]
    new = encoder.context_scores(scores)
    np.testing.assert_array_equal(new[:, :2], old)
    np.testing.assert_array_equal(new[:, 2:], scores[:, [3, 2]])


def test_local_human_and_machine_competitors_block_an_unknown_override():
    prior = np.array([[0.01], [0.8], [0.01], [0.01]])
    ctx = np.array(
        [
            [0.9, 0.01, 0.9, 0.01],
            [0.9, 0.01, 0.9, 0.01],
            [0.9, 0.8, 0.9, 0.01],
            [0.92, 0.01, 0.9, 0.92],
        ]
    )
    ev = wildlife_evidence(prior, ctx)
    assert recover_unknowns(["noise"] * 4, np.ones(4), CAL, ev) == [
        "unknown",
        "noise",
        "noise",
        "noise",
    ]
    with pytest.raises(ValueError):
        wildlife_evidence(prior, ctx[:, :2])
    ctx[0, 0] = np.nan
    with pytest.raises(ValueError):
        wildlife_evidence(prior, ctx)


def test_only_high_novelty_noise_with_both_scores_can_change():
    original = ["known", "ambiguous", "unknown", "noise", "noise", "noise", "noise"]
    animal = np.array([0.95] * 5 + [0.249, 0.25])
    gap = np.array([5.0] * 4 + [2.49, 8.0, 2.5])
    novelty = np.array([0.8] * 3 + [0.45] + [0.9] * 3)
    assert recover_unknowns(original, novelty, CAL, (animal, gap)) == original[:-1] + ["unknown"]
    assert original[-1] == "noise"
    with pytest.raises(ValueError):
        recover_unknowns(original, novelty[:-1], CAL, (animal, gap))


def example_trial():
    rows = [
        {"split": "validation", "source": "example", "kind": k, "group": str(i)}
        for i, k in enumerate(("known", "noise", "unknown", "unknown"))
    ]
    return Trial(
        rows,
        np.array(["known", "noise", "noise", "noise"]),
        np.ones(4),
        np.array([0.01, 0.96, 0.98, 0.99]),
        (np.array([0.8, 0.02, 0.8, 0.8]), np.array([4.0, 0.5, 4.0, 4.0])),
        np.zeros(4, dtype=bool),
        np.array([False, False, False, True]),
    )


def test_selection_excludes_test_labels_and_rejects_unsafe_fit():
    trial = example_trial()
    policy, _ = select_policy(trial, CAL)
    assert trial.apply(CAL, policy).tolist() == ["known", "noise", "unknown", "noise"]
    assert validation_controls(trial)["threshold_only_recovered"] == 0
    trial.rows[-1]["split"] = "test"
    with pytest.raises(ValueError, match="Validation only"):
        select_policy(trial, CAL)
    trial.rows[-1]["split"] = "validation"
    trial.evidence[0][1] = 0.8
    trial.evidence[1][1] = 4.0
    with pytest.raises(ValueError, match="No safe"):
        select_policy(trial, CAL)


def test_quality_filter_and_true_noise_denominators():
    result = report(example_trial(), CAL)
    assert result["silent"] == 1 and result["added_reviews"] == 1
    assert result["by_kind"]["unknown"]["noise_review"] == {"unknown": 1, "noise": 1}
    assert result["by_kind"]["noise"]["additional_flags"] == 0
    assert result["noise_f1"][1] > result["noise_f1"][0]


def test_repeated_windows_have_one_group_vote():
    groups = np.array(["A", "A", "A", "B"])
    score = paired_change(np.zeros(4), np.array([1, 1, 1, 0]), groups)
    assert score["mean_group_gain"] == 0.5
    assert score["groups"] == 2 and score["improved_groups"] == 1
    assert score["window_gain_95pct"] == [0.0, 1.0]


def test_live_review_rescues_animal_keeps_human_and_silence_offline():
    base = DATA / "ESC-50/ESC-50-master/audio"
    files = [base / "4-161303-B-5.wav", base / "4-132810-A-26.wav"]
    if not all(
        p.exists() for p in [*files, MODELS / "birdnet_transfer.joblib", MODELS / "birdnet"]
    ):
        pytest.skip("Local BirdNET and validation recordings required")
    with offline():
        baseline = WildlifeModels(device="cpu")
        review = WildlifeModels(audio_variant="noise_review", device="cpu")
        assert baseline.audio_variant == "baseline"
        clips = [decode_audio(p, max_seconds=4, sample_rate_target=32000) for p in files]
        for clip, expected in zip(
            [*clips, np.zeros(128000, dtype=np.float32)], ["unknown", "noise", "noise"], strict=True
        ):
            old = baseline.analyze_audio(clip)
            new = review.analyze_audio(clip)
            assert old.classification == "noise"
            assert new.classification == new.segments[0].classification == expected
            assert new.noise_score == old.noise_score
            assert new.novelty_score == old.novelty_score
            assert new.confidence == old.confidence


def test_saved_noise_report_agrees_with_frozen_policy():
    path = MODELS / "audio_review/noise.json"
    if not path.is_file():
        pytest.skip("Run the offline noise audit first")
    data = json.loads(path.read_text())
    assert data["policy"] == NOISE_REVIEW._asdict()
    assert data["selection"] == "validation only"
    assert data["validation"]["by_kind"]["noise"]["additional_flags"] == 0
    for split in ["validation", "test", "verified", "backgrounds"]:
        for row in data[split]["by_kind"].values():
            before, after = row["default"], row["noise_review"]
            assert sum(before.values()) == sum(after.values()) == row["count"]
            assert before.get("known", 0) == after.get("known", 0)
            assert row["additional_flags"] == after.get("unknown", 0) - before.get("unknown", 0)


def test_tracing_outside_labels_preserves_scores_and_never_promotes_a_local_species():
    from src.evaluate_noise import AuditEncoder

    encoder = AuditEncoder.__new__(AuditEncoder)
    encoder.human_index = 2
    encoder.noise_indices = [1]
    encoder.outside_indices = [3, 4]
    scores = np.array(
        [[0.99, 0.02, 0.01, 0.12, 0.97], [0.01, 0.03, 0.88, 0.54, 0.08]], dtype=np.float32
    )
    result = encoder.context_scores(scores)
    np.testing.assert_array_equal(result[:, :4], BirdnetEncoder.context_scores(encoder, scores))
    assert result[:, 4].tolist() == [1, 0]
    assert recover_unknowns(
        ["noise", "noise"], np.ones(2), CAL, wildlife_evidence(scores[:, :1], result[:, :4])
    ) == ["noise", "noise"]


def test_verified_trial_reports_strict_label_matches_and_nonoverlapping_windows():
    rows = [
        {"kind": "unknown", "source": "test", "group": "g", "labels": ["Bird A"], "offset": i}
        for i in (0.0, 2.0, 4.0)
    ]
    trial = Trial(
        rows,
        np.array(["noise", "noise", "unknown"]),
        np.ones(3),
        np.ones(3),
        (np.ones(3), np.full(3, 5.0)),
        np.zeros(3, dtype=bool),
        np.zeros(3, dtype=bool),
        np.array(["Bird A", "Bird B", "Bird A"]),
    )
    result = report(trial, CAL)
    assert result["recovered_species_matches"] == 1
    assert result["added_reviews"] == 2
    assert result["nonoverlap"] == {
        "n": 2,
        "recovered": 1,
        "default_unknown": 1,
        "policy_unknown": 2,
    }


def test_bird_presence_transitions_count_files_and_keep_absences_separate():
    from src.evaluate_warblr import summarize

    rows = [
        ("presence", "noise", "unknown"),
        ("presence", "known", "unknown"),
        ("absence", "noise", "noise"),
        ("absence", "noise", "unknown"),
    ]
    result = summarize(rows)
    assert result["presence"]["newly_detected"] == 1
    assert result["presence"]["noise_review"] == {"unknown": 2}
    assert result["absence"]["newly_detected"] == 1
    with pytest.raises(ValueError, match="Missing"):
        summarize(rows[:2])
