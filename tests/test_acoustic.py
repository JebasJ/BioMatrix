import json

import numpy as np
import pytest
import torch

from src.acoustic import legacy_inputs, window_batches
from src.birdnet_features import BIRDNET_ALIASES, outside_score, species_indices
from src.call_detector import CallDetector, call_spectra
from src.config import MODELS, PROCESSED
from src.evaluate_acoustic import call_breakdown, interval
from src.train_calls import detector_inputs, session_splits, target_map


def test_window_batches_decode_once_and_preserve_original_indices(monkeypatch):
    decoded = []

    def decode(path, sample_rate_target):
        decoded.append(path.name)
        assert sample_rate_target == 32000
        return np.ones(64000, dtype=np.float32)

    monkeypatch.setattr("src.acoustic.decode_audio", decode)
    rows = [
        {"path": "a.flac", "offset": 1},
        {"path": "b.flac", "offset": 0},
        {"path": "a.flac", "offset": 0},
    ]
    batches = list(window_batches(rows, batch_size=2))
    assert decoded == ["a.flac", "b.flac"]
    assert [indices for indices, _ in batches] == [[0, 2], [1]]
    assert batches[0][1][0].shape == (128000,)
    assert batches[0][1][0].sum() == 32000
    assert batches[1][1][0].sum() == 64000


def test_scientific_alias_preserves_original_index_order():
    classes = ["Iole indica", "Other bird"]
    labels = ["Other bird_Other", "Acritillas indica_Yellow-browed Bulbul"]
    assert species_indices(classes, labels, {}) == [-1, 0]
    assert species_indices(classes, labels, BIRDNET_ALIASES) == [1, 0]
    assert species_indices(
        classes, [*labels, "Iole indica_Yellow-browed Bulbul"], BIRDNET_ALIASES
    ) == [2, 0]


def test_exclude_train_recordings_in_evaluation_sessions():
    def row(number, day, split):
        return {
            "path": f"WGH_{number}_001_{day}_061000.flac",
            "source": "Western Ghats",
            "split": split,
        }

    rows = [
        row(1, 20200301, "train"),
        row(2, 20200301, "test"),
        row(3, 20200302, "train"),
        row(4, 20200303, "validation"),
    ]
    assert list(session_splits(rows)) == ["excluded", "test", "train", "validation"]
    with pytest.raises(ValueError, match="overlap"):
        session_splits([*rows, row(5, 20200303, "test")])


def test_short_and_overlapping_call_labels():
    row = {"offset": 4, "labels": ["one", "two"]}
    boxes = [
        ("one", 4.01, 4.11, 1500, 1700),
        ("two", 3.8, 4.6, 500, 900),
        ("two", 8.2, 9, 1000, 3000),
    ]
    targets = target_map(row, ["one", "two"], boxes)
    assert targets.shape == (2, 24, 25)
    assert targets[0, 3, 0] and targets[1, 1, 0]
    assert not targets[:, :, 5:].any()


def test_empty_or_out_of_band_annotations_are_not_training_targets():
    row = {"offset": 0, "labels": ["a"]}
    boxes = [
        ("a", 1.1, 1.1, 1500, 1700),
        ("a", 1, 2, 400, 400),
        ("a", 1, 2, 12000, 13000),
    ]
    assert not target_map(row, ["a"], boxes).any()


def test_detector_fingerprint_ignores_test_annotations():
    rows = [
        {"source": "Western Ghats", "kind": "known", "path": name, "id": name, "labels": ["a"]}
        for name in ("train.flac", "test.flac")
    ]
    split = ["train", "test"]
    ann = {"train.flac": [], "test.flac": []}
    original = detector_inputs(rows, split, ann)
    ann["test.flac"].append(("a", 0, 1, 1500, 1700))
    assert detector_inputs(rows, split, ann) == original
    ann["train.flac"].append(("a", 0, 1, 1500, 1700))
    assert detector_inputs(rows, split, ann) != original


def test_call_detector_silence_and_shapes():
    with torch.inference_mode():
        spectra = call_spectra(torch.zeros((1, 128000)))
        scores = CallDetector(3).eval()(spectra)
    assert scores.shape == (1, 3, 24, 25)
    assert torch.isfinite(scores).all()


def test_alias_gating_uses_original_outside_score():
    prior = np.array([[0.2, 0.6], [0.4, 0.1]])
    context = np.array([[0.1, 0.2], [0.9, 0.4]])
    original, outside = legacy_inputs(prior, context, np.array([True, False]))
    assert np.allclose(original, [[0.2, 0], [0.4, 0]])
    assert np.allclose(outside, [[0.6, 0.2], [0.9, 0.4]])
    assert prior[0, 1] == 0.6 and context[0, 0] == 0.1
    a, b = outside_score(prior, context)
    assert a < 0.5 < b


def test_mixed_calls_require_both_flags_and_correct_species():
    labels = np.array([[1, 0], [0, 1], [1, 0], [0, 0], [1, 1], [1, 0]], dtype=bool)
    kinds = np.array(["unknown"] * 4 + ["known"] * 2)
    predictions = np.array([[0.9, 0.1]] * 6)
    outcomes = np.array(["unknown", "unknown", "known", "unknown", "known", "noise"])
    report = call_breakdown(labels, kinds, predictions, outcomes, ["a", "b"])
    assert report["mixed"] == 3
    assert report["mixed_known_correct"] == report["mixed_flagged"] == 2
    assert report["mixed_both_correct"] == 1
    assert report["only_unknown"] == report["only_unknown_flagged"] == 1
    assert report["multiple_known"] == report["multiple_known_correct"] == 1
    assert report["single_species"] == {"a": {"windows": 1, "correct": 1}}


def test_bootstrap_resamples_whole_sessions():
    # Each session has zero net improvement, despite large changes per window.
    assert interval([1, -1, 1, -1], ["a", "a", "b", "b"]) == [0.0, 0.0]


@pytest.mark.skipif(
    not (MODELS / "acoustic_candidate/birdnet_transfer.joblib").exists(),
    reason="Train the candidate first",
)
def test_candidate_holdout_predictions_and_gate():
    from src.evaluate_acoustic import compare, original_inputs

    classes = json.loads((PROCESSED / "audit.json").read_text())["classes"]["audio"]
    report = compare(*original_inputs(), classes)
    for name in ("unknown_recall", "unknown_auroc", "known_false_unknown_rate", "noise_f1"):
        assert report["hybrid"][name] == report["baseline"][name]
    for name in ("top1", "macro_f1"):
        assert report["hybrid"][name] == report["candidate"][name]
