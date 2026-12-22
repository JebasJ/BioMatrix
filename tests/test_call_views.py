"""Crop geometry, training-only annotations, held sites and noise controls."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import call_views
from src.call_views import RATE, centered_index, extract, fingerprint, short_views, training_crops
from src.evaluate_call_views import OUT, REFERENCE, fit_heads, project, rank, select, site_basis
from src.stress_call_views import clips_for, mix, recording_metrics


def row(name="a", start=0):
    return {
        "id": f"{name}:{start}",
        "kind": "known",
        "split": "train",
        "labels": ["one", "two"],
        "path": name,
        "offset": start,
    }


def test_short_views_overlap_without_retiming_the_signal():
    audio = np.repeat([[1.0, 2.0, 3.0, 4.0]], RATE, axis=1)
    crops = short_views(audio)
    assert crops.shape == (1, 3, 3 * RATE)
    for i, clip in enumerate(crops[0]):
        assert not clip[: RATE // 2].any() and not clip[-RATE // 2 :].any()
        np.testing.assert_array_equal(
            clip[RATE // 2 : -RATE // 2], audio[0, i * RATE : (i + 2) * RATE]
        )
    with pytest.raises(ValueError):
        short_views(audio[:, :-1])
    with pytest.raises(ValueError):
        short_views(audio * np.nan)


def test_view_features_preserve_row_and_class_order():
    class Model:
        def __call__(self, x):
            vals = x[:, RATE // 2 : RATE // 2 + 1]
            return torch.cat((vals, vals + 10, vals + 20), dim=1), vals

    encoder = SimpleNamespace(model=Model(), device="cpu", indices=[2, 0])
    inputs = np.repeat(np.arange(8).reshape(2, 4), RATE, axis=1)
    p, x = extract(encoder, inputs)
    np.testing.assert_array_equal(x[:, :, 0], [[0, 1, 2], [4, 5, 6]])
    np.testing.assert_array_equal(p[:, :, 1], x[:, :, 0])
    np.testing.assert_array_equal(p[:, :, 0], x[:, :, 0] + 20)


def test_crop_anchor_only_sees_training_labels_and_clips_intervals():
    annotations = [("other", 10, 14), ("one", 8, 10.2), ("two", 11.7, 12.3)]
    assert centered_index(row(start=10), annotations) == 1
    assert centered_index(row(start=10), [("one", 13.95, 14.05)]) == 2
    with pytest.raises(ValueError, match="Missing"):
        centered_index(row(), annotations)
    for split in ("validation", "test", "holdout"):
        with pytest.raises(ValueError, match="Training"):
            centered_index(dict(row(start=10), split=split), annotations)


def test_shuffled_crop_preserves_within_recording_counts_and_removes_off_crop_targets(monkeypatch):
    ann = {
        "a": [("one", 0, 0.65), ("two", 3.6, 3.95), ("one", 7, 7.3)],
        "b": [("one", 1.8, 2.2), ("one", 5.8, 6.2)],
    }
    monkeypatch.setattr(call_views, "boxes", lambda _: ann)
    rows = [row("a"), row("a", 4), row("b"), row("b", 4)]
    result = training_crops(rows, ["one", "two"])
    positions, labels = result["centered"]
    shuffled, _ = result["shuffled"]
    assert positions.tolist() == [0, 2, 1, 1]
    assert labels[0].tolist() == [True, False]
    assert rows[0]["labels"] == ["one", "two"]
    for start in [0, 2]:
        assert sorted(positions[start : start + 2]) == sorted(shuffled[start : start + 2])
    np.testing.assert_array_equal(shuffled, training_crops(rows, ["one", "two"])["shuffled"][0])


def test_cache_key_tracks_signal_weights_and_offsets_but_ignores_labels(tmp_path):
    path = tmp_path / "sample"
    path.write_bytes(b"audio")
    sample = row(str(path))

    def key(r, weights="a"):
        return fingerprint([r], ["one", "two"], [1, 0], weights)

    first = key(sample)
    assert first == key(dict(sample, labels=["other"], split="test"))
    assert first != key(dict(sample, offset=3))
    assert first != key(sample, "b")
    path.write_bytes(b"other")
    assert first != key(sample)


def test_projection_removes_only_fit_site_directions():
    x = np.array([[1.0, 2.0, 0.0], [1.0, 2.0, 0.0], [-1.0, 2.0, 0.0], [-1.0, 2.0, 0.0]])
    basis = site_basis(x, np.array(["a", "a", "b", "b"]))
    assert basis.shape == (1, 3)
    np.testing.assert_allclose(
        project(np.array([[1.0, 2.0, 3.0]]), basis), [[0.0, 2.0, 3.0]], atol=1e-6
    )
    train = SimpleNamespace(rows=[dict(row(), split="test")])
    with pytest.raises(ValueError, match="Non-training"):
        fit_heads(train, np.array([0]), np.array(["ghats:a"]), {}, [])


def test_rank_uses_only_signal_views_and_keeps_native_control():
    class Head:
        def predict_proba(self, x):
            return x

    x = np.array([[0.7, 0.3]])
    p = np.array([[0.4, 0.8]])
    short = np.array([[[0.4, 0.3], [0.9, 0.2], [0.6, 0.4]]])
    scores = rank({"window": (Head(), None)}, x, p, short, short)
    np.testing.assert_allclose(scores[REFERENCE], 0.65 * p + 0.35 * x)
    np.testing.assert_allclose(scores["window_short"], 0.65 * short.max(1) + 0.35 * short.mean(1))
    np.testing.assert_allclose(
        scores["window_both"], (scores[REFERENCE] + scores["window_short"]) / 2
    )


def test_selection_rejects_shuffled_and_one_fold_gains():
    cv = {
        REFERENCE: {"correct": 10, "session_top1": 0.4},
        "centered_native": {"correct": 11, "session_top1": 0.3},
        "window_short": {"correct": 12, "session_top1": 0.45},
        "shuffled_short": {"correct": 15, "session_top1": 0.7},
    }
    val = {k: {"macro_f1": 0.5} for k in cv}
    val["window_short"]["macro_f1"] = 0.4
    assert select(cv, val) == REFERENCE
    val["window_short"]["macro_f1"] = 0.5
    assert select(cv, val) == "window_short"


@pytest.mark.parametrize("db", [-5, 0, 5])
def test_whole_file_noise_ratio_survives_clipping_protection(db):
    signal = np.array([1.0, 0.0, -1.0, 0.0])
    bg = np.array([0.0, 0.25, 0.0, -0.25])
    out = mix(signal, bg, db)
    assert np.abs(out).max() <= 0.99001
    assert 20 * np.log10(out[0] / out[1]) == pytest.approx(db, abs=1e-5)
    with pytest.raises(ValueError):
        mix(signal, bg * 0, db)


def test_tail_padding_and_file_level_acceptance():
    x = np.ones(4 * RATE + 120, dtype=np.float32) * 0.1
    clips, audible = clips_for(x)
    assert clips.shape == (2, 4 * RATE) and audible[0] and not clips[-1, 120:].any()
    result = recording_metrics(
        np.array([True, False, True]),
        np.array([False, True, True]),
        np.array([False, False, True]),
        np.array([0, 0, 1]),
        np.array(["a", "a", "b"]),
    )
    assert result["correct"] == 2 and result["accepted"] == 2
    assert result["wrong_accepted"] == result["correct_accepted"] == 1
    assert result["equal_species_top1"] == 0.75


def test_cached_experiment_has_disjoint_folds_and_one_held_prediction_per_row():
    path = OUT / "comparison.json"
    if not path.is_file():
        pytest.skip("Local call-view study required")
    report = json.loads(path.read_text())
    cv = report["site_cv"]
    sites = [site for fold in cv["folds"] for site in fold["held_sites"]]
    assert len(cv["folds"]) == 5 and len(sites) == len(set(sites)) == cv["groups"]
    assert sum(fold["count"] for fold in cv["folds"]) == cv["count"]
    assert report["selected"] == select(cv["models"], report["validation"]["models"])
    for name, metrics in cv["models"].items():
        assert sum(f["correct"][name] for f in cv["folds"]) == metrics["correct"]
        assert metrics["strong_hits"] + metrics["other_hits"] == metrics["correct"]


def test_secondary_cutoffs_need_multiple_positive_sites_and_never_drop_first_choice():
    from src.evaluate_call_views import CUTOFF, label_metrics, species_cutoffs

    y = np.array([[1, 1], [1, 1], [1, 1], [1, 0], [1, 0]], dtype=bool)
    p = np.array([[0.7, 0.2], [0.7, 0.25], [0.7, 0.23], [0.7, 0.15], [0.7, 0.05]])
    sites = np.array(["a", "b", "c", "c", "c"])
    cutoffs, support = species_cutoffs(y, p, sites)
    assert support == [3, 3]
    assert cutoffs.tolist() == [CUTOFF, 0.20]
    assert label_metrics(y, p, cutoffs)["macro_f1"] == 1.0
    assert label_metrics(y, p, CUTOFF)["extra_correct_labels"] == 0
    assert label_metrics(y, p, 0.99)["predicted_labels"] == 5
    sites[2] = "a"
    assert species_cutoffs(y, p, sites)[0][1] == CUTOFF
    with pytest.raises(ValueError):
        species_cutoffs(y, p[:-1], sites)


def test_stress_report_counts_one_vote_per_recording():
    path = OUT / "stress.json"
    if not path.exists():
        pytest.skip("Run the optional recording stress evaluation first")
    result = json.loads(path.read_text())
    count = sum(result["scenes"].values())
    assert count == result["recordings"]
    assert set(result["conditions"]) == {"clean", "5", "0", "-5"}
    for scenario in result["conditions"].values():
        assert all(m["accepted"] == scenario["accepted"] for m in scenario["models"].values())
        for m in [*scenario["models"].values(), scenario["screened_full"]]:
            assert m["correct_accepted"] <= m["correct"] <= count
            assert m["correct_accepted"] + m["wrong_accepted"] == m["accepted"] <= count
