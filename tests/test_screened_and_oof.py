"""Tests for the screened full BirdNET baseline, rejection policy, and OOF decision inputs."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.batch import offline
from src.birdnet_features import RidgeProbabilityClassifier
from src.config import MODELS, PROCESSED, ROOT
from src.features import decode_audio
from src.inference import WildlifeModels
from src.train_calls import session


def test_ridge_probability_classifier_normalizes_and_bounds():
    clf = RidgeProbabilityClassifier(
        weight=[[2.0, 0.0], [0.0, 2.0]],
        bias=[0.0, 0.0],
        mean=[0.0, 0.0],
        std=[1.0, 1.0],
    )
    a = clf.predict_proba([[3.0, 4.0]])
    b = clf.predict_proba([[30.0, 40.0]])
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert np.all((a > 0) & (a < 1))


def test_screened_full_artifacts_and_oof_integrity():
    screened = MODELS / "birdnet_screened"
    if not (screened / "birdnet_train_oof.npz").exists():
        pytest.skip("Requires local screened baseline artifacts")
    metrics = json.loads((screened / "birdnet_metrics.json").read_text())
    assert metrics["matched_pretrained_classes"] == len(metrics["classes"]) == 23
    blocked = set(metrics["quarantined_files"])
    assert len(blocked) == 12
    raw_rows = [json.loads(l) for l in (PROCESSED / "audio_index.jsonl").read_text().splitlines()]
    val_test_sessions = {
        session(r)
        for r in raw_rows
        if r["split"] in ("validation", "test") and "augmentation" not in r
    }
    with np.load(screened / "birdnet_train_oof.npz") as oof:
        indices = oof["indices"]
        folds = oof["folds"]
        groups = oof["groups"]
        assert len(indices) == len(set(indices.tolist()))
        assert set(folds.tolist()) == {0, 1, 2, 3, 4}
        for f in range(5):
            assert not set(groups[folds == f]) & set(groups[folds != f])
        kinds = {raw_rows[int(i)]["kind"] for i in indices}
        assert kinds == {"known", "noise"}
        for i in indices:
            row = raw_rows[int(i)]
            assert row["split"] == "train"
            assert Path(row["path"]).name not in blocked
            assert session(row) not in val_test_sessions


def test_screened_full_live_inference_parity():
    screened = MODELS / "birdnet_screened"
    if not (screened / "birdnet_transfer.joblib").exists():
        pytest.skip("Requires local screened baseline artifacts")
    raw_rows = [json.loads(l) for l in (PROCESSED / "audio_index.jsonl").read_text().splitlines()]
    with np.load(screened / "birdnet_test.npz") as saved:
        idx = int(saved["indices"][0])
        expected_probs = saved["probabilities"][0]
        expected_outcome = str(saved["outcomes"][0])
        expected_nov = float(saved["novelty"][0])
        expected_noise = float(saved["noise"][0])
    row = raw_rows[idx]
    with offline():
        wave = decode_audio(ROOT / row["path"], sample_rate_target=32000, local_only=True)
        start = round(row["offset"] * 32000)
        clip = wave[start : start + 128000]
        model = WildlifeModels(audio_variant="screened_full", device="cpu")
        model.birdnet.encode([clip], 32000, return_context=True)
        ev = model.analyze_audio(clip)
    assert not model._vision_loaded
    assert ev.classification == expected_outcome
    assert ev.novelty_score == pytest.approx(expected_nov, abs=1e-3)
    assert ev.noise_score == pytest.approx(expected_noise, abs=1e-3)
    assert ev.confidence == pytest.approx(float(expected_probs.max()), abs=1e-3)
    if ev.classification != "noise":
        assert ev.candidates[0].species == model.audio_classes[int(expected_probs.argmax())]


def test_oof_decision_inputs_and_report():
    exp_dir = MODELS / "decision_experiment"
    if not (exp_dir / "oof_report.json").exists():
        pytest.skip("Requires local OOF decision experiment outputs")
    dino_rows = [json.loads(l) for l in (PROCESSED / "dino_index.jsonl").read_text().splitlines()]
    with np.load(exp_dir / "dino_train_oof.npz") as dino_oof:
        folds, groups, indices = dino_oof["folds"], dino_oof["groups"], dino_oof["indices"]
        assert len(indices) == 1126
        assert set(folds.tolist()) == {0, 1, 2, 3}
        for f in range(4):
            assert not set(groups[folds == f]) & set(groups[folds != f])
        assert {dino_rows[int(i)]["kind"] for i in indices} == {"known", "noise"}

    raw_audio = [json.loads(l) for l in (PROCESSED / "audio_index.jsonl").read_text().splitlines()]
    with np.load(exp_dir / "birdnet_default_train_oof.npz") as aud_oof:
        folds, groups, indices = aud_oof["folds"], aud_oof["groups"], aud_oof["indices"]
        assert len(indices) == 6343
        assert set(folds.tolist()) == {0, 1, 2, 3, 4}
        for f in range(5):
            assert not set(groups[folds == f]) & set(groups[folds != f])
        assert {raw_audio[int(i)]["kind"] for i in indices} == {"known", "noise"}

    report = json.loads((exp_dir / "oof_report.json").read_text())
    assert set(report["regimes"]) == {"insample_baseline", "default_oof", "screened_oof"}
    for regime in report["regimes"].values():
        assert set(regime["arms"]) == {
            "gated",
            "confidence",
            "learned",
            "source_priority",
            "adaption_priority",
        }


def test_detector_ablation_report_integrity():
    report_path = MODELS / "detector_ablation" / "report.json"
    if not report_path.exists():
        pytest.skip("Requires local detector ablation report")
    report = json.loads(report_path.read_text())
    assert report["excluded_species"] == "Psilopogon viridis"
    assert report["no_pv_detector_train_windows"] < report["full_detector_train_windows"]
    assert set(report["splits"]) == {"original_validation", "original_test", "additional_external"}
    for split_data in report["splits"].values():
        assert "candidate_full_w0.2" in split_data
        assert "candidate_no_pv_keep_pv_prior_w0.2" in split_data
        assert split_data["detector_only_no_pv_non_pv_classes"]["pv_top1_correct"] == 0


def test_frozen_pair_ids_ignore_candidate_acceptance(monkeypatch):
    from src import evaluate

    default = ({"id": "a"}, "known")
    image = ({"id": "i"}, "known")
    screened = ({"id": "a"}, "unknown")
    monkeypatch.setattr(evaluate, "pairs", lambda split: ([], [(None, default, image)]))
    same, other = evaluate.matched_pairs([screened], [image], "test")
    assert not same and other == [(None, screened, image)]
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate.matched_pairs([screened, screened], [image], "test")


def test_duplicate_links_are_transitive_across_sites():
    from src.fold_evidence import linked_sites

    rows = [
        {"path": f"WGH_0001_00{i}_20200101_000000.flac", "source": "Western Ghats"}
        for i in range(1, 5)
    ]
    pairs = [{"files": [rows[i]["path"], rows[j]["path"]]} for i, j in ((1, 2), (0, 1))]
    groups = linked_sites(rows, pairs)
    assert groups[0] == groups[1] == groups[2] != groups[3]
    np.testing.assert_array_equal(groups, linked_sites(rows, pairs[::-1]))


def test_fold_specific_rejection_does_not_use_held_labels():
    from src.audio_transfer import Samples
    from src.fold_evidence import audio_oof, fold_prototypes
    from src.train_screened import fit_ridge_classifier

    rng = np.random.default_rng(23)
    train = np.arange(40)
    val = np.arange(40, 58)
    groups = np.arange(58) // 4
    kinds = ["known", "known", "known", "noise"] * 10 + ["known", "unknown", "noise"] * 6
    rows = [{"split": "train" if i < 40 else "validation", "kind": k} for i, k in enumerate(kinds)]
    y = np.eye(2, dtype=bool)[np.arange(58) % 2]
    data = Samples(rows, rng.normal(size=(58, 5)), rng.random((58, 2)), rng.random((58, 2)), y)

    def refit():
        return audio_oof(
            data,
            train,
            val,
            groups,
            lambda _, known: fit_ridge_classifier(data.x[known], data.y[known]),
            np.ones(2, dtype=bool),
            0.65,
        )

    first = refit()
    held = train[first["folds"] == 0]
    data.y[held] = ~data.y[held]
    second = refit()
    for key in ("probabilities", "novelty", "noise", "outcomes"):
        np.testing.assert_array_equal(first[key][held], second[key][held])
    one_class = fold_prototypes(data.x[:2], np.array([[1, 0], [1, 0]]))
    assert one_class.shape == (1, 5) and np.isfinite(one_class).all()


def test_barbet_hit_requires_barbet_in_first_place():
    from src.ablate_detector import summarize_scores

    scores = np.array([[0.2, 0.7], [0.8, 0.1], [0.1, 0.8]])
    labels = np.array([[True, True], [True, False], [False, True]])
    result, _ = summarize_scores(scores, labels, np.array(["a", "a", "b"]), 0)
    assert result["pv_top1_correct"] == 1
    assert result["any_label_hit_on_pv"] == 2
    assert result["non_pv_windows"] == 1


def test_session_holdout_ignores_labels_and_rejects_shared_times():
    from scripts.collect_audio_check import choose

    old = ["WGH_0010_001_20200101_073000.flac"]
    candidates = [
        "WGH_0011_001_20200101_080000.flac",
        "WGH_0012_002_20200101_073000.flac",
        "WGH_0013_002_20200102_073000.flac",
        "WGH_0014_003_20200102_073000.flac",
        "WGH_0015_001_20200103_080000.flac",
        "WGH_0016_001_20200103_090000.flac",
    ]
    chosen = choose(candidates, old)
    assert len(chosen) == 1 and chosen[0] in candidates[-2:]
    assert choose(candidates[::-1], old) == chosen
    assert choose(iter(candidates), iter(old)) == chosen


def test_held_recording_report_and_matched_fusion():
    folder = MODELS / "birdnet_screened"
    if not (folder / "session_check.json").exists():
        pytest.skip("Requires local reserved sessions")
    report = json.loads((folder / "session_check.json").read_text())
    assert (
        report["known"] + report["unknown"]
        == report["windows"]
        == sum(report["rows_by_file"].values())
    )
    for arm in ("baseline", "screened_full"):
        stats = report[arm]
        assert sum(stats["correct_by_decision"].values()) == stats["correct_top1"]
        assert stats["correct_by_decision"]["known"] == stats["correct_accepted"]
        files = stats["by_recording"]
        assert set(files) == set(report["recordings"])
        assert sum(f["hits"] for f in files.values()) == stats["correct_top1"]
        assert sum(f["unknown_correct"] for f in files.values()) == stats["unknown_correct"]
        assert sum(f["false_known"] for f in files.values()) == stats["false_known"]
    comparison = json.loads((folder / "comparison.json").read_text())["fusion_test"]
    for kind in ("clean", "mismatch"):
        expected = len(comparison["pair_ids"][kind])
        assert comparison["default"][kind + "_gated"]["count"] == expected
        assert comparison["screened_full"][kind + "_gated"]["count"] == expected
