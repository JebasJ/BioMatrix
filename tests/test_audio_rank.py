import json

import numpy as np
import pytest

from src import evaluate_audio_rank as replay
from src.audio_rank import OUT, neighborhood, rank_scores, reference_votes, rerank_known
from src.audio_transfer import Samples
from src.batch import BATCH_AUDIO_VARIANTS, offline
from src.config import MODELS
from src.inference import WildlifeModels


def test_cosine_votes_and_context_have_bounded_influence():
    features = np.array([[2, 0], [0, 4], [1, 1]])
    votes = reference_votes(features, np.eye(2), np.eye(2))
    np.testing.assert_allclose(votes, [[1, 0], [0, 1], [0.5, 0.5]], atol=1e-7)
    np.testing.assert_allclose(
        neighborhood(votes, radius=1), [[0.5, 0.5], [0.5, 0.5], [0.25, 0.75]]
    )
    np.testing.assert_allclose(neighborhood(votes[:1]), votes[:1], atol=1e-7)
    scores = rank_scores(np.array([[0.20, 0.15]]), np.array([[0.1, 0.1]]), votes[1:2])
    assert scores.argmax() == 1 and 0 < scores.max() <= 1


def test_known_only_rerank_preserves_empty_rejections_and_caps_confidence():
    p = np.array([[0.4, 0.2]] * 4 + [[0.01, 0], [0.31, 0.18]])
    proposed = np.array([[0.1, 0.8]] * 5 + [[0.01, 0.02]])
    labels = ["known", "unknown", "ambiguous", "noise", "known", "known"]
    result = rerank_known(p, proposed, labels)
    assert result[0].argmax() == 1
    np.testing.assert_array_equal(result[1:], p[1:])
    assert np.all(result.max(1) <= p.max(1))
    np.testing.assert_array_equal(p[0], [0.4, 0.2])
    with pytest.raises(ValueError):
        rerank_known(p, proposed, labels[:-1])


def test_invalid_references_and_predictions_fail_loudly():
    for y in [np.eye(3), np.ones((2, 2)), np.full((2, 2), np.nan)]:
        with pytest.raises(ValueError):
            reference_votes(np.eye(2), np.eye(2), y)
    with pytest.raises(ValueError):
        rank_scores(np.array([[1, np.nan]]), np.eye(2)[:1], np.eye(2)[:1])
    with pytest.raises(ValueError):
        replay.stream_indices([{"path": "test", "offset": 1}])


@pytest.mark.parametrize("field", ["group", "recording", "path"])
def test_holdout_never_becomes_reference(field):
    rows = [
        {"group": "a", "recording": "one", "path": "x", "split": "train"},
        {"group": "b", "recording": "two", "path": "y", "split": "holdout"},
    ]
    rows[1][field] = rows[0][field]
    external = Samples(rows, *[np.eye(2) for _ in range(4)])
    with pytest.raises(ValueError, match=field):
        replay.training_pools(external)


def test_full_grid_uses_unlabelled_neighbors_and_isolates_files_and_phases(monkeypatch):
    monkeypatch.setattr(replay, "RATE", 1)
    waves = {"a": [1, 0, -1, 0, -1, 0, -1, 0, 1], "b": [-1, -1, -1, -1]}
    monkeypatch.setattr(replay, "decode_audio", lambda path, **kwargs: np.array(waves[path.name]))

    class Encoder:
        def encode(self, clips, rate, return_context):
            x = np.column_stack([clips[:, 0] > 0, clips[:, 0] < 0]).astype(float)
            return x, x, x

    rows = [
        {"path": path, "offset": offset}
        for path, offset in [("a", 0), ("b", 0), ("a", 2), ("a", 8)]
    ]
    x, _, _, support = replay.dense_streams(rows, Encoder(), (np.eye(2), np.eye(2)))
    np.testing.assert_allclose(x, [[1, 0], [0, 1], [0, 1], [1, 0]])
    np.testing.assert_allclose(support, [[2 / 3, 1 / 3], [0, 1], [0, 1], [2 / 3, 1 / 3]], atol=1e-6)
    with pytest.raises(ValueError, match="after"):
        replay.dense_streams([{"path": "a", "offset": 10}], Encoder(), (np.eye(2), np.eye(2)))


def test_audio_rank_is_opt_in_and_repeatable():
    assert "reference_rank" in BATCH_AUDIO_VARIANTS
    assert WildlifeModels(device="cpu").audio_variant == "baseline"
    if not (OUT / "references.npz").is_file() or not (MODELS / "audio.pt").is_file():
        pytest.skip("Requires local acoustic reference bank and checkpoints")
    with offline():
        model = WildlifeModels(audio_variant="reference_rank", device="cpu")
        signal = np.random.default_rng(2026).normal(0, 0.02, 132000).astype(np.float32)
        output = model.analyze_audio(signal)
        assert output == model.analyze_audio(signal)
        assert len(output.segments) == 2


def test_matched_report_integrity():
    if not (OUT / "comparison.json").is_file():
        pytest.skip("Requires local audio rank evaluation")
    report = json.loads((OUT / "comparison.json").read_text())
    for key in ("validation", "test", "reserved", "additional", "timed"):
        record = report[key]
        base = record["default"]
        for name in ("clip", "reference_rank"):
            result = record[name]
            assert result["top1"] <= result["top3"] <= record["known"]
            assert result["correct_with_default_gate"] <= record["accepted_known_windows"]
            assert (
                result["top1"] - base["top1"]
                == result["correct_with_default_gate"] - base["correct_with_default_gate"]
            )


def test_cli_metrics_count_misses_and_reject_changed_decisions():
    from src.check_audio_rank import measure

    rows = [
        {"id": i, "kind": kind, "source": "fixture", "group_id": i, "labels": ["B"]}
        for i, kind in enumerate(("known", "known", "unknown", "noise"))
    ]
    baseline = [
        {
            "id": i,
            "classification": label,
            "confidence": 0.5,
            "candidates": [{"species": "A"}],
            "modalities": [],
        }
        for i, label in enumerate(("known", "known", "unknown", "noise"))
    ]
    baseline[1]["candidates"] = []
    other = [x.copy() for x in baseline]
    other[0]["candidates"] = [{"species": "B"}]
    result = measure(rows, baseline, other)
    assert result["known_windows"] == 2
    assert result["baseline"]["top1"] == 0
    assert result["reference_rank"]["accepted_empty"] == 1
    assert result["reference_rank"]["accepted_correct"] == 1
    other[2]["classification"] = "known"
    with pytest.raises(ValueError, match="decision"):
        measure(rows, baseline, other)
