"""Independent recurrence scoring, review isolation and offline CLI behavior."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import discover_calls as calls
from src.batch import offline
from src.config import MODELS
from src.discovery import capped_unknowns
from src.recurrence import (
    cluster_scores,
    compare,
    pair_scores,
    recurring_clusters,
    reference_pairs,
    retrieval,
    select_settings,
    similarity_tree,
)


def item(i, group, *labels, kind="unknown"):
    return {
        "id": i,
        "source": "fixture",
        "group_id": group,
        "offset": i * 4,
        "labels": list(labels),
        "kind": kind,
        "split": "validation",
    }


def test_source_cap_and_tie_order_are_stable():
    rows = [item(i, "a") for i in range(7)] + [item(7, "b")]
    outcomes = ["unknown"] * 6 + ["known", "unknown"]
    novelty = [0.4, 0.5, 0.5, 0.9, 0.3, 0.1, 1, 0.6]
    assert capped_unknowns(rows, outcomes, novelty).tolist() == [3, 7, 1, 2, 0, 4]
    with pytest.raises(ValueError, match="Misaligned"):
        capped_unknowns(rows, outcomes, novelty[:3])


def test_cross_session_pair_scores_exclude_shared_known_and_unassigned_calls():
    rows = [
        item(0, "a", "local", "frog"),
        item(1, "a", "frog"),
        item(2, "b", "local", "crow"),
        item(3, "c", "frog"),
        item(4, "d", "local", kind="known"),
        item(5, "e", kind="noise"),
    ]
    cross, truth = reference_pairs(rows, ["local"])
    assert not cross[0, 1] and not truth[0, 2]
    assert truth.sum() == 4
    labels = np.array([1, -1, 1, 1, -1, -1])
    scores = cluster_scores(labels, rows, ["local"], cross, truth)
    assert scores["pairs"] == {
        "correct": 1,
        "proposed": 3,
        "possible": 2,
        "precision": 1 / 3,
        "recall": 0.5,
        "f1": 0.4,
    }
    assert scores["reference_label_purity"] == 2 / 5
    assert scores["subgroups"]["mixed"] == {"observations": 2, "clustered": 2}
    assert pair_scores(np.full(6, -1), cross, truth)["precision"] is None
    assert retrieval(truth.astype(float), cross, truth)[0] == 3


def test_site_day_overrides_file_identity_and_no_truth_in_review():
    rows = [
        dict(
            item(i, str(i), "secret"),
            source="Western Ghats",
            path=f"WGH_000{i}_0001_20191001_07000{i}.flac",
        )
        for i in range(2)
    ]
    rows.append(item(2, "other", "x"))
    data = np.array([[1.0, 0.0], [1.0, 0.0], [0.8, 0.6]])
    review = calls.review_calls(rows, data)
    assert review["groups"] == []
    assert review["reciprocal_neighbors"] == [
        {"ids": [0, 2], "starts_s": [0.0, 8.0], "cosine": 0.8}
    ]
    assert "secret" not in json.dumps(review)
    for row in rows:
        row.pop("labels")
        row.pop("kind")
    assert calls.review_calls(rows, data) == review
    assert not calls.review_calls(rows[:2], data[:2])["reciprocal_neighbors"]


def test_average_linkage_requires_cross_session_evidence():
    _, tree = similarity_tree(np.repeat(np.eye(2), 2, axis=0))
    result = recurring_clusters(tree, 0.9, np.array(["a", "a", "b", "c"]))
    assert result[:2].tolist() == [-1, -1]
    assert result[2] == result[3] and result[2] >= 0
    with pytest.raises(ValueError):
        similarity_tree(np.full((3, 2), np.nan))


def test_threshold_search_rejects_holdouts_and_duplicate_ids():
    rows = [item(i, str(i), f"species-{i // 3}") for i in range(6)]
    features = {"whole": np.repeat(np.eye(2), 3, axis=0)}
    settings = select_settings(rows, features, [])
    assert settings["cutoffs"]["whole"] == 0.95
    for split in ("test", "external", "train"):
        rows[0]["split"] = split
        with pytest.raises(ValueError, match="Only validation"):
            select_settings(rows, features, [])
    with pytest.raises(ValueError, match="Duplicate"):
        compare([rows[0]] * 6, features, np.zeros(6), [], settings)


def test_representative_prefers_flagged_segment_and_pads_last_clip():
    samples = np.arange(256003, dtype=np.float32)
    segments = [
        SimpleNamespace(start=i * 4, classification=k)
        for i, k in enumerate(("known", "unknown", "unknown"))
    ]

    def encode(batch, sample_rate, return_context):
        assert sample_rate == 32000 and return_context and len(batch) == 2
        return None, None, np.array([[0, 0, 0.1], [0, 0, 0.9]])

    start, clip = calls.representative(SimpleNamespace(encode=encode), samples, segments)
    assert start == 8 and clip.shape == (128000,)
    assert np.array_equal(clip[:3], samples[-3:]) and not clip[3:].any()


def test_offline_review_isolates_errors_and_drops_exact_repeats(tmp_path, monkeypatch):
    def analyze(x):
        kind = "unknown" if x[0] else "known"
        return SimpleNamespace(
            classification=kind, segments=[SimpleNamespace(classification=kind, start=0)]
        )

    def read(path, **kwargs):
        assert kwargs["local_only"]
        return np.full(32000, int(path.name), dtype=np.float32)

    monkeypatch.setattr(calls, "decode_audio", read)
    monkeypatch.setattr(
        calls, "whole_features", lambda e, x: (np.ones((len(x), 2)), np.zeros((len(x), 1)))
    )
    lines = ["{}", "{", json.dumps({"id": "gone", "audio_path": str(tmp_path / "missing")})]
    for i, name in enumerate(["0", "1", "1", "2"]):
        path = tmp_path / name
        path.touch()
        lines.append(json.dumps({"id": i, "audio_path": str(path)}))
    with offline():
        run = calls.analyze_records(lines, SimpleNamespace(analyze_audio=analyze), None)
        assert run == calls.analyze_records(lines, SimpleNamespace(analyze_audio=analyze), None)
        assert not calls.analyze_records([], None, None)["groups"]
    assert run["unique_unfamiliar"] == 2
    assert all("error" in obs for obs in run["observations"][:3])
    assert run["observations"][3]["classification"] == "known"
    assert run["observations"][5]["duplicate_of"] == 1
    assert run["reciprocal_neighbors"][0]["ids"] == [1, 3]


def test_saved_discovery_comparison_reproduces_production_control():
    path = MODELS / "discovery_experiment/comparison.json"
    if not path.exists() or not (MODELS / "discovery.json").exists():
        pytest.skip("Local discovery comparison unavailable")
    result = json.loads(path.read_text())
    original = json.loads((MODELS / "discovery.json").read_text())["metrics"][0]
    test = result["test"]
    assert test["observations"] == original["observations"]
    for key in ("clusters", "unclustered", "reference_label_purity"):
        assert test["methods"]["whole_density"][key] == original[key]
    assert result["settings"]["selected"] == max(
        result["validation"]["methods"],
        key=lambda k: result["validation"]["methods"][k]["pairs"]["f1"],
    )
    assert result["external_flagged"]["observations"] == result["external"]["decisions"]["unknown"]
    assert result["external"]["contributors"] == result["external_all"]["observations"]


def test_response_mask_is_global_and_leaves_unmasked_features_intact(monkeypatch):
    from src import evaluate_discovery as experiment

    encoder = SimpleNamespace(
        outside_species=["first", "second", "other"],
        indices=[0],
        matched=np.array([True]),
        outside_indices=[1, 2, 3],
        context_scores=lambda scores: np.zeros((len(scores), 4)),
    )
    profiles = np.array([[0.9, 0.1, 0.2], [0.1, 0.9, 0.2]])
    monkeypatch.setattr(
        experiment, "whole_features", lambda enc, batch: (np.ones((len(batch), 2)), profiles)
    )
    monkeypatch.setattr(
        experiment,
        "responses",
        lambda enc, batch: (np.zeros((len(batch), 4)), np.ones((len(batch), 2))),
    )
    clips = np.zeros((2, 128000), dtype=np.float32)
    original, _ = experiment.descriptors(encoder, clips)
    changed, _ = experiment.descriptors(encoder, clips, mask=["second", "first"])
    for name, values in original.items():
        np.testing.assert_array_equal(changed[name], values)
    assert not np.array_equal(changed["whole_profile"][0], changed["whole_profile"][1])
    assert changed["masked"].shape == (2, 3)
    np.testing.assert_array_equal(changed["masked"][0], changed["masked"][1])
