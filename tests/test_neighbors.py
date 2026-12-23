"""Cross-session grouping must preserve the review evidence and decision boundary."""

import json

import numpy as np
import pytest

from src.config import MODELS
from src.discover_calls import review_calls
from src.evaluate_neighbors import compare, select
from src.shared_neighbors import shared_clusters


def examples():
    rows = [
        {
            "id": i,
            "source": "scan",
            "group_id": str(i),
            "offset": i * 4,
            "kind": "unknown",
            "labels": [str(i // 4)],
        }
        for i in range(8)
    ]
    return rows, np.repeat(np.eye(2), 4, axis=0)


def test_groups_use_distinct_sessions_and_ignore_silence():
    _, vectors = examples()
    values = np.vstack([vectors, [0, 0]])
    labels = shared_clusters(values, range(9))
    assert labels[0] > 0 and labels[4] > 0 and labels[0] != labels[4]
    assert labels.tolist() == [labels[0]] * 4 + [labels[4]] * 4 + [-1]
    np.testing.assert_array_equal(labels, shared_clusters(values * 8, range(9)))
    assert (shared_clusters(vectors, ["a"] * 4 + ["b"] * 2 + ["c"] * 2) == -1).all()
    single = shared_clusters(vectors, ["a"] * 4 + list("bcde"))
    assert (single[:4] == -1).all() and (single[4:] > 0).all()


def test_uninformative_overlap_cannot_link_orthogonal_sounds():
    assert (shared_clusters(np.eye(4), range(4)) == -1).all()
    assert (shared_clusters(np.ones((4, 2)), range(4)) > 0).all()
    assert shared_clusters(np.empty((0, 0)), []).size == 0


def test_invalid_input_and_held_out_selection_are_rejected():
    with pytest.raises(ValueError, match="acoustic"):
        shared_clusters([[1], [2]], ["a"])
    with pytest.raises(ValueError, match="acoustic"):
        shared_clusters([[np.nan]], ["a"])
    with pytest.raises(ValueError, match="training and validation"):
        select([([{"split": "test"}], np.ones((1, 2)), [])] * 3)


def test_shared_review_ignores_species_and_keeps_reciprocal_matches():
    rows, values = examples()
    report = review_calls(rows, values, shared=True)
    assert report["method"] == "shared_neighbors"
    assert len(report["groups"]) == 2
    assert all(group["sessions"] == 4 for group in report["groups"])
    assert report["reciprocal_neighbors"] == review_calls(rows, values)["reciprocal_neighbors"]
    for row in rows:
        del row["labels"], row["kind"]
    assert review_calls(rows, values, shared=True) == report


def test_scoring_keeps_filtered_pairs_in_denominator():
    rows, values = examples()
    result = compare(rows, values, [], [True] * 4 + [False] * 4)
    pairs = result["shared"]["pairs"]
    assert pairs["correct"] == pairs["proposed"] == 6
    assert pairs["possible"] == 12 and pairs["recall"] == 0.5
    result = compare(rows, values, [], [False] * 8)
    assert result["density"]["pairs"]["recall"] == result["shared"]["pairs"]["recall"] == 0
    with pytest.raises(ValueError, match="selection"):
        compare(rows, values, [], [True] * 7)
    rows[0].update(kind="noise", labels=[])
    assert "reference_label_purity" not in compare(rows, values, [])["shared"]
    assert "reference_label_purity" in compare(rows, values, ["known"])["shared"]


def test_local_reports_match_review_and_keep_known_candidates():
    folder = MODELS / "discovery_experiment"
    paths = [
        MODELS / "discovery.json",
        folder / "shared_neighbors.json",
        folder / "neighbors_comparison.json",
    ]
    if not all(p.exists() for p in paths):
        pytest.skip("Requires original discovery, shared review and offline comparison")
    original, shared, results = [json.loads(p.read_text()) for p in paths]
    assert shared["audio_review"] == original["audio_review"]
    assert shared["audio_clustering"] == "shared_neighbors"
    for report, key in [(original, "density"), (shared, "shared")]:
        audio = next(m for m in report["metrics"] if m["modality"] == "audio")
        assert report["audio_clustering"] == audio["clustering_method"]
        for metric in ("clusters", "unclustered", "reference_label_purity"):
            assert audio[metric] == results["test"][key][metric]
    assert [m for m in shared["metrics"] if m["modality"] == "image"] == [
        m for m in original["metrics"] if m["modality"] == "image"
    ]


def test_production_discovery_reports_are_distinct_session_disjoint_and_consistent():
    prod_dir = MODELS / "audio_production"
    density_path = prod_dir / "discovery.json"
    shared_path = prod_dir / "shared_neighbors.json"
    if not (density_path.exists() and shared_path.exists()):
        pytest.skip("Requires production discovery and shared_neighbors reports")
    density = json.loads(density_path.read_text())
    shared = json.loads(shared_path.read_text())
    assert density["audio_review"] == shared["audio_review"]
    # Same observation IDs across both reports for dashboard toggling, but distinct audio algorithms
    assert [p["id"] for p in density["points"]] == [p["id"] for p in shared["points"]]
    d_audio = next(m for m in density["metrics"] if m["modality"] == "audio")
    s_audio = next(m for m in shared["metrics"] if m["modality"] == "audio")
    assert density["audio_clustering"] == d_audio["clustering_method"] == "hdbscan_density"
    assert shared["audio_clustering"] == s_audio["clustering_method"] == "known_svd4_shared"
    assert s_audio.get("svd_shared_session_overlap") == 0
    assert s_audio.get("svd_excluded_eval_sessions", 0) > 0
    # Reports must NOT be accidentally duplicated when audio algorithms differ
    d_assign = [p["cluster"] for p in density["points"] if p["modality"] == "audio"]
    s_assign = [p["cluster"] for p in shared["points"] if p["modality"] == "audio"]
    assert d_assign != s_assign
    # Visual clustering stays identical across both audio toggle views
    assert [m for m in density["metrics"] if m["modality"] == "image"] == [
        m for m in shared["metrics"] if m["modality"] == "image"
    ]


def test_discovery_api_shared_report_is_opt_in(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src import api

    monkeypatch.setattr(api, "MODELS", tmp_path)
    (tmp_path / "discovery.json").write_text('{"clusters":["original"]}')
    with TestClient(api.app) as client:
        url = "/api/discovery?shared_neighbors=true"
        assert client.get(url).status_code == 404
        folder = tmp_path / "discovery_experiment"
        folder.mkdir()
        (folder / "shared_neighbors.json").write_text('{"clusters":["shared"]}')
        assert client.get(url).json()["clusters"] == ["shared"]
        assert client.get("/api/discovery").json()["clusters"] == ["original"]
        assert client.get("/api/discovery?shared_neighbors=invalid").status_code == 422
