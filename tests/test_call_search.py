"""Offline, cross-session call search using only audio evidence."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.batch import offline
from src.call_search import WIDTH, find_matches, index_recording
from src.discover_calls import search_records
from src.evaluate_frogs import evaluate_queries


class Encoder:
    def encode(self, clips, sample_rate):
        assert clips.shape[1] == WIDTH and len(clips) <= 8 and sample_rate == 32000
        return None, clips[:, :2]


def track(name, group, *vectors, offset=0, path=None):
    clips = np.zeros((len(vectors), WIDTH), dtype=np.float32)
    clips[:, :2] = vectors
    return index_recording(Encoder(), clips.ravel(), id=name, group=group, path=path, offset=offset)


def test_search_excludes_session_path_query_copies_and_duplicate_returns():
    query = track("q", "site", [0, 1], [1, 0], path="source")
    gallery = [
        query,
        track("session", "site", [2, 0]),
        track("same_file", None, [3, 0], path="source"),
        track("copy", "elsewhere", [1, 0], [4, 0]),
        track("lower", "A", [1, 2]),
        track("first", "A", [-1, 0], [1, 1], offset=20),
        track("repeat", "B", [1, 1]),
        track("silent", "C", [0, 0]),
        track("second", None, [0, 2]),
        track("third", None, [0, 0], [-2, 0]),
    ]
    matches = find_matches(query, 1, gallery)
    assert [r["id"] for r in matches] == ["first", "second", "third"]
    assert [r["start_s"] for r in matches] == [24, 0, 4]
    assert matches[0]["cosine"] == pytest.approx(2**-0.5)
    assert find_matches(query, 1, gallery, limit=1) == matches[:1]
    assert not find_matches(query, 1, [])


def test_search_rejects_bad_windows_and_handles_padded_tail():
    x = np.zeros(9 * WIDTH + 2, dtype=np.float32)
    x[-1] = 1
    query = index_recording(Encoder(), x, id=0)
    assert query.vectors.shape == (10, 2)
    assert not find_matches(query, 9, [])
    for i in (-1, 0, 10):
        with pytest.raises(ValueError):
            find_matches(query, i, [])
    for samples in (x[:0], [np.inf], [[1]]):
        with pytest.raises(ValueError):
            index_recording(Encoder(), samples, id=0)
    invalid = SimpleNamespace(encode=lambda *args, **kwargs: (None, np.full((1, 2), np.nan)))
    with pytest.raises(ValueError, match="embedding"):
        index_recording(invalid, x[:1], id=0)


def test_offline_query_is_reproducible_and_ignores_reference_fields(tmp_path):
    lines = ["{", json.dumps({"id": "bad", "audio_path": str(tmp_path / "missing")})]
    for i in range(8):
        path = tmp_path / f"{i}.wav"
        sf.write(path, np.array([0.25, i / 16]), 32000)
        lines.append(
            json.dumps(
                {
                    "id": i,
                    "audio_path": str(path),
                    "classification": "known",
                    "labels": ["irrelevant"],
                }
            )
        )
    with offline():
        report = search_records(lines, Encoder(), "0")
        assert report == search_records(lines, Encoder(), "0")
    assert [m["id"] for m in report["matches"]] == [1, 2, 3, 4, 5]
    assert all("error" in d for d in report["observations"][:2])
    assert "labels" not in json.dumps(report)
    for bad in (
        lines + [lines[2]],
        [lines[0]],
        lines + [json.dumps({"id": "0", "audio_path": str(path)})],
    ):
        with pytest.raises(ValueError, match="one valid"):
            search_records(bad, Encoder(), "0")


def test_query_metrics_keep_misses_and_allow_review_of_known_predictions():
    query = track("q", "field", [1, 0])
    gallery = [track(1, "a", [2, 0]), track(2, "b", [2, 1])]
    rows = [
        {"id": 1, "baseline": "unknown", "kind": "noise", "labels": []},
        {"id": 2, "baseline": "known", "kind": "unknown", "labels": ["frog"]},
    ]
    result = evaluate_queries([(query, 0, "frog"), (query, 0, "other")], gallery, rows)
    assert result["all"]["queries"] == result["alerts"]["queries"] == 2
    assert result["all"]["top1"] == result["alerts"]["top5"] == 0
    assert result["all"]["top5"] == 1
    assert result["all"]["cases"][0]["correct_ranks"] == [2]


def test_search_intervals_compare_the_same_queries_across_pools():
    gallery = [track(1, "a", [2, 0]), track(2, "b", [2, 1])]
    rows = [
        {"id": 1, "baseline": "known", "kind": "unknown", "labels": ["frog"]},
        {"id": 2, "baseline": "unknown", "kind": "noise", "labels": []},
    ]
    queries = [(track(name, name, [1, 0]), 0, "frog") for name in ("field1", "field2")]
    report = evaluate_queries(queries, gallery, rows)
    assert report["top5_delta_95pct"] == [1, 1]
    assert report["top1_delta_95pct"] == [1, 1]
