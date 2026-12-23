"""Cross-contributor evaluation without network access or model downloads."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import collect_frog_check as frogs
from src.call_signature import disjoint_pairs, signature, signature_features
from src.evaluate_frogs import annotated_decisions, score_pool, verify_inventory


def record(i, name, author):
    return {
        "id": str(i),
        "key": i,
        "species": name,
        "recordist": author,
        "date": "2022-01-01",
        "url": f"https://example.org/{i}",
        "pcm_sha256": str(i),
    }


def test_synonyms_exclude_renamed_taxa_in_both_cohorts():
    one, two, three = [record(i, n, "A") for i, n in enumerate(["A aa", "B bb", "C cc"])]
    synonyms = {"0": [], "1": ["Other bb"], "2": []}
    result = frogs.selection(
        [one, two, three], {"a": two, "b": three}, synonyms, {"Other bb", "A aa"}
    )
    assert result == {"focal": [three], "timed": {"b": three}}
    with pytest.raises(KeyError):
        frogs.has_channel(one, {}, set())


def test_frog_cohort_keeps_one_per_contributor_and_requires_recurrence():
    first, second, third = [
        record(i, "A aa", author) for i, author in enumerate(["one", " TWO ", "two"])
    ]
    other = record(3, "B bb", "three")
    assert frogs.retain([second, first, third, other, None], set()) == [first, third]
    assert not frogs.retain([first, second, third], {"0"})
    assert not frogs.retain([first, second, dict(third, pcm_sha256="0")], set())
    assert not frogs.retain([first, dict(second, url=first["url"] + "?v=2")], set())


def test_inventory_detects_tampered_sources_and_timing():
    rows = [record(1, "A aa", "one"), record(2, "A aa", "two")]
    plan = {"focal": rows, "timed": {"field": {"events": [[0, 1]]}}}
    verify_inventory(plan, plan, set())
    with pytest.raises(ValueError, match="focal"):
        verify_inventory(
            plan, dict(plan, focal=[rows[0], dict(rows[1], recordist="unknown")]), set()
        )
    with pytest.raises(ValueError, match="Timed"):
        verify_inventory(plan, dict(plan, timed={"field": {"events": [[0, 2]]}}), set())


def test_event_midpoints_are_counted_once_and_separate_from_windows():
    segments = [
        SimpleNamespace(start=0, end=4, classification="unknown"),
        SimpleNamespace(start=4, end=5, classification="noise"),
    ]
    result = annotated_decisions(segments, [[1, 1.1], [1, 1.2], [3.5, 4.5]])
    assert result["annotated_windows"] == 2
    assert result["window_decisions"] == {"unknown": 1, "noise": 1}
    assert result["event_decisions"] == {"unknown": 2, "noise": 1}
    with pytest.raises(ValueError, match="time"):
        annotated_decisions(segments, [[1, 5.1]])


def test_signature_distinguishes_pitch_and_pulse_rate_without_class_scores():
    t = np.arange(128000) / 32000

    def sound(hz, pulses):
        return np.sin(2 * np.pi * hz * t) * np.sin(np.pi * pulses * t) ** 4

    original = sound(1500, 8)
    x = signature(original)
    np.testing.assert_allclose(signature(original / 8), x)
    assert x.shape == (114,) and np.linalg.norm(x) == pytest.approx(1.0)
    assert x @ signature(sound(3300, 8)) < 0.9
    assert x @ signature(sound(1500, 20)) < 0.9
    assert not signature(0 * original).any()
    vectors = signature_features([original], np.array([[0.0, 2.0]]))
    assert vectors["whole_signature"].shape == (1, 116)
    with pytest.raises(ValueError):
        signature(original[:-1])
    with pytest.raises(ValueError):
        signature(np.full_like(t, np.nan))


def test_pair_budget_excludes_same_recordist_and_reuse():
    scores = np.eye(6)
    scores[0, 1] = 1.0
    scores[0, 2] = 0.99
    scores[1, 3] = 0.98
    scores[2, 4] = 0.97
    groups = ["one", "one", "two", "three", "four", "five"]
    assert disjoint_pairs(scores, groups, 5) == [(0, 2), (3, 4)]
    assert disjoint_pairs(scores, groups, 1) == [(0, 2)]
    with pytest.raises(ValueError):
        disjoint_pairs(scores, groups[:-1])


def test_noise_controls_are_distractors_and_missed_pairs_do_not_disappear():
    rows = [
        {
            "id": i,
            "group_id": str(i),
            "source": "fixture",
            "kind": "unknown" if i < 2 else "noise",
            "labels": ["A"] if i < 2 else [],
        }
        for i in range(4)
    ]
    vectors = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    result = score_pool(rows, {"whole": vectors}, [])
    assert result["eligible_queries"] == 2 and result["positive_pairs"] == 1
    assert result["methods"]["whole"]["correct"] == 0
    assert result["methods"]["whole"]["noise_pairs"] == 2
    assert score_pool([], {"whole": vectors[:0]}, [])["observations"] == 0
    with pytest.raises(ValueError, match="misaligned"):
        score_pool(rows, {"whole": vectors[:2]}, [])


def test_frozen_plan_refuses_contributor_overlap_and_changed_vocabulary(tmp_path, monkeypatch):
    import hashlib
    import json

    labels = tmp_path / "labels.txt"
    labels.write_text("Bird species_Common name\n")
    row = dict(record(1, "A aa", " One "), country="IN")
    meta = {"labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(), "candidates": [row]}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(frogs, "OUT", tmp_path)
    monkeypatch.setattr(frogs, "LABELS", labels)
    monkeypatch.setattr(frogs, "exclusions", lambda: ({"one"}, set(), set()))
    with pytest.raises(ValueError, match="ineligible"):
        frogs.frozen_plan()
    labels.write_text("A aa_Frog\n")
    with pytest.raises(ValueError, match="vocabulary"):
        frogs.frozen_plan()
