"""Unit tests for monotonic open-set review and multi-site field frog selection."""

import numpy as np
import pytest

from scripts import collect_field_frogs as ff
from src.evaluate_field_frogs import timing_boxes, valid_box, verify_sites, window_labels
from src.evaluate_monotonic import alert_profile, recording_decision, validation_folds
from src.monotonic_review import (
    MONOTONIC_CAUTIOUS,
    MONOTONIC_UNKNOWN,
    monotonic_decisions,
    monotonic_scores,
    select_monotonic_policy,
)


def test_monotonic_gate_forbids_empty_known_and_catches_birdnet_absent_calls():
    # Row 0: strong local species, low outside -> known
    # Row 1: BirdNET-absent frog (tiny local, tiny outside, low noise) -> unknown / ambiguous
    # Row 2: strong outside animal beating local -> unknown
    # Row 3: human speech only (context[:, 3] high, outside_animal low) -> not triggered by animal gap
    # Row 4: environmental noise -> noise overrides everything
    # Row 5: local above tau_local but local score below 0.15 display cutoff -> ambiguous (never empty known!)
    scores = np.array(
        [
            [0.70, 0.05],
            [0.08, 0.06],
            [0.20, 0.05],
            [0.55, 0.05],
            [0.70, 0.05],
            [0.12, 0.01],
        ],
        dtype=np.float32,
    )
    prior = np.array(
        [
            [0.65, 0.01],
            [0.004, 0.002],
            [0.12, 0.01],
            [0.45, 0.01],
            [0.65, 0.01],
            [0.25, 0.01],
        ],
        dtype=np.float32,
    )
    context = np.array(
        [
            [0.05, 0.01, 0.05, 0.01],
            [0.01, 0.01, 0.01, 0.01],
            [0.80, 0.01, 0.80, 0.01],
            [0.90, 0.01, 0.02, 0.90],
            [0.05, 0.80, 0.05, 0.01],
            [0.02, 0.01, 0.02, 0.01],
        ],
        dtype=np.float32,
    )
    noise = np.array([0.02, 0.05, 0.05, 0.02, 0.97, 0.02], dtype=np.float32)

    out_u = monotonic_decisions(scores, prior, context, noise, 0.95, MONOTONIC_UNKNOWN)
    out_c = monotonic_decisions(scores, prior, context, noise, 0.95, MONOTONIC_CAUTIOUS)
    assert out_u == ["known", "unknown", "unknown", "known", "noise", "ambiguous"]
    assert out_c == ["known", "ambiguous", "unknown", "known", "noise", "ambiguous"]


def test_monotonic_gate_is_sign_consistent_and_rejects_bad_inputs():
    prior = np.array([[0.10, 0.01], [0.50, 0.01]], dtype=np.float32)
    context = np.array([[0.20, 0.0, 0.20, 0.0], [0.20, 0.0, 0.20, 0.0]], dtype=np.float32)
    ml, gap = monotonic_scores(prior, context)
    assert ml[1] > ml[0]
    assert gap[1] < gap[0]

    with pytest.raises(ValueError):
        monotonic_scores(prior, context[:, :2])
    with pytest.raises(ValueError):
        monotonic_decisions(
            np.array([[np.nan, 0.1]]), prior[:1], context[:1], np.array([0.1]), 0.95
        )


def test_select_monotonic_policy_respects_false_unknown_cap():
    scores = np.array(
        [[0.8, 0.05]] * 8 + [[0.1, 0.05]] * 2 + [[0.1, 0.05]] * 10 + [[0.01, 0.01]] * 5,
        dtype=np.float32,
    )
    prior = np.array(
        [[0.7, 0.01]] * 8 + [[0.01, 0.01]] * 2 + [[0.005, 0.001]] * 10 + [[0.001, 0.001]] * 5,
        dtype=np.float32,
    )
    context = np.array(
        [[0.05, 0.0, 0.05, 0.0]] * 10 + [[0.8, 0.0, 0.8, 0.0]] * 10 + [[0.05, 0.5, 0.05, 0.0]] * 5,
        dtype=np.float32,
    )
    noise = np.array([0.02] * 20 + [0.98] * 5, dtype=np.float32)
    kinds = ["known"] * 10 + ["unknown"] * 10 + ["noise"] * 5
    pol = select_monotonic_policy(scores, prior, context, noise, kinds, 0.95)
    out = np.array(monotonic_decisions(scores, prior, context, noise, 0.95, pol))
    assert (out[:10] == "unknown").mean() <= 0.20
    assert (out[10:20] == "unknown").mean() == 1.0
    assert (out[20:] == "noise").mean() == 1.0


def test_alert_profile_separates_persistent_background_from_distinct_events():
    prof = alert_profile(
        {
            "a": ["noise", "unknown", "noise", "unknown", "unknown", "unknown", "noise"],
            "b": ["unknown", "unknown", "noise"],
        }
    )
    assert prof["windows"] == 10
    assert prof["unknown_windows"] == 6
    assert prof["persistent_unknown_windows"] == 3
    assert prof["distinct_unknown_windows"] == 3
    assert recording_decision(["known", "known", "unknown"]) == "known"
    assert recording_decision(["known", "unknown", "unknown"]) == "unknown"
    assert recording_decision(["known", "unknown"]) == "ambiguous"
    assert recording_decision(["noise", "noise"]) == "noise"


def test_field_frog_selection_enforces_disjoint_sites_dates_and_synonyms():
    def rec(i, sp, key, site, date, mb=50.0):
        return {
            "id": f"kerala_{date}_{i}",
            "species": sp,
            "key": key,
            "state": "kerala",
            "session": f"kerala_{date}",
            "date": date,
            "site": site,
            "recordist": "A",
            "duration": 300.0,
            "expected_mb": mb,
            "validated": False,
            "source": "x",
            "license": "CC BY-NC 4.0",
            "boxes": [[1, 2, 1000, 3000, sp]],
        }

    cands = {
        "Frog alpha": [
            rec(1, "Frog alpha", 1, 10, "2024-01-01"),
            rec(2, "Frog alpha", 1, 10, "2024-01-02"),  # same site as 1 -> skip
            rec(3, "Frog alpha", 1, 11, "2024-01-01"),  # same date as 1 -> skip
            rec(4, "Frog alpha", 1, 12, "2024-01-03"),
        ],
        "Frog beta": [
            rec(5, "Frog beta", 2, 10, "2024-02-01"),  # site 10 taken by alpha -> skip
            rec(6, "Frog beta", 2, 13, "2024-02-02"),
            rec(7, "Frog beta", 2, 14, "2024-02-03"),
        ],
        "Frog renamed": [
            rec(8, "Frog renamed", 3, 20, "2024-03-01"),
            rec(9, "Frog renamed", 3, 21, "2024-03-02"),
        ],
    }
    synonyms = {"1": [], "2": [], "3": ["BirdNET species"]}
    chosen = ff.select(cands, synonyms, {"BirdNET species"}, {"Frog beta"}, set(), limit=6)
    assert set(chosen) == {
        "kerala_2024-01-01_1",
        "kerala_2024-01-03_4",
        "kerala_2024-02-02_6",
        "kerala_2024-02-03_7",
    }
    assert len({r["site"] for r in chosen.values()}) == 4
    assert not chosen["kerala_2024-01-01_1"]["in_perch"]
    assert chosen["kerala_2024-02-02_6"]["in_perch"]


def test_window_labels_separates_annotated_edge_and_unannotated_windows():
    boxes = [[1.0, 2.0, 1000, 3000, "Frog alpha"]]
    other = [[9.0, 10.0, 1000, 3000, "Other bird"]]
    labels = window_labels(boxes, other, 6)
    # 0-4: annotated; 4-8: adjacent (<4s from 2.0 and 9.0) -> edge; 8-12: other -> edge;
    # 12-16: adjacent (<4s from 10.0) -> edge; 16-20 & 20-24: >=4s clear -> unannotated
    assert labels == ["annotated", "edge", "edge", "edge", "unannotated", "unannotated"]
    # High-rate recorders can carry boxes above 24 kHz; timing clips upper frequency cleanly.
    ultra = [1.0, 2.0, 1.0, 44000.0, "Raorchestes luteolus"]
    assert valid_box(ultra, 10.0)
    assert timing_boxes([ultra], 10.0) == [[1.0, 2.0, 1.0, 12000.0, "Raorchestes luteolus"]]


def test_validation_folds_keep_source_recordings_and_site_days_together():
    rows = [
        {"source": "ESC-50", "group_id": f"source-{i}", "path": f"clip-{i}-{j}.wav"}
        for i in range(6)
        for j in range(2)
    ]
    rows.extend(
        {"source": "Western Ghats", "path": f"WGH_0003_001_20181128_{time}.flac"}
        for time in ("071000", "072000")
    )
    held_out = {}
    for fold, (train, test) in enumerate(validation_folds(rows)):
        assert set(train).isdisjoint(test)
        for i in test:
            assert i not in held_out
            held_out[i] = fold
    assert len(held_out) == len(rows)
    assert all(held_out[i] == held_out[i + 1] for i in range(0, len(rows), 2))


def test_unlocated_prior_frog_recording_cannot_verify_a_new_site():
    records = {"a": {"cohort": "new", "site": 0}, "b": {"cohort": "paired_prior"}}
    metadata = [
        {
            "media_file_name": f"01_{key}",
            "latitude": lat,
            "longitude": "77",
            "recording_date": "2025-06-01",
        }
        for key, lat in [("a", "12"), ("b", "NA")]
    ]
    verify_sites(records, metadata)
    assert records["a"]["gps_verified"]
    assert not records["b"]["gps_verified"]
    assert records["b"]["date"] == "2025-06-01"
    metadata[1]["latitude"] = "12.00001"
    with pytest.raises(ValueError, match="Repeated GPS"):
        verify_sites(records, metadata)
    metadata[0]["latitude"] = "NA"
    with pytest.raises(ValueError, match="Missing GPS"):
        verify_sites(records, metadata)
