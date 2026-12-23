"""Field benchmark rules without datasets, network access or model downloads."""

import hashlib

import numpy as np
import pytest
import soundfile as sf

from scripts import collect_india_b as india
from src.audio_expansion import pcm_digest
from src.field_audio import (
    check_audio,
    check_partitions,
    summary,
    timed_references,
    validate_plan,
)

CLASSES = {"Local one", "Local two"}


def kinds(boxes):
    return {r["start"]: r["kind"] for r in timed_references(boxes, CLASSES)}


def test_mixed_window_requires_short_local_and_unfamiliar_events():
    result = kinds([[1, 2, 0, 1, "Local one"], [2, 3, 0, 1, "Other"]])
    assert result[0] == "mixed"
    assert set(result.values()) == {"mixed", "empty"}


def test_long_boxes_veto_pure_known_and_unfamiliar_windows():
    long_local = [[0, 12, 0, 1, "Local one"], [5, 6, 0, 1, "Other"]]
    long_other = [[0, 12, 0, 1, "Other"], [5, 6, 0, 1, "Local two"]]
    assert kinds(long_local)[4] == "excluded"
    assert kinds(long_other)[4] == "excluded"
    # The long box itself is never a scored event.
    assert kinds(long_local)[8] == "excluded"


def test_known_and_unfamiliar_windows_use_event_midpoints():
    result = kinds([[3.6, 7.5, 0, 1, "Local one"], [9, 10, 0, 1, "Other"]])
    assert result[4] == "known"
    assert result[8] == "unfamiliar"
    # The local box overlaps window 0 but its midpoint falls later.
    assert result[0] == "excluded"
    assert result[56] == "empty"


def test_environmental_noise_windows_count_known_decisions_as_wrong():
    items = [
        {"decision": "known", "candidates": ["Local one"], "first_hit": False, "retained": False},
        {"decision": "known", "candidates": [], "first_hit": False, "retained": False},
        {"decision": "noise", "candidates": [], "first_hit": False, "retained": False},
        {"decision": "unknown", "candidates": ["Local two"], "first_hit": False, "retained": False},
    ]
    result = summary(items)
    assert result["wrong_known"] == 1
    assert result["known_without_species"] == 1
    assert result["correct_known"] == 0
    assert result["decisions"] == {"known": 2, "noise": 1, "unknown": 1}


def test_missing_modality_inventory_and_changed_partition_are_rejected():
    plan = {"a": {"split": "holdout", "state": "madhyaPradesh"}}
    with pytest.raises(ValueError):
        validate_plan(plan, {})
    with pytest.raises(ValueError):
        validate_plan(plan, {"a": {"split": "development", "state": "madhyaPradesh"}})
    validate_plan(plan, {"a": {**plan["a"], "sha256": "x"}})


def test_duplicate_waveforms_are_marked_or_rejected(tmp_path):
    tone = np.sin(np.linspace(0, 200, 16000)).astype(np.float32) * 0.1
    records = {}
    for name, wave in (("a", tone), ("b", tone * 0.5)):
        sf.write(tmp_path / name, wave, 16000, format="WAV")
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        records[name] = {"id": name, "sha256": digest}
    prior = {pcm_digest(tmp_path / "a")}
    checks = check_audio(tmp_path, records, prior, set())
    assert checks["a"]["repeated_prior"] and not checks["b"]["repeated_prior"]
    # The same waveform under a second name is a duplicate within the new files.
    (tmp_path / "c").write_bytes((tmp_path / "a").read_bytes())
    records["c"] = {**records["a"], "id": "c"}
    with pytest.raises(ValueError, match="Repeated audio"):
        check_audio(tmp_path, records, set(), set())


def test_only_single_label_development_files_can_train():
    base = {"local": True, "labels": ["Local one"], "all_labels": ["Local one"]}
    records = {
        "k": {**base, "state": "kerala", "split": india.SPLITS["kerala"]},
        "m": {**base, "state": "kerala", "split": "development", "all_labels": ["A", "B"]},
        "h": {**base, "state": "madhyaPradesh", "split": india.SPLITS["madhyaPradesh"]},
    }
    assert [r["state"] for r in check_partitions(records)] == ["kerala"]
    records["h"]["split"] = "development"
    with pytest.raises(ValueError):
        check_partitions(records)
