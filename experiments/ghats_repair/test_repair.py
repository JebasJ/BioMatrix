"""Offline checks for the local pairing experiment. No weights required."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.ghats_repair.collect import MEDIA, OUT, eligible
from experiments.ghats_repair.evaluate import counts, masks, select
from experiments.ghats_repair.predict import review
from experiments.ghats_repair.recognition import reference_review
from experiments.ghats_repair.repair import disposition, overlay
from experiments.ghats_repair.train import FIT, TRAIN, training_filter, training_rows
from src.config import ROOT

NAME = "WGH_0001_023_20200507_150000.flac"
ALT = "tamilNadu_20200507_example"


def test_protected_session_or_timestamp():
    assert not eligible(NAME, {NAME}, set())
    assert not eligible(NAME, set(), {NAME.replace("_023_", "_039_")})
    assert not eligible(NAME, set(), {NAME.replace("150000", "170000")})
    assert eligible(NAME, set(), {NAME.replace("20200507", "20200508")})


def test_alignment_boundary_and_uncertainty():
    assert disposition(0.95, 1) == "retain"
    assert disposition(0.94, 0.95) == "replace"
    assert disposition(0.94, 0.94) == disposition(None, None) == "unresolved"
    for invalid in (-1, np.nan, np.inf, 1.001):
        with pytest.raises(ValueError):
            disposition(0.98, invalid)


def pair(folder):
    path = folder / NAME
    row = {
        "split": "test",
        "kind": "known",
        "id": "one",
        "offset": 1.5,
        "labels": ["A"],
        "path": str(path.relative_to(ROOT)),
    }
    timing = {NAME: {"type_a": ALT, "western_rank": 0.55, "type_a_rank": 0.99}}
    return row, {path: folder / ALT}, timing


def test_overlay_is_path_only_and_does_not_drop_unresolved_rows():
    row, pairs, timing = pair(MEDIA)
    other = dict(row, id="two", kind="unknown", labels=["A", "B"], offset=6)
    rows = [row, other]
    proposed, changes = overlay(rows, pairs, timing)
    assert len(changes) == 1
    assert proposed == [dict(r, path=str((MEDIA / ALT).relative_to(ROOT))) for r in rows]
    timing[NAME]["type_a_rank"] = 0.94
    assert overlay(rows, pairs, timing) == (rows, {})
    with pytest.raises(ValueError, match="evaluation"):
        overlay([dict(row, split="train")], pairs, timing)
    timing[NAME]["type_a"] = "unrelated"
    with pytest.raises(ValueError, match="different file"):
        overlay(rows, pairs, timing)


def test_training_requires_disjoint_manifest_and_tracks_actual_source():
    row, pairs, timing = pair(TRAIN / "media")
    info = {
        "split": "train",
        "western": NAME,
        "western_url": "w",
        "western_license": "CC BY",
        "source": "a",
        "license": "CC BY-NC",
    }
    rows = [row, dict(row, kind="unknown")]
    raw, fixed = training_rows(rows, pairs, timing, set(), {ALT: info})
    assert len(raw) == len(fixed) == 1
    assert raw[0]["id"] == fixed[0]["id"] == row["id"]
    assert raw[0]["source_url"] == "w" and fixed[0]["source_url"] == "a"
    assert fixed[0]["license"] == "CC BY-NC"
    assert Path(fixed[0]["path"]).name == ALT
    with pytest.raises(ValueError, match="protected"):
        training_rows(rows, pairs, timing, {NAME}, {ALT: info})
    with pytest.raises(ValueError, match="verified"):
        training_rows(rows, pairs, timing, set(), {ALT: dict(info, split="paired_check_only")})
    held, p, t = pair(MEDIA)
    with pytest.raises(ValueError, match="protected"):
        training_rows([held], p, t, set(), {ALT: info})


def test_training_filter_rejects_held_and_unreliable_windows():
    row = {"split": "train", "source": "Western Ghats", "kind": "known", "path": NAME}
    audit = {"cutoff": 0.95, "files": {NAME: {"alignment_percentile": 0.95}}}
    assert training_filter([row, row], ["excluded", "train"], audit) == [1]
    audit["files"][NAME]["alignment_percentile"] = 0.91
    assert training_filter([row], ["train"], audit) == []
    with pytest.raises(ValueError, match="held-out"):
        training_filter([dict(row, split="test")], ["train"], audit)
    with pytest.raises(ValueError, match="validation"):
        select([dict(row, split="test")], [], {}, None)


def test_policy_protects_clear_calls_and_never_rescues_noise():
    ev = {
        "base": np.array(["known", "ambiguous", "noise", "known", "unknown"]),
        "scores": np.array([[0.9, 0.5], [0.18, 0.17], [0.7, 0.2], [0.5, 0.2], [0.8, 0.1]]),
        "prior": np.array([[0.8, 0.2], [0.1, 0.19], [0.7, 0.2], [0.1, 0.09], [0.8, 0.1]]),
        "context": np.full((5, 4), 0.05),
    }
    votes = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    scores, status = reference_review(ev, votes)
    np.testing.assert_array_equal(scores[0], ev["scores"][0])
    assert scores[1].argmax() == 1
    np.testing.assert_allclose(scores.max(1), ev["scores"].max(1))
    assert status.tolist() == ["ambiguous", "ambiguous", "noise", "ambiguous", "known"]
    assert ev["base"][0] == "known"
    votes[0, 0] = np.nan
    with pytest.raises(ValueError, match="evidence"):
        reference_review(ev, votes)


def test_raw_rank_and_confirmed_species_are_distinct():
    classes = ["A", "B"]
    rows = [{"kind": k, "labels": ["A"]} for k in ["known", "known", "unknown", "noise"]]
    scores = np.array([[0.01, 0.0], [0.8, 0.2], [0.6, 0.4], [0.8, 0.2]])
    status = np.array(["known", "ambiguous", "known", "noise"])
    summary = counts(masks(rows, classes, scores, status))
    assert (summary["top1"], summary["visible_top1"], summary["correct"]) == (2, 1, 0)
    assert (summary["wrong"], summary["false_known"]) == (2, 1)
    for i in [0, 1, 3]:
        assert review(scores[i], status[i], classes)["identified"] is None
    assert not review(scores[3], "noise", classes)["candidates"]
    assert review(scores[2], "known", classes)["identified"] == "A"


@pytest.mark.skipif(not (OUT / "results.json").exists(), reason="Requires local audit output")
def test_local_reports_reconcile_and_preserve_unchanged_predictions():
    result = json.loads((OUT / "results.json").read_text())
    for name in ("original", "fresh_pairs"):
        cohort = result[name]
        rows = [json.loads(s) for s in (OUT / f"{name}_windows.jsonl").read_text().splitlines()]
        assert len(rows) == len({r["id"] for r in rows}) == cohort["windows"]
        assert sum(r["original"] != r["proposed"] for r in rows) == cohort["windows_replaced"]
        for row in rows:
            if row["proposed"] == row["original"]:
                assert row["results"]["overlay"] == row["results"]["western"]
        for source, methods in cohort["scores"].items():
            for method, scores in methods.items():
                predictions = [r["results"][source][method] for r in rows]
                assert scores["accepted"] == scores["correct"] + scores["wrong"]
                assert scores["top1"] == sum(
                    r["kind"] == "known" and p[0] in r["labels"]
                    for r, p in zip(rows, predictions, strict=True)
                )


@pytest.mark.skipif(not (FIT / "validation.json").exists(), reason="Requires local training output")
def test_blocked_pair_and_previous_audit_excluded():
    from scripts.collect_paired_audio import OUT as prior

    blocked = {f for r in json.loads((TRAIN / "duplicates.json").read_text()) for f in r["files"]}
    blocked.update(
        r["western_ghats"] for r in json.loads((prior / "plan.json").read_text()).values()
    )
    selected = json.loads((FIT / "trusted_training_ids.json").read_text())
    additions = json.loads((FIT / "paired_manifest.json").read_text())
    selected.extend(r["id"] for r in additions)
    assert all(r["split"] == "train" and r["kind"] == "known" for r in additions)
    assert not any(f in name for name in selected for f in blocked)
