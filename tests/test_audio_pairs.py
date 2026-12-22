"""A second audio release may share labels. Change only the signal under comparison."""

import json
from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from scripts.collect_paired_audio import new_session, shared_boxes, unique_match
from src import audit_audio_pairs as audit
from src.audit_timing import spectral_peaks, waveform_peaks
from src.config import ROOT


def events():
    return [[i, i + 0.5, 1000, 2000] for i in range(1, 7)]


def test_match_requires_distinct_boxes_and_shared_frequency_bounds():
    x = events()
    y = np.array(x) + [0.1, -0.1, 1, -1]
    assert shared_boxes(x, y) == 6
    assert shared_boxes(x, y + [0.001, 0, 0, 0]) == 0
    assert shared_boxes(x, y + [0, 0, 1, 0]) == 0
    assert shared_boxes(x + [x[1]], x) == shared_boxes(x, x + [x[1]]) == 5
    assert shared_boxes([], x) == 0
    invalid = [[0, 0, 100, 200], [2, 3, 300, 100], [3, 4, 100, np.inf], [239, 241, 100, 200]]
    assert shared_boxes(invalid, invalid) == 0


def test_no_pairing_when_another_source_on_that_date_also_matches():
    x = events()
    assert unique_match(x, {"a": x[:5]}) == ("a", 5)
    assert unique_match(x, {"a": x[:4]}) is None
    assert unique_match(x, {"a": x, "b": x[:1]}) is None


def test_new_pair_excludes_used_sessions_and_repeated_timestamps_across_sites():
    file = "WGH_1234_001_20200307_085000.flac"
    stamp = ("20200307", "085000.flac")
    counts = Counter([stamp])
    assert new_session(file, set(), set(), counts)
    assert not new_session(file, {("001", "20200307")}, set(), counts)
    assert not new_session(file, set(), {stamp}, counts)
    assert not new_session(file, set(), set(), Counter([stamp, stamp]))


def test_paired_rows_preserve_all_labels_offsets_and_ids_and_reject_training_rows():
    x, y = ROOT / "data/a.flac", ROOT / "data/b.flac"
    row = {"split": "test", "path": "data/a.flac", "id": "k", "labels": ["a", "b"], "offset": 2}
    out = audit.paired_rows([row], {x: y})
    assert out == [dict(row, path="data/b.flac")]
    assert row["path"] == "data/a.flac"
    for split in ("train", "validation"):
        with pytest.raises(ValueError, match="diagnostic"):
            audit.paired_rows([dict(row, split=split)], {x: y})


def test_inventory_rejects_changed_audio_and_metadata(tmp_path, monkeypatch):
    plan = {"alt": {"western_ghats": "x", "split": "audit_only"}}
    monkeypatch.setattr(audit, "OUT", tmp_path)
    monkeypatch.setattr(audit, "DURATION", 1)
    monkeypatch.setattr(audit, "selection", lambda unseen: plan)
    monkeypatch.setattr(audit, "western_paths", lambda items, unseen: {"x": tmp_path / "x"})
    for name, rate in [("x", 32000), ("alt", 48000)]:
        sf.write(tmp_path / name, np.zeros(rate), rate, format="FLAC")
    record = dict(
        plan["alt"],
        sha256=audit.sha256(tmp_path / "alt"),
        western_sha256=audit.sha256(tmp_path / "x"),
    )
    (tmp_path / "inventory.json").write_text(json.dumps({"alt": record}))
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    assert audit.checked_pairs(False) == {tmp_path / "x": tmp_path / "alt"}
    sf.write(tmp_path / "alt", np.ones(48000), 48000, format="FLAC")
    with pytest.raises(ValueError, match="Changed paired"):
        audit.checked_pairs(False)
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="selection changed"):
        audit.checked_pairs(False)


def test_waveform_and_circular_alignment_are_different_checks():
    rng = np.random.default_rng(123)
    x = rng.normal(size=4000)
    assert audit.waveform_correlation(x, 2 * x + 1) == pytest.approx(1)
    assert abs(audit.waveform_correlation(x, np.roll(x, 112))) < 0.1
    with pytest.raises(ValueError):
        audit.waveform_correlation(x, np.zeros_like(x))
    s = rng.normal(size=(20, 121))
    assert audit.peak_similarity(s, np.roll(s, 18, axis=1)) == pytest.approx(1)
    assert audit.peak_similarity(s, rng.normal(size=s.shape)) < 0.15
    with pytest.raises(ValueError):
        audit.peak_similarity(s, s[:, :-1])
    with pytest.raises(ValueError):
        audit.peak_similarity(s, np.ones_like(s))


def test_legacy_timing_unchanged_and_duplicate_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "DURATION", 1)
    x = np.random.default_rng(9).normal(0, 0.1, 32000).astype(np.float32)
    path = tmp_path / "tone.wav"
    sf.write(path, x, 32000, subtype="FLOAT")
    peaks, seconds = spectral_peaks(path, "cpu")
    assert seconds == 1
    np.testing.assert_array_equal(peaks, waveform_peaks(x, "cpu")[0])
    index = audit.waveform_index([path])
    assert audit.matching_audio(x, index) == [path.name]
    assert audit.matching_audio(x[::-1], index) == []


def test_mixed_and_unfamiliar_windows_do_not_count_as_known_hits():
    truth = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], dtype=bool)
    known = np.array([True, True, False, False])
    scores = np.array([[0.8, 0.2], [0.3, 0.7], [0.1, 0.9], [0.7, 0.3]])
    decisions = np.array(["known", "known", "known", "unknown"])
    result, hits = audit.measures(truth, known, scores, decisions, np.array(["day"] * 4), 0.5)
    assert hits.tolist() == [True, False, False, False]
    assert result["correct_accepted"] == result["wrong_known_accepted"] == 1
    assert result["false_known"] == result["flagged_unfamiliar"] == 1
    assert result["top1"] == 0.5


def test_saved_audit_accounts_for_every_pair_and_control():
    if not audit.REPORT.exists():
        pytest.skip("Optional audio pairing study required")
    report = json.loads(audit.REPORT.read_text())
    all_ids = set()
    for name in ["existing", "new_sessions"]:
        subset = report[name]
        n = subset["recordings"]
        assert len(subset["files"]) == n
        assert subset["other_type_a_comparisons"] == n * (n - 1)
        for pair in subset["files"]:
            for key in ["western", "type_a"]:
                assert pair[key] not in all_ids
                all_ids.add(pair[key])
        for key in ["western", "type_a"]:
            assert subset[key + "_strong"] == sum(
                r[key + "_rank"] >= report["threshold"] for r in subset["files"]
            )
        assert (
            len(
                {
                    (m[k]["known"], m[k]["unfamiliar"])
                    for m in subset["models"].values()
                    for k in ["western", "type_a"]
                }
            )
            == 1
        )


def test_review_excludes_held_sessions_and_quarantined_recordings():
    from src.review_audio_pairs import training_files

    items = [
        {"path": f"{i}.flac", "source": "Western Ghats", "split": "train", "kind": "known"}
        for i in range(5)
    ]
    items[1]["split"] = "test"
    items[3]["kind"] = "unknown"
    assert training_files(items, ["train", "test", "excluded", "train", "train"], {"4.flac"}) == {
        "0.flac"
    }


def test_review_uses_one_unambiguous_training_event_per_session(tmp_path):
    from src.review_audio_pairs import choose

    files = [tmp_path / f"WGH_000{i}_001_20200310_160{i}00.flac" for i in range(3)]
    pairs = {path: tmp_path / str(i) for i, path in enumerate(files)}
    western = {
        path.name: [(0, 0, 40, 200, "k"), (2, 2.5 + i / 10, 100, 200, "k")]
        for i, path in enumerate(files)
    }
    india = {other.name: [western[path.name][1][:4]] for path, other in pairs.items()}
    allowed = {path.name for path in files[:2]}
    result = choose(pairs, allowed, western, india, {"k"})
    assert result == [(files[1], pairs[files[1]], 2, 2.6, "k")]
    assert choose(pairs, allowed, western, india, {"x"}) == []
    assert choose(pairs, allowed, western, {"0": [], "1": []}, {"k"}) == []


def test_review_archive_reproducible_with_private_answer_key(tmp_path, monkeypatch):
    import csv
    import io
    import zipfile

    from src import review_audio_pairs as review

    trials = [
        (tmp_path / f"original{i}", tmp_path / f"alternative{i}", 3.0, 4.0, "refcode")
        for i in range(4)
    ]
    archive = tmp_path / "review.zip"
    key = tmp_path / "private.json"
    monkeypatch.setattr(
        review,
        "read",
        lambda path: (
            np.ones(6 * audit.RATE, dtype="float32")
            * (1 if path.name.startswith("original") else -1)
        ),
    )
    review.build(trials, archive, key)
    raw = archive.read_bytes()
    review.build(trials, archive, key)
    assert raw == archive.read_bytes()
    answer = json.loads(key.read_text())
    assert Counter(item["western_side"] for item in answer.values()) == {"A": 2, "B": 2}
    with zipfile.ZipFile(archive) as bundle:
        assert len(bundle.namelist()) == 10 and "private.json" not in bundle.namelist()
        worksheet = bundle.read("review.csv").decode()
        assert "original" not in worksheet and "refcode" not in worksheet
        rows = list(csv.DictReader(io.StringIO(worksheet)))
        assert len(rows) == 4
        for row in rows:
            assert row["start_s"] == "1.5" and row["end_s"] == "2.5"
            assert not any(row[k] for k in ("sound_A", "sound_B", "notes"))
            for side in "AB":
                x, rate = sf.read(io.BytesIO(bundle.read(f"{row['pair']}_{side}.wav")))
                assert len(x) == 4 * audit.RATE and rate == audit.RATE
                assert bool(x[0] > 0) == (side == answer[row["pair"]]["western_side"])


def test_previous_evaluation_files_exclude_training_and_seen_sessions(tmp_path):
    training_name = "WGH_0001_001_20200307_085000.flac"
    holdout_name = "WGH_1234_001_20200308_081000.flac"
    train = tmp_path / "audio_extra" / training_name
    holdout = tmp_path / "session_check" / holdout_name
    rows = [{"source": "Western Ghats", "split": "train", "path": str(train)}]
    assert audit.previous_evaluation_pairs({train: "x", holdout: "y"}, rows) == {holdout: "y"}
    conflict = tmp_path / "external_test" / "WGH_0078_001_20200307_082000.flac"
    with pytest.raises(ValueError, match="overlaps training"):
        audit.previous_evaluation_pairs({conflict: "x"}, rows)


def test_cross_rate_screen_confirms_low_frequency_copy(tmp_path, monkeypatch):
    from scipy.signal import resample_poly

    monkeypatch.setattr(audit, "DURATION", 1)
    rng = np.random.default_rng(123)
    x = rng.normal(0, 0.1, 32000).astype(np.float32)
    path = tmp_path / "source.wav"
    sf.write(path, x, 32000, subtype="FLOAT")
    # Preserve the same sound under the two separate resampling operations.
    resampled = resample_poly(resample_poly(x, 3, 2), 2, 3)
    assert audit.matching_audio(resampled, audit.waveform_index([path])) == [path.name]
