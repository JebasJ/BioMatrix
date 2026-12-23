"""Test cross-session, label-free retrieval and end-to-end offline review."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.batch import offline
from src.call_scan import recurring_windows, unique_recordings
from src.call_search import WIDTH, Recording
from src.discover_calls import scan_records
from src.evaluate_call_scan import rank_active


def track(key, group, values):
    return Recording(
        key,
        group,
        None,
        0,
        np.array(values, float),
        [f"{key}-{i}".encode() for i in range(len(values))],
    )


def test_distinctive_recurrence_beats_common_background():
    q = track("q", "a", [[1, 0], [0, 1]])
    tracks = [q, track("match", "b", [[1, 0], [0, 1]])]
    tracks += [track(i, str(i), [[1, 0]]) for i in range(5)]
    assert recurring_windows(tracks)["q"] == 1
    assert recurring_windows(tracks[::-1])["q"] == 1
    q.eligible = np.array([True, False])
    assert recurring_windows(tracks)["q"] == 0
    assert recurring_windows(tracks, mask_noise=False)["q"] == 1
    q.eligible = np.array([False, False])
    assert "q" not in recurring_windows(tracks)
    q.eligible = np.array([True])
    with pytest.raises(ValueError, match="noise mask"):
        recurring_windows(tracks)


def test_session_exclusion_and_copy_detection():
    q = track(0, "site", [[0, 1]])
    other = track(1, "site", [[1, 0]])
    assert not recurring_windows([q, other])
    copy = track("copy", None, [[1, 0], [0, 1]])
    copy.fingerprints[1] = q.fingerprints[0]
    assert unique_recordings([q, copy])[1] == {"copy": 0}
    other.path = q.path = "file"
    assert unique_recordings([q, other])[1] == {1: 0}
    with pytest.raises(ValueError, match="Duplicate track ID"):
        unique_recordings([q, q])


def test_filtered_queries_and_matches_count_as_misses():
    truth = ~np.eye(3, dtype=bool)
    hits, ap = rank_active(np.ones((3, 3)), truth, truth, np.array([True, False, True]))
    assert hits == {1: 2, 5: 2}
    assert ap.tolist() == [0.5, 0, 0.5]


def test_timestamp_scoring_keeps_untimed_distractors_and_queries():
    truth = ~np.eye(3, dtype=bool)
    sim = np.array([[1, 0.9, 0.8], [0.9, 1, 0.9], [0.8, 0.9, 1]])
    hits, ap = rank_active(
        sim, truth, truth, np.ones(3, bool), annotated=np.array([True, False, True])
    )
    assert hits == {1: 0, 5: 2}
    assert ap.tolist() == [0.25, 0, 0.25]


class Encoder:
    def encode(self, clips, sample_rate, return_context):
        assert sample_rate == 32000 and return_context
        return None, clips[:, :2], np.ones((len(clips), 2))


class Background:
    def predict_proba(self, x):
        assert x.shape[1] == 4
        noise = (x[:, 0] < 0).astype(float)
        return np.column_stack((1 - noise, noise))


def test_offline_scan_timestamps_errors_and_copies(tmp_path):
    model = SimpleNamespace(
        birdnet=Encoder(),
        transfer={
            "noise_classifier": Background(),
            "use_global_context": True,
            "calibration": {"noise_threshold": 0.95},
        },
    )
    lines = ["invalid"]
    for i, (name, levels, group) in enumerate(
        [
            ("q", [-0.1, 0.1], "q"),
            ("a", [0.2], "site"),
            ("b", [0.3], "site"),
            ("copy", [0.1], "remote"),
            ("quiet", [0.0], "c"),
            ("noise", [-0.2], "d"),
        ]
    ):
        path = tmp_path / f"{name}.wav"
        sf.write(path, np.repeat(levels, WIDTH), 32000)
        lines.append(
            json.dumps(
                {
                    "id": name,
                    "audio_path": str(path),
                    "session_id": group,
                    "labels": [f"ignored{i}"],
                }
            )
        )
    with offline():
        report = scan_records(lines, model)
        assert scan_records(lines, model) == report
        shared = scan_records(lines, model, shared=True)
        assert shared["method"] == "shared_neighbors_scan" and not shared["groups"]
        assert shared["observations"] == report["observations"]
        assert shared["reciprocal_neighbors"] == report["reciprocal_neighbors"]
        assert scan_records(lines[1:2], model)["selected_recordings"] == 0
    assert "ignored" not in json.dumps(report)
    assert report["selected_recordings"] == 3
    bad, q, a, b, copy, silent, noise = report["observations"]
    assert "error" in bad and "skipped" in silent and "skipped" in noise
    assert copy["duplicate_of"] == "q"
    assert q["start_s"] == 4 and len(q["matches"]) == 1
    for item in [a, b]:
        assert [r["id"] for r in item["matches"]] == ["q"]
        assert item["matches"][0]["start_s"] == 4


class PerchStub:
    def encode(self, clips):
        # Always agree on an acoustic match, including in background clips.
        return None, np.tile([0.0, 3.0, 4.0], (len(clips), 1)), None


def test_combined_cosine_is_average_and_preserves_original_track():
    from src.call_scan import scan_features

    bird = track("q", "site", [[1, 0], [0, 1]])
    bird.eligible = np.array([False, True])
    other = np.array([[0, 0, 1], [0, 0, 1]], dtype=float)
    combined = scan_features(bird, other, "combined")
    assert combined.vectors.shape == (2, 5)
    assert combined.vectors[0] @ combined.vectors[1] == pytest.approx(0.5)
    assert combined.eligible is bird.eligible and combined.fingerprints == bird.fingerprints
    assert scan_features(bird, None, "birdnet") is bird
    np.testing.assert_array_equal(bird.vectors, np.eye(2))
    for bad in (None, other[:1], other * np.nan):
        with pytest.raises(ValueError):
            scan_features(bird, bad, "combined")


def test_perch_checks_all_window_hashes_and_matches_padding():
    from src.call_scan import perch_vectors
    from src.call_search import index_recording

    waveform = np.ones(WIDTH * 8 + 7, dtype=np.float32)
    bird = index_recording(
        Encoder(),
        waveform,
        id="q",
        noise_bundle={
            "noise_classifier": Background(),
            "use_global_context": True,
            "calibration": {"noise_threshold": 0.95},
        },
    )
    values = perch_vectors(PerchStub(), waveform, bird)
    np.testing.assert_allclose(values, np.tile([0, 0.6, 0.8], (9, 1)))
    waveform[-1] = -1
    with pytest.raises(ValueError, match="differs"):
        perch_vectors(PerchStub(), waveform, bird)
    waveform[-1] = 1
    invalid = SimpleNamespace(encode=lambda clips: (None, np.ones((1, 2)), None))
    with pytest.raises(ValueError, match="Invalid Perch"):
        perch_vectors(invalid, waveform, bird)


@pytest.mark.parametrize("name", ["perch", "combined"])
def test_extra_scan_features_cannot_override_birdnet_noise_or_session_filter(name, tmp_path):
    model = SimpleNamespace(
        birdnet=Encoder(),
        transfer={
            "noise_classifier": Background(),
            "use_global_context": True,
            "calibration": {"noise_threshold": 0.95},
        },
    )
    lines = []
    for i, (levels, group) in enumerate(
        [([-0.1, 0.3], "a"), ([0.4], "a"), ([0.5], "b"), ([-0.2], "c"), ([0.5], "d")]
    ):
        path = tmp_path / f"{i}.wav"
        sf.write(path, np.repeat(levels, WIDTH), 32000)
        lines.append(
            json.dumps(
                {"id": i, "audio_path": str(path), "session_id": group, "labels": ["ignored"]}
            )
        )
    with offline():
        report = scan_records(lines, model, representation=name, perch=PerchStub(), shared=True)
    assert report["representation"] == name
    assert "ignored" not in json.dumps(report)
    assert report["selected_recordings"] == 3
    a, _, _, noise, duplicate = report["observations"]
    assert a["start_s"] == 4 and [m["id"] for m in a["matches"]] == [2]
    assert "skipped" in noise and duplicate["duplicate_of"] == 2


def test_compare_keeps_abstentions_and_ignores_times_during_selection():
    from src.evaluate_call_scan import compare_encoders, score_methods

    tracks = [track(i, str(i), [[1, 0]]) for i in range(4)]
    labels = {0: "a", 1: "a", 2: "a", 3: None}
    extra = {t.id: np.array([[1, 0]]) for t in tracks}
    tracks[1].eligible = np.array([False])
    first = compare_encoders(tracks, labels, extra, {0: {0}, 2: {0}})
    changed = compare_encoders(tracks, labels, extra, {0: {1}, 2: {0}})
    assert first["queries"] == 3
    for method in ("birdnet", "perch", "combined", "birdnet_then_combined", "birdnet_then_perch"):
        result = first[method]
        assert result["top1"] == changed[method]["top1"] == 2
        assert result["selected"] == 3 and result["controls_retained"] == 1
        assert result["both_timed_top1"] == 2 and changed[method]["both_timed_top1"] == 0
        assert result["pairs"]["possible"] == result["shared_pairs"]["possible"] == 3
    with pytest.raises(ValueError, match="gallery"):
        score_methods({"first": (tracks, {}), "second": (tracks[::-1], {})}, labels, {})


def test_encoder_option_requires_field_scan(monkeypatch):
    from src.discover_calls import main

    monkeypatch.setattr(
        "sys.argv", ["prog", "--input", "in", "--output", "out", "--scan-encoder", "combined"]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
