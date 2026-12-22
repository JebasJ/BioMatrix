"""Offline controls for the Perch comparison and recording-level leakage checks."""

import json

import numpy as np
import pytest
import soundfile as sf

from scripts.collect_perch import DESTINATION, FILES, fetch, verify
from src.acoustic import window_batches
from src.audio_integrity import quarantine, scan
from src.audio_transfer import Samples
from src.batch import offline
from src.benchmark_encoders import Pair, choose_margin, gate_metrics, rescue
from src.perch import OUT, PerchEncoder, fingerprint, label_indices, prepare_clips
from src.train_calls import load_inputs


def test_perch_center_padding_and_independent_normalization():
    clip = np.linspace(-0.1, 0.2, 128000, dtype=np.float32)
    original = clip.copy()
    result = prepare_clips([clip, np.zeros_like(clip)])
    assert result.shape == (2, 160000)
    assert result.dtype == np.float32
    assert not result[1].any()
    assert not result[:, :16000].any() and not result[:, -16000:].any()
    assert abs(result[0].mean()) < 1e-6
    assert result[0].max() == pytest.approx(0.25)
    np.testing.assert_array_equal(clip, original)
    with pytest.raises(ValueError):
        prepare_clips([clip[:3000]])
    clip[0] = np.nan
    with pytest.raises(ValueError):
        prepare_clips([clip])


def test_perch_taxonomy_fails_closed():
    labels = ["rain", "Acritillas indica", "Ducula badia"]
    assert label_indices(["Ducula badia", "Iole indica"], labels).tolist() == [2, 1]
    for names in [["unknown"], ["Acritillas indica", "Iole indica"]]:
        with pytest.raises(ValueError):
            label_indices(names, labels)


def test_corrupt_download_never_reused(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_bytes(b"x" * FILES[path.name][0])
    with offline(), pytest.raises(ValueError):
        fetch(path)
    path.write_bytes(b"y")
    with pytest.raises(ValueError):
        verify(path)


def test_cache_binds_order_offsets_paths_and_taxonomy():
    rows = [{"id": n, "path": n + ".flac", "offset": 2} for n in "ab"]
    expected = fingerprint(rows, ["x", "y"])
    assert fingerprint(rows[::-1], ["x", "y"]) != expected
    assert fingerprint(rows, ["y", "x"]) != expected
    for key, value in (("path", "new.wav"), ("offset", 3)):
        assert fingerprint([dict(rows[0], **{key: value}), rows[1]], ["x", "y"]) != expected


def test_near_duplicate_audio_quarantined_with_different_site_and_file_hash(tmp_path):
    rng = np.random.default_rng(8)
    signal = rng.integers(-7000, 7000, 150000, dtype=np.int16)
    wav = tmp_path / "site1.wav"
    flac = tmp_path / "site2.flac"
    sf.write(wav, signal, 32000)
    sf.write(flac, signal + rng.integers(-2, 3, len(signal), dtype=np.int16), 32000)
    # Similar sampled blocks, different audio between them. Require full verification.
    other = signal.copy()
    other[8000:24000] *= -1
    sf.write(tmp_path / "third.wav", other, 32000)
    pairs = scan(tmp_path.iterdir())
    assert len(pairs) == 1
    assert pairs[0]["files"] == [wav.name, flac.name]
    assert pairs[0]["max_abs_difference"] == pytest.approx(2 / 32768)
    rows = [{"path": name} for name in ["site1.wav", "site2.flac", "site2.flac", "third.wav"]]
    split = np.array(["train", "test", "validation", "train"])
    assert quarantine(rows, split, set(pairs[0]["files"])).tolist() == [
        "excluded",
        "test",
        "validation",
        "train",
    ]
    assert split[0] == "train"


def test_agreement_gate_preserves_noise_and_abstains_on_validation_regression():
    kinds = ["known", "unknown", "noise", "known"]
    rows = [{"kind": k} for k in kinds]
    y = np.array([[True, False]] * 4)
    values = np.array([[0.99, 0.01]] * 4)
    bird = Samples(rows, values, values, np.full((4, 1), 0.01), y)
    perch = Samples(rows, values, values.copy(), np.zeros((4, 1)), y)
    data = Pair(bird, perch)
    base = np.array(["unknown", "unknown", "noise", "known"])
    margin, trials = choose_margin(data, values, base)
    assert margin is None and trials["4"]["false_known"] == 1
    np.testing.assert_array_equal(rescue(data, values, base, margin), base)
    perch.prior[1] = [0.01, 0.99]
    margin, _ = choose_margin(data, values, base)
    result = rescue(data, values, base, margin)
    assert result.tolist() == ["known", "unknown", "noise", "known"]
    assert gate_metrics(data, values, result)["correct_accepted"] == 2
    perch.context[0, 0] = 15
    assert rescue(data, values, base, margin)[0] == "unknown"


def test_site_scores_and_duplicate_quarantine():
    if not (OUT / "site_scores.npz").exists():
        pytest.skip("Needs local encoder comparison")
    report = json.loads((OUT / "integrity.json").read_text())
    blocked = {f for pair in report["pairs"] for f in pair["files"]}
    rows, _ = load_inputs()
    with np.load(OUT / "site_scores.npz") as saved:
        folds, sites, ids = saved["folds"], saved["sites"], saved["ids"].tolist()
        assert len(ids) == len(set(ids)) and len(set(folds)) == 5
        assert all(len(set(folds[sites == site])) == 1 for site in set(sites))
        assert saved["bird_expanded"].shape == saved["perch_expanded"].shape
        assert not set(ids).intersection(
            r["id"] for r in rows if r["split"] != "train" or r["path"].split("/")[-1] in blocked
        )


def test_live_perch_matches_cached_validation_rankings():
    if not (OUT / "original.npz").exists() or not (DESTINATION / "perch_v2.onnx").exists():
        pytest.skip("Needs local Perch model and cached validation audio")
    pytest.importorskip("onnxruntime")
    with offline():
        rows, classes = load_inputs()
        subset = [i for i, r in enumerate(rows) if r["split"] == "validation"][::20][:12]
        ids, clips = next(window_batches(rows, indices=subset))
        prior, x, context = PerchEncoder(classes).encode(clips)
        with np.load(OUT / "original.npz") as saved:
            assert saved["ids"][ids].tolist() == [rows[i]["id"] for i in ids]
            np.testing.assert_array_equal(prior.argmax(1), saved["prior"][ids].argmax(1))
            for array, key in ((prior, "prior"), (x, "embeddings"), (context, "context")):
                np.testing.assert_allclose(array, saved[key][ids], atol=1e-4)
