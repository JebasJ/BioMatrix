"""Synthetic checks for external audio ingestion and group-held-out training."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.collect_focal_audio import candidate, select
from scripts.collect_india_audio import key
from src.audio_expansion import authors, partition
from src.audio_transfer import Samples, fit_stack, group_folds, summarize, training_features


def test_external_identity_and_license():
    assert key("state/00091_kerala_20250625_abcd.wav") == key("00023_kerala_20250625_abcd")
    item = {
        "species": "Luscinia brunnea",
        "scientificName": "Larvivora brunnea Hodgson",
        "recordedBy": "A",
        "eventDate": "2024-01-01",
        "key": 1,
        "datasetKey": "source",
        "media": [
            {
                "type": "Sound",
                "identifier": "https://xeno-canto.org/sounds/example.mp3",
                "license": "https://creativecommons.org/licenses/by/4.0/",
            }
        ],
    }
    name = "Larvivora brunnea"
    good = candidate(item, name, name)
    assert good["species"] == name
    assert select([[good, good]]) == [good]
    assert candidate(item, "other", "other") is None
    item["media"][0]["license"] = "https://creativecommons.org/licenses/by-nd/4.0/"
    assert candidate(item, name, name) is None


def test_split_reserves_all_author_collaborations():
    india = [
        {"id": "h", "recordist": "A; B", "split": "holdout"},
        {"id": "t", "recordist": " b ", "split": "train"},
        {"id": "q", "recordist": "Former", "split": "holdout"},
    ]
    focal = [
        {"id": str(i), "species": "Example", "recordist": s}
        for i, s in enumerate(["X", "Y", "Z", "W", "A"])
    ]
    assignment = partition(india, focal, {"former"})
    assert assignment["t"] == assignment["q"] == assignment["4"] == "excluded"
    assert assignment["h"] == "holdout"
    by_split = {
        k: {a for r in india + focal if assignment[r["id"]] == k for a in authors(r)}
        for k in ("train", "holdout")
    }
    assert by_split["train"] and not by_split["train"] & by_split["holdout"]
    assert assignment == partition(india, focal, {"former"})


def sample(n):
    rng = np.random.default_rng(7)
    rows = [
        {"group": f"site-{i // 4}", "kind": "known", "recording": f"file-{i // 2}"}
        for i in range(n)
    ]
    return Samples(
        rows,
        rng.random((n, 8)),
        rng.random((n, 2)),
        rng.random((n, 2)),
        np.eye(2, dtype=bool)[np.arange(n) % 2],
    )


def test_weak_supervision_one_vote_and_file_level_hit():
    data = sample(4)
    for r in data.rows:
        r["kind"] = "weak"
    data.y[1] = data.y[0]
    data.y[2] = data.y[3]
    assert len(training_features(data)["focal"][0]) == 2
    scores = np.array([[0.1, 0.2], [0.9, 0.3], [0.1, 0.4], [0.6, 0.7]])
    result = summarize(data, scores, None, scores)
    assert result["count"] == result["correct"] == 2
    data.y[0] = data.y[3]
    with pytest.raises(ValueError, match="mismatch"):
        training_features(data)


def test_oof_predictions_exclude_the_whole_site():
    data = sample(40)
    groups = np.array([r["group"] for r in data.rows])
    for train, held in group_folds(groups):
        assert not set(groups[train]) & set(groups[held])
    _, features, folds = fit_stack(data, {})
    altered = deepcopy(data)
    altered.y[folds == 0] = ~altered.y[folds == 0]
    _, new, _ = fit_stack(altered, {})
    np.testing.assert_array_equal(features[folds == 0], new[folds == 0])


def test_duplicate_audio_detected_across_file_formats(tmp_path):
    import soundfile as sf

    from src.audio_expansion import pcm_digest

    wave = np.random.default_rng(1).integers(-12000, 12000, 100000, dtype=np.int16)
    wav, flac = tmp_path / "test.wav", tmp_path / "test.flac"
    for path in (wav, flac):
        sf.write(path, wave, 32000)
    assert pcm_digest(wav) == pcm_digest(flac)


def test_archive_chunk_fetcher_reassembles_ranges(monkeypatch):
    import io

    from scripts.collect_india_audio import ChunkFetcher, PartialBuffer, RemoteFetcher

    source = b"a" * 4194304 + b"abcdef"

    def mocked(self, span, stream=False):
        start, end = span
        return PartialBuffer(io.BytesIO(source[start : end + 1]), start, end - start + 1, stream)

    monkeypatch.setattr(RemoteFetcher, "fetch", mocked)
    result = ChunkFetcher("local").fetch((1, len(source) - 1))
    assert result.tell() == 1
    assert result.read() == source[1:]


@pytest.mark.parametrize("variant", ["expanded", "screened"])
def test_expanded_uses_default_gate_and_saved_ranking(variant):
    import json

    import joblib

    from src.audio_expansion import EXPERIMENT
    from src.audio_transfer import inputs, predict
    from src.batch import offline
    from src.config import ROOT
    from src.features import decode_audio
    from src.inference import WildlifeModels

    folder = EXPERIMENT if variant == "expanded" else EXPERIMENT.parent / "perch"
    if not (folder / "heads.joblib").exists():
        pytest.skip("Requires local experimental heads and audio")
    rows = list(map(json.loads, (EXPERIMENT / "manifest.jsonl").read_text().splitlines()))
    heads = joblib.load(folder / "heads.joblib")
    model_key = heads["selected"] if variant == "expanded" else "bird"
    cache = inputs(rows, heads["classes"], EXPERIMENT / "features.npz")
    index = next(i for i, r in enumerate(rows) if r["split"] == "holdout" and r["kind"] == "known")
    row = rows[index]
    expected = predict(cache.subset([index]), heads["models"][model_key])[0]
    with offline():
        wave = decode_audio(ROOT / row["path"], sample_rate_target=32000, local_only=True)
        start = round(row["offset"] * 32000)
        clip = wave[start : start + 128000]
        default = WildlifeModels()
        live = WildlifeModels(audio_variant=variant)
        # First and subsequent TorchScript calls can use different GPU kernels.
        for model in (default, live):
            model.birdnet.encode([clip], 32000, return_context=True)
        old = default.analyze_audio(clip)
        current = live.analyze_audio(clip)
        prior, embeddings, context = live.birdnet.encode([clip], 32000, return_context=True)
        one = cache.subset([index])
        one.prior, one.x, one.context = prior, embeddings, context
        direct = predict(one, heads["models"][model_key])[0]
    assert old.classification == current.classification
    assert old.novelty_score == pytest.approx(current.novelty_score, abs=1e-5)
    assert old.noise_score == pytest.approx(current.noise_score, abs=1e-5)
    assert current.confidence == pytest.approx(float(direct.max()), abs=1e-6)
    # Cached batches of 12 and single-clip BirdNET inference differ slightly on GPU.
    np.testing.assert_allclose(direct, expected, atol=1e-3)
    assert current.candidates[0].species == heads["classes"][expected.argmax()]
    assert current.segments[0].candidates[0].species == current.candidates[0].species
