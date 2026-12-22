import json
import socket

import pytest

from src import adaption_explain, batch
from src.config import ROOT


def test_row_errors_and_same_file(tmp_path):
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not media")
    rows = [
        {},
        {"latitude": 91},
        {"longitude": -181},
        {"audio_path": str(tmp_path / "missing")},
        {"image_path": str(bad)},
        {"audio_path": str(bad)},
        {"timestamp": "bad"},
    ]
    source = tmp_path / "input"
    source.write_text(
        "bad\n" + "".join(json.dumps(dict(row, id=i)) + "\n" for i, row in enumerate(rows))
    )
    output = tmp_path / "results"
    batch.run(source, output)
    errors = list(map(json.loads, output.read_text().splitlines()))
    assert [e["id"] for e in errors] == [None, *range(len(rows))]
    assert all(e["error"]["message"] for e in errors)
    assert errors[4]["error"]["code"] == "FileNotFoundError"
    with pytest.raises(ValueError):
        batch.run(source, source)


def test_no_network():
    with batch.offline(), pytest.raises(RuntimeError, match="Network disabled"):
        socket.getaddrinfo("localhost", 80)


def test_offline_repeatability(tmp_path, monkeypatch):
    audio = "ghats:WGH_0003_001_20181128_071000.flac:0.0"
    image = ROOT / "data/WCS/images/panthera_tigris/612a612c-92d5-11e9-aba2-000d3a74c7de.jpg"
    if not image.exists() or not (ROOT / "models/birdnet_transfer.joblib").exists():
        pytest.skip("Requires local test media and classifiers")
    monkeypatch.setattr(adaption_explain, "explain", lambda *_: pytest.fail("Hosted call"))
    a = {"sample_id": audio}
    b = {"image_path": str(image)}
    rows = [a, b, {**a, **b, "latitude": 10.3, "longitude": 77.2, "timestamp": "2020-01-01"}]
    source = tmp_path / "input"
    source.write_text("".join(json.dumps(dict(r, id=i)) + "\n" for i, r in enumerate(rows)))
    output = tmp_path / "output"
    batch.run(source, output)
    first = output.read_bytes()
    batch.run(source, output)
    assert first == output.read_bytes()
    for i, line in enumerate(first.splitlines()):
        r = json.loads(line)
        assert r["id"] == i and "error" not in r
        assert {
            "classification",
            "confidence",
            "novelty_score",
            "noise_score",
            "investigation_priority",
            "conflict",
            "candidates",
            "explanation",
        } <= r.keys()
        assert [m["modality"] for m in r["modalities"]] == [
            ["audio"],
            ["image"],
            ["audio", "image"],
        ][i]


@pytest.mark.parametrize("format_name,rate", [("wav", 32000), ("flac", 32000), ("flac", 48000)])
def test_audio_seek_preserves_prefix_result(tmp_path, format_name, rate):
    import numpy as np
    import soundfile as sf

    from src.features import decode_audio

    path = tmp_path / f"test.{format_name}"
    sf.write(path, np.random.default_rng(23).normal(0, 0.1, (rate * 3, 2)), rate)
    original = decode_audio(path, 2.8, 32000)
    window = decode_audio(path, 2.8, 32000, start_seconds=1.25)
    np.testing.assert_array_equal(window, original[40000:])
    with pytest.raises(ValueError, match="empty"):
        decode_audio(path, 5, 32000, start_seconds=4)


def test_timing_workloads_are_nested_and_validation_only():
    from src.benchmark_batch import workloads

    rows = [
        {"id": f"{m}{i}", "path": f"{m}{i}.jpg", "modality": m, "split": split}
        for m in ("audio", "image")
        for split in ("validation", "test")
        for i in range(40)
    ]
    rows = [
        r if r["split"] == "validation" else {**r, "id": "private", "path": "private"} for r in rows
    ]
    cold, batches = workloads(rows, (20, 40))
    assert batches[20] == batches[40][:20]
    assert "private" not in str(batches)
    assert sum(m == "paired" for m, _ in batches[40]) == 2
    for key in ("sample_id", "image_path"):
        ids = [json.loads(line)[key] for _, line in [cold, *batches[40]] if key in json.loads(line)]
        assert len(ids) == len(set(ids))


def test_lazy_modality_loading_and_cpu_device(tmp_path):
    import numpy as np

    from src.inference import WildlifeModels

    if (
        not (ROOT / "models/birdnet_transfer.joblib").exists()
        or not (ROOT / "models/dino.joblib").exists()
    ):
        pytest.skip("Requires local model weights")

    audio_only = WildlifeModels(device="cpu")
    assert audio_only.device.type == "cpu"
    assert not audio_only._audio_loaded and not audio_only._vision_loaded
    audio_only.analyze_audio(np.zeros(32000 * 4, dtype=np.float32), 32000)
    assert audio_only._audio_loaded
    assert audio_only._audio_fallback is None
    assert not audio_only._vision_loaded

    image = ROOT / "data/WCS/images/panthera_tigris/612a612c-92d5-11e9-aba2-000d3a74c7de.jpg"
    if image.exists():
        from src.features import open_image

        vision_only = WildlifeModels(device="cpu")
        vision_only.analyze_image(open_image(image))
        assert vision_only._vision_loaded
        assert not vision_only._audio_loaded
        assert vision_only._audio_fallback is None


def test_audio_review_batch_is_local_to_one_run(tmp_path, monkeypatch, empty_occurrence_sample):
    from src import inference
    from src.schemas import ModalityEvidence

    class LocalReview:
        def analyze_audio(self, samples, sample_rate):
            assert sample_rate == 32000
            return ModalityEvidence(
                modality="audio",
                classification="unknown",
                confidence=0.2,
                novelty_score=0.99,
                noise_score=0.97,
                quality=0.9,
            )

    import numpy as np
    import soundfile as sf

    media = tmp_path / "sample.wav"
    sf.write(media, np.ones(32000, dtype=np.float32) * 0.1, 32000)
    record = json.dumps({"id": 123, "audio_path": str(media)})
    monkeypatch.setattr(inference, "get_models", lambda: pytest.fail("Unexpected global model"))
    result = batch.process(record, models=LocalReview())
    assert result["id"] == 123 and result["classification"] == "unknown"
    assert result["modalities"][0]["noise_score"] == 0.97
    assert batch.process("{}", models=LocalReview())["error"]["code"] == "ValueError"
