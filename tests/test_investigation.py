"""Decision explanations, calibration scope and offline review."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src import batch, confidence
from src.evaluate_confidence import accepted, audit, develop, metrics
from src.fusion import fuse
from src.investigation import investigate
from src.schemas import Candidate, ModalityEvidence, Segment

pytestmark = pytest.mark.usefixtures("empty_occurrence_sample")


def item(sensor="audio", name="A", score=0.87, kind="known"):
    choices = [Candidate(species=name, confidence=score, modalities=[sensor])] if name else []
    novelty = {"unknown": 0.9, "ambiguous": 0.5}.get(kind, 0.12)
    noise = 0.98 if kind == "noise" else 0.04
    segment = Segment(
        start=0,
        end=4,
        classification=kind,
        candidates=choices,
        novelty_score=novelty,
        noise_score=noise,
    )
    return ModalityEvidence(
        modality=sensor,
        classification=kind,
        candidates=choices,
        confidence=score,
        quality=0.91,
        noise_score=noise,
        novelty_score=novelty,
        segments=[segment] if sensor == "audio" else [],
    )


@pytest.fixture
def models():
    cal = {"noise_threshold": 0.95, "novelty_threshold": 0.5, "ambiguous_margin": 0.05}
    return SimpleNamespace(
        birdnet=True,
        audio_variant="baseline",
        transfer={"calibration": cal},
        vision_calibration=cal,
    )


@pytest.mark.parametrize("kind", ["known", "unknown", "ambiguous", "noise"])
def test_explaining_does_not_change_predictions(kind, models):
    evidence = [item(kind=kind, name=None if kind == "noise" else "A")]
    original = fuse(evidence)
    result, report = investigate(evidence, models=models)
    assert result == original and report["reason"] and report["next_check"]
    assert report["limitations"][0].startswith("No image")
    assert not report["single_sensor_replays"]
    assert sum(report["priority_terms"].values()) == pytest.approx(result.investigation_priority)
    signal = report["sensors"][0]
    if kind != "known":
        assert signal["calibration"] is None
    if kind == "noise":
        assert report["priority_terms"] == {"noise_floor": 0.05}
        assert "0.950" in signal["decision_evidence"]
    else:
        assert "0.450 to 0.550" in signal["decision_evidence"]


def test_gate_and_counterfactuals_follow_fusion():
    a, i = item(), item("image", "B")
    result, review = investigate([a, i])
    assert result.classification == "ambiguous" and result.conflict
    assert review["priority_terms"]["conflict"] > 0
    for check, single in zip(review["single_sensor_replays"], [a, i], strict=True):
        replay = fuse([single])
        assert check["decision_changed"]
        assert check["candidate"] == replay.candidates[0].species
        assert check["classification"] == replay.classification
    a.candidates.append(Candidate(species="C", confidence=0.86))
    result, review = investigate([a, i])
    assert result.classification == "known" and review["image_ranking_preferred"]
    assert review["sensors"][0]["gap"] == pytest.approx(0.01)
    assert not review["sensors"][0]["passes_gate"] and review["sensors"][1]["passes_gate"]
    assert not review["single_sensor_replays"][1]["leader_changed"]
    assert review["single_sensor_replays"][0]["leader_changed"]
    assert "image led" in review["reason"]


def test_occurrence_changes_only_ranking_and_absence_is_inconclusive(monkeypatch):
    monkeypatch.setattr(
        "src.ecology.occurrence_index", lambda: {"B": [{"latitude": 10.0, "longitude": 77.0}]}
    )
    sensor = item(score=0.50)
    sensor.candidates.append(Candidate(species="B", confidence=0.49))
    original = sensor.model_dump()
    result, report = investigate([sensor], 10, 77)
    assert result.candidates[0].species == "B"
    location = report["geography"]
    assert location["leader_without_location"] == fuse([sensor]).candidates[0].species == "A"
    assert location["leader_changed"] and len(location["adjustments"]) == 1
    assert location["adjustments"][0]["after"] == result.candidates[0].confidence
    assert sensor.model_dump() == original
    _, distant = investigate([sensor], 0, 0)
    assert not distant["geography"]["adjustments"]
    assert "still possible" in distant["limitations"][-1]


def test_review_points_to_actual_unfamiliar_interval(models):
    a = item(kind="unknown")
    a.segments[0].novelty_score = 0.6
    a.segments.append(a.segments[0].model_copy(update={"start": 4, "end": 8, "novelty_score": 0.9}))
    a.segments.append(
        a.segments[0].model_copy(
            update={"start": 8, "end": 12, "classification": "noise", "novelty_score": 1.0}
        )
    )
    _, report = investigate([a], models=models)
    s = report["sensors"][0]
    assert s["inspect_window"] == {"start": 4, "end": 8, "classification": "unknown"}
    assert "2 unknown" in s["decision_evidence"]
    assert s["calibration"] is None


def test_calibration_scope_and_missing_artifacts(tmp_path, models, monkeypatch):
    monkeypatch.setattr(confidence, "MODELS", tmp_path)
    path = tmp_path / "map.json"
    monkeypatch.setattr(confidence, "CALIBRATION", path)
    head = tmp_path / confidence.HEADS["audio"]
    head.write_bytes(b"frozen")
    mapping = {
        "slope": 1,
        "intercept": 0,
        "passed_validation": True,
        "examples": 20,
        "groups": 10,
        "head_sha256": confidence.fingerprint("audio"),
    }
    confidence.load_mapping.cache_clear()
    try:
        for content in [
            "bad json",
            "{}",
            json.dumps({"audio": {**mapping, "head_sha256": "stale"}}),
        ]:
            path.write_text(content)
            confidence.load_mapping.cache_clear()
            assert confidence.calibrated_lead(item(), models) is None
        path.write_text(json.dumps({"audio": mapping}))
        confidence.load_mapping.cache_clear()
        a = item()
        assert confidence.calibrated_lead(a, models)["estimated_correct"] == pytest.approx(0.87)
        assert confidence.calibrated_lead(item("image"), models) is None
        a.segments *= 2
        assert confidence.calibrated_lead(a, models) is None
        models.audio_variant = "reference_rank"
        assert confidence.calibrated_lead(item(), models) is None

        # clean_hybrid temperature calibration requires matching policy_sha256
        from src.evaluate_clean_calibration import clean_hybrid_policy_sha256

        ch_mapping = {
            **mapping,
            "method": "temperature",
            "slope": 0.65,
            "intercept": 0.0,
            "policy_sha256": clean_hybrid_policy_sha256(),
        }
        path.write_text(json.dumps({"audio": mapping, "clean_hybrid": ch_mapping}))
        confidence.load_mapping.cache_clear()
        models.audio_variant = "clean_hybrid"
        cal_ch = confidence.calibrated_lead(item(), models)
        assert cal_ch is not None
        assert cal_ch["method"] == "temperature"
        assert "site_shift_warning" in cal_ch
        assert 0.5 < cal_ch["estimated_correct"] < 0.87

        # Stale policy hash must disable clean_hybrid calibration safely
        path.write_text(
            json.dumps({"audio": mapping, "clean_hybrid": {**ch_mapping, "policy_sha256": "stale"}})
        )
        confidence.load_mapping.cache_clear()
        assert confidence.calibrated_lead(item(), models) is None
    finally:
        confidence.load_mapping.cache_clear()


def test_calibration_rejects_test_rows_and_overlapping_sessions():
    row = {
        "id": "a",
        "source": "field",
        "split": "validation",
        "kind": "known",
        "group_id": "site",
        "labels": ["A"],
    }
    val = [(row, item())]
    test = [({**row, "id": "b", "split": "test"}, item())]
    with pytest.raises(ValueError, match="split"):
        develop(test)
    with pytest.raises(ValueError, match="overlap"):
        audit(val, test, {})
    val += [
        ({**row, "kind": "unknown"}, item()),
        (row, item(name=None)),
        (row, item(kind="ambiguous")),
    ]
    assert accepted(val, "validation")[1].tolist() == [True, False]
    assert metrics(np.array([1.0, 0.0]), np.array([True, False]))["ece"] == 0


def test_investigation_batch_offline_and_opt_in(tmp_path, models, monkeypatch):
    path = tmp_path / "example.wav"
    sf.write(path, np.ones(32000) * 0.25, 32000)
    models.analyze_audio = lambda *_: item()
    monkeypatch.setattr("src.adaption_explain.explain", lambda *_: pytest.fail("Hosted call"))
    source = tmp_path / "inputs.jsonl"
    source.write_text(json.dumps({"id": "q", "audio_path": str(path)}) + "\ninvalid\n")
    output = tmp_path / "out.jsonl"
    batch.run(source, output, models=models)
    plain, broken = map(json.loads, output.read_text().splitlines())
    assert "investigation" not in plain
    batch.run(source, output, models=models, investigate=True)
    first = output.read_bytes()
    batch.run(source, output, models=models, investigate=True)
    assert first == output.read_bytes()
    enhanced, error = map(json.loads, first.splitlines())
    assert enhanced.pop("investigation")["sensors"][0]["candidate"] == "A"
    assert plain == enhanced and broken == error


def test_half_second_interventions_preserve_original_and_partial_end():
    from src.sensitivity import RATE, muted_windows

    samples = np.ones(int(4.75 * RATE), np.float32)
    samples[: 4 * RATE] = 0
    variants, intervals = muted_windows(samples, 4)
    assert intervals == [[4.0, 4.5], [4.5, 4.75]]
    assert variants.shape == (3, 4 * RATE)
    assert (variants[0, :24000] == 1).all()
    assert (variants[:, 24000:] == 0).all()
    assert variants[1, 8000] == 0 and variants[2, 8000] == 1
    assert variants[2, 20000] == 0 and variants[1, 20000] == 1
    assert samples[-1] == 1


def test_sensitivity_uses_the_actual_classifier_crop_and_mean():
    from PIL import Image

    from src.sensitivity import crop_box, masked_crops
    from src.vision_model import IMAGE_TRANSFORM

    picture = Image.fromarray(
        np.random.default_rng(8).integers(0, 256, (256, 512, 3), dtype=np.uint8)
    )
    crops = masked_crops(picture)
    original = IMAGE_TRANSFORM(picture)
    assert crops.shape == (17, 3, 224, 224)
    assert crop_box(picture) == [144 / 512, 16 / 256, 368 / 512, 240 / 256]
    assert crops[0].equal(original)
    assert crops[1, :, 56:, 56:].equal(original[:, 56:, 56:])
    assert crops[1, :, 0, 0].equal(original.mean((1, 2)))
    assert crops[-1, :, 0, 0].equal(original[:, 0, 0])
    assert crops[-1, :, -1, -1].equal(original.mean((1, 2)))


def test_mask_effect_uses_fixed_target_even_if_rank_changes():
    from src.sensitivity import difference

    outputs = (
        np.array([[0.3, 0.7], [0.8, 0.2]]),
        np.array([0.2, 0.8]),
        np.array([0.6, 0.4]),
        ["A", "B"],
    )
    assert difference(item(name="B"), *outputs)["drops"] == pytest.approx([0.5])
    assert difference(item(kind="noise"), *outputs)["drops"] == pytest.approx([-0.6])
    for kind in ("unknown", "ambiguous"):
        result = difference(item(kind=kind), *outputs)
        assert result["target"] == "novelty" and result["drops"] == pytest.approx([0.2])


def test_review_spectrogram_tracks_later_audio():
    from src.api import preview_signal

    signal = np.concatenate([np.zeros(128000), np.ones(16000)]).astype(np.float32)
    earlier = preview_signal(signal)
    later = preview_signal(signal, 4)
    assert earlier["waveform"] == later["waveform"]
    assert earlier["spectrogram"] != later["spectrogram"]
    assert later["spectrogram_start_seconds"] == 4
    assert later["spectrogram_duration_seconds"] == 0.5


def test_rendering_interventions_fails_independently(models, monkeypatch):
    from src import sensitivity

    def fail(*args):
        raise RuntimeError("Do not expose paths")

    monkeypatch.setattr(sensitivity, "audio_check", fail)
    sensors = [item()]
    prediction, review = investigate(sensors, models=models)
    sensitivity.add_sensitivity(review, sensors, models, None, None)
    skipped = review["sensors"][0]["sensitivity"]["skipped"]
    assert "unavailable" in skipped and "Do not expose" not in skipped
    assert prediction == fuse(sensors)
