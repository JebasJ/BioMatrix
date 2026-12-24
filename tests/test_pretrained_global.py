"""Global retrieval is optional and never changes calibrated local evidence."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from src import api, inference, pretrained_audio as g

LABELS = [("Axis axis", "Chital", "Mammalia"), ("Pavo cristatus", "Peafowl", "Aves")]
CLIP = np.ones(128000, dtype=np.float32) * 0.05


def test_birdnet_mapping_and_peak_across_windows():
    labels = g.bird_labels()
    scores = np.zeros((2, len(labels)))
    names = [row[0] for row in labels]
    scores[:, names.index("Axis axis")] = [0.09, 0.41]
    scores[:, names.index("Acritillas indica")] = [0.92, 0.01]
    scores[:, names.index("Homo sapiens")] = 0.99
    hits = g.rank(scores, labels, g.BIRD, ["Iole indica"])
    assert len(labels) == 11725 and len(hits) == 2
    assert hits[0].in_trained_vocab and not hits[0].strong_match
    assert hits[1].atlas_slug == "axis_axis" and hits[1].score == 0.41
    assert hits[1].taxon_group == "Mammalia" and not hits[1].in_trained_vocab


def test_perch_shape_and_sound_filter(monkeypatch):
    def run(outputs, inputs):
        assert outputs == ["label"]
        assert inputs["inputs"].shape == (1, 160000)
        assert not inputs["inputs"][:, :16000].any()
        return [np.array([[9.0, 7.0, 14.0]])]

    monkeypatch.setattr(g, "perch_session", lambda: SimpleNamespace(run=run))
    labels = LABELS + [("Computer_keyboard", "", "Sound")]
    scores = g.perch_scores([CLIP])
    hits = g.rank(scores, labels, g.PERCH, [])
    assert [hit.scientific_name for hit in hits] == ["Axis axis"]
    assert hits[0].score == pytest.approx(1 / (1 + np.exp(-9)))
    assert not hits[0].strong_match
    with pytest.raises(ValueError):
        g.rank(scores, LABELS, g.PERCH, [])


@pytest.mark.parametrize("outcome,level", [("noise", 1), ("unknown", 0), ("ambiguous", 1e-5)])
def test_noise_suppresses_every_source(monkeypatch, outcome, level):
    monkeypatch.setenv("BIOMATRIX_ENABLE_ANIMALCLAP", "1")
    for name in ("perch_scores", "bird_labels", "bounded_clap"):
        monkeypatch.setattr(g, name, lambda *args: pytest.fail("Unexpected lookup"))
    expected = {"global_matches": [], "suppressed_reason": "noise_rejected"}
    assert g.global_review(outcome, [CLIP * level], [np.ones((1, 2))], [0], []) == expected
    assert g.global_review(outcome, [], [], [], []) == expected


@pytest.mark.parametrize("enabled,bird,perch,called", [
    ("0", 0, 0, False), ("1", 0.95, 0, False), ("1", 0, 12, False), ("1", 0, 0, True)
])
def test_optional_fallback(monkeypatch, enabled, bird, perch, called):
    monkeypatch.setenv("BIOMATRIX_ENABLE_ANIMALCLAP", enabled)
    monkeypatch.setattr(g, "bird_labels", lambda: LABELS)
    monkeypatch.setattr(g, "perch_labels", lambda: LABELS)
    monkeypatch.setattr(g, "perch_scores", lambda clips: np.array([[0, perch]]))
    calls = []

    def fallback(clip, classes):
        calls.append(clip)
        return g.rank([[0.6, 0.1]], LABELS, g.CLAP, classes)

    monkeypatch.setattr(g, "bounded_clap", fallback)
    hits = g.global_review("unknown", [CLIP], [np.array([[0, bird]])], [0], [])["global_matches"]
    assert bool(calls) == called
    if called:
        assert hits[0].score_kind == "cosine_similarity" and not hits[0].strong_match


def test_api_toggle_and_local_invariance(monkeypatch, empty_occurrence_sample):
    model = inference.WildlifeModels("clean_hybrid", device="cpu")
    model._audio_loaded = model._audio_meta_loaded = True
    model._audio_classes = ["Axis axis", "Bos gaurus"]
    model._birdnet = SimpleNamespace(exact_matched=np.ones(2, bool))
    model._transfer = {"use_global_context": True, "calibration": {"noise_threshold": 0.95}}
    calls = []
    prior = np.array([[0.3, 0.12]])

    def encode(*args, global_scores=None):
        calls.append(global_scores is not None)
        if global_scores is not None:
            global_scores.append(np.array([[0, 0.92]]))
        return prior, np.zeros((1, 3)), np.zeros((1, 4)), None

    monkeypatch.setattr(api, "get_models", lambda: model)
    monkeypatch.setattr(inference, "encode_windows", encode)
    monkeypatch.setattr(inference, "clean_hybrid_scores", lambda *args: (
        prior, np.array([0.05]), np.array([0.8]), ["unknown"]
    ))
    monkeypatch.setattr(g, "bird_labels", lambda: LABELS)
    monkeypatch.setattr(g, "perch_labels", lambda: LABELS)
    monkeypatch.setattr(g, "perch_scores", lambda clips: np.array([[0, 12]]))
    client = TestClient(api.app)
    audio = BytesIO()
    sf.write(audio, CLIP, 32000, format="WAV")

    def analyze(**flags):
        response = client.post("/api/analyze", files={"audio": ("test.wav", audio.getvalue())},
                               data={"use_adaption": "false", **flags})
        assert response.status_code == 200, response.text
        return response.json()["prediction"]

    off = analyze(use_pretrained_global="false")
    on = analyze()
    assert calls == [False, True]
    assert not off["modalities"][0].pop("global_matches")
    hits = on["modalities"][0].pop("global_matches")
    assert len(hits) == 1 and hits[0]["corroborating_sources"] == [g.PERCH]
    assert on == off
