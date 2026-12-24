"""Encounter pooling and multipart analysis without loading model weights."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from src import api
from src.investigation import investigate
from src.multi_evidence import (
    MAX_MULTI_FILES,
    build_multi_summary,
    file_breakdown,
    pool_modality_evidence,
)
from src.schemas import Candidate, ImageRegion, ModalityEvidence, VisualHint


def evidence(modality="image", classification="known", quality=1.0, **scores):
    return ModalityEvidence(
        modality=modality,
        classification=classification,
        quality=quality,
        confidence=max(scores.values(), default=0),
        candidates=[
            Candidate(species=species, confidence=score, modalities=[modality])
            for species, score in sorted(scores.items(), key=lambda pair: -pair[1])
        ],
        novelty_score=0.1 if classification == "known" else 0.8,
        noise_score=0.9 if classification == "noise" else 0.1,
    )


def test_agreeing_images_weight_candidates_across_all_files():
    first = evidence(quality=0.8, peafowl=0.9, pheasant=0.1)
    second = evidence(quality=0.4, peafowl=0.8, quail=0.15)
    first.vision_version, first.vision_class_count = "v2", 23
    first.regions = [ImageRegion(box=[0, 0, 1, 1], category="animal", confidence=0.9)]
    pooled, weights, conflict, _ = pool_modality_evidence("image", [("a.jpg", first), ("b.jpg", second)])
    assert pooled.classification == "known"
    assert not conflict
    assert weights == pytest.approx({0: 2 / 3, 1: 1 / 3})
    assert [c.species for c in pooled.candidates] == ["peafowl", "pheasant", "quail"]
    assert [c.confidence for c in pooled.candidates] == pytest.approx([0.8666667, 0.0666667, 0.05])
    assert all(c.modalities == ["image"] for c in pooled.candidates)
    assert pooled.confidence == pooled.candidates[0].confidence
    assert pooled.quality == 0.8
    assert pooled.vision_class_count == 23 and pooled.vision_version == "v2"
    assert pooled.regions == first.regions


@pytest.mark.parametrize("shared_credible_set", [False, True])
def test_known_image_conflict_with_disjoint_sets_or_decisive_leads(shared_credible_set):
    shared = {"leopard": 0.52} if shared_credible_set else {}
    left = evidence(peafowl=0.8, **shared).model_copy(update={"decision_margin": 0.31})
    right = evidence(tiger=0.8, **shared).model_copy(update={"decision_margin": 0.31})
    labeled = [("peafowl.jpg", left), ("tiger.jpg", right)]
    pooled, weights, conflict, note = pool_modality_evidence("image", labeled)
    summary = build_multi_summary([
        file_breakdown(name, item, weights[index]) for index, (name, item) in enumerate(labeled)
    ], {"image": conflict}, False, 0)
    assert pooled.classification == "ambiguous"
    assert pooled.confidence <= 0.45
    assert conflict and "Conflicting species" in note
    assert summary["within_modality_conflict"]
    assert summary["agreement_status"] == "conflict"


def test_noise_exclusion_and_all_noise():
    noise = evidence(classification="noise", quality=0.95, tiger=0.99)
    known = evidence(quality=0.1, peafowl=0.8)
    pooled, weights, conflict, note = pool_modality_evidence("image", [("noise.jpg", noise), ("bird.jpg", known)])
    assert (pooled.classification, pooled.confidence, pooled.quality) == ("known", 0.8, 0.1)
    assert pooled.noise_score == 0.5
    assert pooled.candidates[0].species == "peafowl" and len(pooled.candidates) == 1
    assert weights == {0: 0, 1: 1} and not conflict and "Excluded 1" in note

    pooled, weights, conflict, note = pool_modality_evidence(
        "image", [("n1.jpg", noise), ("n2.jpg", noise.model_copy(update={"noise_score": 0.7}))]
    )
    assert pooled.classification == "noise" and pooled.quality == 0
    assert pooled.noise_score == pytest.approx(0.8)
    assert not pooled.candidates and weights == {0: 0, 1: 0}
    assert not conflict and "All 2" in note


def test_known_unfamiliar_mix_requires_weight_and_score():
    known = evidence(quality=0.8, peafowl=0.9)
    unknown = evidence(classification="unknown", quality=0.1, tiger=0.95)
    pooled, weights, _, _ = pool_modality_evidence("image", [("a", known), ("b", unknown)])
    assert weights == pytest.approx({0: 0.8 / 0.95, 1: 0.15 / 0.95})
    assert pooled.classification == "known"

    pooled, _, conflict, _ = pool_modality_evidence(
        "image", [("a", known), ("b", unknown.model_copy(update={"quality": 0.6}))]
    )
    assert pooled.classification == "ambiguous" and not conflict
    assert pooled.confidence == 0.45
    pooled, _, _, _ = pool_modality_evidence("image", [("b", unknown)])
    assert pooled.classification == "unknown" and pooled.confidence == 0.60


def test_global_hints_pool_by_name_and_require_consistency_for_strong_match():
    def hint(name, score, strong=False):
        return VisualHint(
            scientific_name=name, common_name=name, taxon_group="Mammalia", atlas_slug=name,
            in_trained_vocab=False, score=score, similarity=score, strong_match=strong,
        )

    first = evidence(classification="unknown", quality=0.75)
    second = evidence(classification="unknown", quality=0.25)
    first.zero_shot_hints = first.global_matches = [hint("lion", 0.78), hint("leopard", 0.74, True)]
    second.zero_shot_hints = second.global_matches = [hint("lion", 0.62)]
    pooled, _, _, _ = pool_modality_evidence("image", [("a", first), ("b", second)])
    by_name = {match.scientific_name: match for match in pooled.global_matches}
    assert by_name["lion"].score == pytest.approx(0.74)
    assert by_name["lion"].strong_match
    assert not by_name["leopard"].strong_match
    assert next(h.similarity for h in pooled.zero_shot_hints if h.scientific_name == "lion") == pytest.approx(0.74)


@pytest.mark.parametrize(("audio_species", "expected"), [
    ("peafowl", "known"),
    ("tiger", "ambiguous"),
])
def test_multi_image_and_audio_feed_through_investigate(audio_species, expected):
    audio, *_ = pool_modality_evidence("audio", [
        ("1.wav", evidence("audio", **{audio_species: 0.91})),
        ("2.wav", evidence("audio", **{audio_species: 0.87})),
    ])
    image, *_ = pool_modality_evidence("image", [
        ("1.jpg", evidence(peafowl=0.9)), ("2.jpg", evidence(peafowl=0.8)),
    ])
    prediction, review = investigate([audio, image])
    assert prediction.classification == expected
    assert prediction.conflict == (expected == "ambiguous")
    assert len(review["sensors"]) == len(review["single_sensor_replays"]) == 2


def test_multi_endpoint_validation():
    client = TestClient(api.app)
    assert client.post("/api/analyze/multi").status_code == 400
    upload = ("images", ("frame.jpg", b"image", "image/jpeg"))
    assert client.post("/api/analyze/multi", files=[upload] * (MAX_MULTI_FILES + 1)).status_code == 400
    for field, invalid in [("longitude", 181), ("latitude", -91)]:
        assert client.post("/api/analyze/multi", files=[upload], data={field: invalid}).status_code == 422


@pytest.mark.parametrize("conflict_kind", [None, "within", "cross"])
def test_multi_endpoint_pools_one_encounter_and_selects_best_audio(monkeypatch, conflict_kind):
    def audio_result(samples, sample_rate, *, use_pretrained_global):
        assert sample_rate == 32000 and not use_pretrained_global
        if len(samples) == sample_rate:
            return evidence("audio", "noise", quality=1)
        # A credible audio lead can conflict even when it falls short of the decisive gate.
        scores = {"tiger": 0.3} if conflict_kind == "cross" else {"peafowl": 0.9}
        return evidence("audio", quality=len(samples) / (3 * sample_rate), **scores)

    def image_result(image, *, use_pretrained_global):
        assert not use_pretrained_global
        if image.getpixel((0, 0))[0] and conflict_kind == "within":
            return evidence(tiger=0.9)
        return evidence(peafowl=0.85)

    def wav(seconds):
        buffer = BytesIO()
        sf.write(buffer, np.zeros(seconds * 32000), 32000, format="WAV")
        return buffer.getvalue()

    def png(color):
        buffer = BytesIO()
        Image.new("RGB", (16, 16), color).save(buffer, format="PNG")
        return buffer.getvalue()

    models = SimpleNamespace(
        analyze_audio=audio_result, analyze_image=image_result,
        audio_variant="reference_review", vision_calibration={
            "noise_threshold": 0.75, "novelty_threshold": 0.65, "ambiguous_margin": 0.1,
        },
    )
    monkeypatch.setattr(api, "get_models", lambda: models)
    response = TestClient(api.app).post("/api/analyze/multi", files=[
        ("audios", ("noise.wav", wav(1), "audio/wav")),
        ("images", ("first.png", png("black"), "image/png")),
        ("audios", ("weak.wav", wav(2), "audio/wav")),
        ("audios", ("best.wav", wav(3), "audio/wav")),
        ("images", ("second.png", png("red"), "image/png")),
    ], data={"use_pretrained_global": "false", "use_adaption": "false"})
    assert response.status_code == 200, response.text
    result = response.json()
    summary = result["multi_evidence"]
    assert result["samples"] == [] and not result["simulated_pair"] and result["audio_limit_seconds"] == 60
    assert result["visualization"]["duration_seconds"] == 3
    assert len(result["prediction"]["modalities"]) == 2
    assert result["prediction"]["classification"] == ("ambiguous" if conflict_kind else "known")
    assert result["prediction"]["conflict"] == bool(conflict_kind)
    assert "Pooled from 2 images and 3 audio clips" in result["prediction"]["explanation"]
    assert (summary["image_count"], summary["audio_count"], summary["noise_filtered_count"]) == (2, 3, 1)
    assert summary["agreement_status"] == ("conflict" if conflict_kind else "agree")
    assert summary["within_modality_conflict"] == (conflict_kind == "within")
    assert summary["cross_modality_conflict"] == (conflict_kind == "cross")
    assert [item["weight_share"] for item in summary["per_file"]] == pytest.approx([0, 0.4, 0.6, 0.5, 0.5])
    assert summary["per_file"][0]["excluded_as_noise"]
