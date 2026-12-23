"""Regression coverage for the default guarded BirdNET path."""

from types import SimpleNamespace

import numpy as np
import pytest

from src import inference
from src.audio_production import POLICY, SpeciesPolicy, apply_policy
from src.batch import BATCH_AUDIO_VARIANTS
from src.birdnet_features import BIRDNET_ALIASES, species_indices
from src.config import PRODUCTION_AUDIO
from src.evaluate_audio_production import select


def test_alias_preserves_the_local_species_name():
    classes = ["Iole indica", "Gracula indica"]
    labels = ["Gracula indica_Indian Hill Myna", "Acritillas indica_Yellow-browed Bulbul"]
    assert species_indices(classes, labels, BIRDNET_ALIASES) == [1, 0]


def test_mapped_ranking_preserves_open_set_decisions_and_mixed_candidates():
    baseline = np.tile([0.7, 0.5, 0.4, 0.3, 0.01], (4, 1))
    prior = np.tile([0.08, 0.9, 0.05, 0.02, 0.98], (4, 1))
    votes = np.tile([0.0, 0.8, 0.0, 0.0, 0.2], (4, 1))
    status = ["known", "unknown", "noise", "ambiguous"]
    scores, result = apply_policy(baseline, prior, np.zeros((4, 4)), votes, status, POLICY)
    assert result == status
    assert scores[0].argmax() == 1
    assert set(np.argsort(-scores[1], kind="stable")[:4]) == {0, 1, 2, 3}
    assert 0 < scores[1, 4] < scores[1, [0, 1, 2, 3]].min()
    np.testing.assert_array_equal(scores[2], baseline[2])
    np.testing.assert_allclose(scores.max(1), baseline.max(1))
    assert baseline[0].argmax() == 0


def test_optional_veto_only_defers_existing_known_decisions():
    values = np.tile([0.7, 0.3], (4, 1))
    prior = np.tile([0.1, 0.01], (4, 1))
    status = ["unknown", "known", "noise", "ambiguous"]
    _, result = apply_policy(
        values,
        prior,
        np.full((4, 4), 0.8),
        values,
        status,
        SpeciesPolicy(0, 0, 0.4, 1.0),
    )
    assert result == ["unknown", "ambiguous", "noise", "ambiguous"]
    with pytest.raises(ValueError, match="Only validation"):
        select([{"split": "test"}], [], {}, None)


def test_live_default_and_historical_arm(monkeypatch):
    monkeypatch.setattr(inference, "_instance", None)
    assert inference.get_models("cpu").audio_variant == PRODUCTION_AUDIO
    assert inference.WildlifeModels("baseline").audio_variant == "baseline"
    assert PRODUCTION_AUDIO in BATCH_AUDIO_VARIANTS


def test_guarded_inference_preserves_review_candidates_and_vetoes_silence(monkeypatch):
    model = inference.WildlifeModels("guarded_birdnet", device="cpu")
    model._audio_loaded = model._audio_meta_loaded = True
    model._audio_classes = ["A", "B", "C", "D", "E"]
    model._birdnet = SimpleNamespace(exact_matched=np.ones(5, bool))
    model._transfer = {"use_global_context": True}
    baseline = np.array([[0.7, 0.5, 0.4, 0.3, 0.01], [0.7, 0.5, 0.4, 0.3, 0.01]])
    prior = np.tile([0.08, 0.9, 0.05, 0.02, 0.98], (2, 1))
    votes = np.tile([0.0, 0.8, 0.0, 0.0, 0.2], (2, 1))
    context = np.zeros((2, 4))

    def guarded(*args):
        scores, decisions = apply_policy(
            baseline, prior, context, votes, ["unknown", "known"], POLICY
        )
        return scores, np.zeros(2), np.zeros(2), decisions

    monkeypatch.setattr(
        inference, "encode_windows", lambda *a: (prior, np.zeros((2, 3)), context, None)
    )
    monkeypatch.setattr(inference, "guarded_scores", guarded)
    wave = np.random.default_rng(42).normal(0, 0.1, 256000).astype(np.float32)
    output = model.analyze_audio(wave)
    assert [segment.classification for segment in output.segments] == ["unknown", "known"]
    assert {c.species for c in output.segments[0].candidates} == {"A", "B", "C", "D"}
    assert model.analyze_audio(np.zeros_like(wave)).classification == "noise"


def test_clean_hybrid_production_inference_requires_no_reference_bank(monkeypatch):
    model = inference.WildlifeModels(PRODUCTION_AUDIO, device="cpu")
    model._audio_loaded = model._audio_meta_loaded = True
    model._audio_classes = ["A", "B", "C", "D", "E"]
    model._birdnet = SimpleNamespace(exact_matched=np.ones(5, bool))
    model._transfer = {"use_global_context": True, "calibration": {"noise_threshold": 0.95}}
    prior = np.array(
        [[0.004, 0.002, 0.001, 0.001, 0.001], [0.75, 0.05, 0.01, 0.01, 0.01]], dtype=np.float32
    )
    context = np.array([[0.01, 0.01, 0.01, 0.01], [0.05, 0.01, 0.05, 0.01]], dtype=np.float32)

    def clean_scores(*args):
        return prior, np.array([0.05, 0.02]), np.array([0.7, 0.1]), ["unknown", "known"]

    monkeypatch.setattr(
        inference, "encode_windows", lambda *a: (prior, np.zeros((2, 3)), context, None)
    )
    monkeypatch.setattr(inference, "clean_hybrid_scores", clean_scores)
    wave = np.random.default_rng(42).normal(0, 0.1, 256000).astype(np.float32)
    output = model.analyze_audio(wave)
    assert [segment.classification for segment in output.segments] == ["unknown", "known"]
    assert output.classification == "ambiguous"
    assert model.analyze_audio(np.zeros_like(wave)).classification == "noise"


def test_overlapping_co_call_not_crushed_by_single_label_reference_votes():
    # Two co-calling species: species 0 strong + sole reference vote; species 1 clearly present.
    baseline = np.array([[0.75, 0.16, 0.02, 0.01, 0.01]], dtype=np.float32)
    prior = np.array([[0.70, 0.20, 0.01, 0.01, 0.01]], dtype=np.float32)
    votes = np.array([[0.99, 0.01, 0.0, 0.0, 0.0]], dtype=np.float32)
    scores, out = apply_policy(baseline, prior, np.zeros((1, 4)), votes, ["known"], POLICY)
    assert out == ["known"]
    assert scores[0, 0] == pytest.approx(0.75)
    # Without multilabel restoration, species 1 would be crushed by 3x (~0.06);
    # with restoration it retains its supported multilabel score (>= 0.15) while keeping margin >= 0.10.
    assert scores[0, 1] >= 0.15
    assert scores[0, 0] - scores[0, 1] >= 0.10


def test_passive_acoustic_quality_is_decisive_in_fusion(empty_occurrence_sample):
    from src.fusion import GATE, decisive, fuse
    from src.schemas import Candidate, ModalityEvidence

    quiet_audio = ModalityEvidence(
        modality="audio",
        classification="known",
        candidates=[
            Candidate(species="Bird A", confidence=0.82, modalities=["audio"]),
            Candidate(species="Bird B", confidence=0.10, modalities=["audio"]),
        ],
        confidence=0.82,
        novelty_score=0.1,
        noise_score=0.05,
        quality=0.13,
    )
    silent_audio = quiet_audio.model_copy(update={"quality": 0.01})
    clear_image = ModalityEvidence(
        modality="image",
        classification="known",
        candidates=[
            Candidate(species="Bird C", confidence=0.90, modalities=["image"]),
            Candidate(species="Bird D", confidence=0.05, modalities=["image"]),
        ],
        confidence=0.90,
        novelty_score=0.1,
        noise_score=0.05,
        quality=0.85,
    )
    dark_image = clear_image.model_copy(update={"quality": 0.13})

    assert decisive(quiet_audio, *GATE[:2])
    assert not decisive(silent_audio, *GATE[:2])
    assert decisive(clear_image, *GATE[2:])
    assert not decisive(dark_image, *GATE[2:])

    conflict = fuse([quiet_audio, clear_image])
    assert conflict.conflict and conflict.classification == "ambiguous"
