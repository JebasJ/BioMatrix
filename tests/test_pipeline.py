import json
from pathlib import Path

import numpy as np
import pytest

from src.config import PROCESSED, ROOT, SAMPLE_RATE, WINDOW_SECONDS
from src.features import audio_window, decode_audio, open_image, spectrogram
from src.fusion import fuse
from src.prepare import load_manifest
from src.schemas import Candidate, ModalityEvidence

pytestmark = pytest.mark.usefixtures("empty_occurrence_sample")


def evidence(
    modality="audio",
    outcome="known",
    species="Pycnonotus jocosus",
    confidence=0.8,
    novelty=0.15,
    noise=0.1,
):
    candidates = (
        []
        if not species
        else [Candidate(species=species, confidence=confidence, modalities=[modality])]
    )
    return ModalityEvidence(
        modality=modality,
        classification=outcome,
        candidates=candidates,
        confidence=confidence,
        novelty_score=novelty,
        noise_score=noise,
        quality=0.8,
    )


def test_missing_modality():
    result = fuse([evidence()])
    assert result.classification == "known"
    assert result.candidates[0].species == "Pycnonotus jocosus"
    assert len(result.modalities) == 1
    with pytest.raises(ValueError):
        fuse([])


def test_environmental_noise():
    result = fuse([evidence(outcome="noise", species=None, confidence=0.1, noise=0.97)])
    assert result.classification == "noise"
    assert result.investigation_priority < 0.1
    assert not result.candidates


def test_unknown_species():
    result = fuse([evidence(outcome="unknown", confidence=0.3, novelty=0.95)])
    assert result.classification == "unknown"
    assert result.investigation_priority > 0.6


def test_conflicting_modalities():
    result = fuse([evidence(), evidence(modality="image", species="Panthera tigris")])
    assert result.classification == "ambiguous" and result.conflict
    assert len(result.candidates) == 2


def test_agreement_across_modalities():
    result = fuse([evidence(), evidence(modality="image")])
    assert result.classification == "known" and not result.conflict
    assert result.candidates[0].modalities == ["audio", "image"]
    assert result.candidates[0].confidence >= 0.8


def test_spectrogram_and_silence():
    t = np.arange(SAMPLE_RATE * 4) / SAMPLE_RATE
    signal = np.sin(2 * np.pi * 2200 * t).astype(np.float32) * 0.1
    spec = spectrogram(signal)
    assert spec.shape[0] == 64 and spec.shape[1] > 200
    assert np.isfinite(spec).all()
    assert spec.min() >= 0 and spec.max() <= 1
    assert len(audio_window(signal[:1500])) == SAMPLE_RATE * WINDOW_SECONDS
    assert np.isfinite(spectrogram(np.zeros(2000, dtype=np.float32))).all()


@pytest.mark.skipif(
    not (PROCESSED / "manifest.jsonl").exists(), reason="Run data preparation first"
)
def test_manifest_source_groups_and_unknown_holdout():
    rows = load_manifest()
    splits = {}
    ids = set()
    train_labels = set()
    report = json.loads((PROCESSED / "audit.json").read_text())
    for row in rows:
        assert row.id not in ids
        ids.add(row.id)
        assert (ROOT / row.path).is_file()
        if row.group_id in splits:
            assert splits[row.group_id] == row.split
        splits[row.group_id] = row.split
        if row.split == "train":
            assert row.kind != "unknown"
            train_labels.update(row.labels)
    assert not train_labels.intersection(report["held_out_species"])
    assert any(len(row.labels) > 1 and row.modality == "audio" for row in rows)
    assert all(
        any(row.split == split and row.modality == mode for row in rows)
        for mode in ("audio", "image")
        for split in ("train", "validation", "test")
    )


@pytest.mark.skipif(
    not (PROCESSED / "manifest.jsonl").exists(), reason="Run data preparation first"
)
def test_real_media_decode():
    rows = load_manifest()
    audio = next(row for row in rows if row.modality == "audio")
    image = next(row for row in rows if row.modality == "image")
    assert len(decode_audio(ROOT / audio.path, max_seconds=2)) > 0
    assert open_image(ROOT / image.path).mode == "RGB"


@pytest.mark.skipif(
    not (PROCESSED / "manifest.jsonl").exists(), reason="Run data preparation first"
)
def test_supplemental_audio_excludes_holdout_sessions():
    rows = load_manifest()

    def session(row):
        fields = Path(row.path).stem.split("_")
        return fields[-3], fields[-2]

    forbidden = {
        session(row)
        for row in rows
        if row.source == "Western Ghats" and row.split in ("validation", "test")
    }
    extra = [row for row in rows if row.source == "Western Ghats supplemental training"]
    assert all(row.split == "train" and session(row) not in forbidden for row in extra)


@pytest.mark.parametrize(
    "kind,score,runner", [("known", 0.3, 0.01), ("known", 0.91, 0.89), ("unknown", 0.88, 0.1)]
)
def test_vision_resolves_unreliable_audio(kind, score, runner):
    a = evidence(outcome=kind, confidence=score)
    a.candidates.append(Candidate(species="Second bird", confidence=runner, modalities=["audio"]))
    i = evidence("image", species="Visual bird", confidence=0.89)
    before = [a.model_dump(), i.model_dump()]
    for pair in ([a, i], [i, a]):
        result = fuse(pair)
        assert result.classification == "known" and not result.conflict
        assert result.candidates[0].species == "Visual bird"
        assert result.confidence == i.confidence
    assert before == [a.model_dump(), i.model_dump()]


def test_decisive_disagreement_with_shared_lower_rank():
    a = evidence(confidence=0.95)
    i = evidence("image", species="Other bird", confidence=0.96)
    a.candidates.append(Candidate(species="Other bird", confidence=0.65, modalities=["audio"]))
    result = fuse([a, i])
    assert result.conflict and result.classification == "ambiguous"
    assert result.confidence <= 0.45


@pytest.mark.parametrize("modality", ["audio", "image"])
def test_gate_preserves_missing_modality_fallback(modality):
    item = evidence(modality, outcome="unknown", confidence=0.23)
    assert fuse([item]) == fuse([item], policy="legacy")


def test_mixed_call_review_does_not_promote_unknown():
    from src.discovery import review_candidates, subgroup_metrics

    names = ["A", "B", "C", "D", "E"]
    review = review_candidates([0.01, 0.04, 0.1, 0.03, 0.02], names)
    assert [v["species"] for v in review] == ["C", "B", "D", "E"]
    rows = [
        {"id": "one", "labels": ["B", "outside"], "kind": "unknown"},
        {"id": "two", "labels": ["other"], "kind": "unknown"},
    ]
    outcomes = ["unknown", "unknown"]
    points = {
        "one": {
            "cluster": "audio-1",
            "reference_labels": rows[0]["labels"],
            "review_candidates": review,
        },
        "two": {"cluster": None, "reference_labels": ["other"]},
    }
    report = subgroup_metrics(rows, names, outcomes, points)
    assert report["mixed"]["unfamiliar_label_purity"] == 1
    assert report["mixed"]["accepted_known"] == 0
    assert report["pure_unknown"]["unclustered_share"] == 1
    assert outcomes == ["unknown", "unknown"]
    assert (
        fuse([evidence(outcome="unknown", species="B", confidence=0.04)]).classification
        == "unknown"
    )


def test_validation_selection_never_requests_test(monkeypatch):
    from src import evaluate

    def only_validation(split):
        assert split == "validation"
        a = ({}, evidence())
        i = ({}, evidence("image"))
        return [(a[1].candidates[0].species, a, i)], [
            (None, a, ({}, evidence("image", species="Different")))
        ]

    monkeypatch.setattr(evaluate, "pairs", only_validation)
    assert evaluate.select_gate()["mismatch"]["abstention"] == 1
