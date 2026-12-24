import pytest
from src.fusion import fuse, modality_reliability
from src.schemas import Candidate, ModalityEvidence


def item(sensor, name, score):
    return ModalityEvidence(
        modality=sensor,
        classification="known",
        confidence=score,
        quality=0.9,
        noise_score=0.01,
        novelty_score=0.3 if sensor == "audio" else 0.12,
        candidates=[Candidate(species=name, confidence=score, modalities=[sensor])],
    )


def test_opt_in_does_not_mutate_live_policy():
    pair = [item("image", "A", 0.9), item("audio", "B", 0.2)]
    before = fuse(pair)
    original = modality_reliability().copy()
    result = fuse(pair, audio_weight=0.16, disagreement_floor=0.15)
    assert before.classification == "known"
    assert result.conflict and result.classification == "ambiguous"
    assert result.confidence == result.confidence_cap == 0.45
    assert result.novelty_score == 0.3
    assert fuse(pair) == before and modality_reliability() == original
    assert fuse(pair, disagreement_floor=0.25) == before


@pytest.mark.parametrize("floor", [None, 0.35, 0.15, 0.025])
def test_decisive_disagreement_and_agreement(floor):
    for name in ["A", "B"]:
        pair = [item("audio", name, 0.8), item("image", "A", 0.95)]
        result = fuse(pair, disagreement_floor=floor)
        assert result.conflict == (name == "B")
        assert result.classification == ("ambiguous" if name == "B" else "known")


def test_noise_is_excluded():
    audio = item("audio", "B", 0.8)
    audio.classification = "noise"
    pair = [audio, item("image", "A", 0.95)]
    assert fuse(pair, disagreement_floor=0.025) == fuse(pair)
