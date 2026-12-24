import numpy as np
import pytest

from src import vision_zero_shot as zs
from src.schemas import Candidate

SPECIES = [
    dict(
        scientific_name=name,
        common_name=name,
        atlas_slug=name.lower(),
        in_trained_vision_vocab=i == 1,
    )
    for i, name in enumerate(["Axis axis", "Muntiacus muntjak", "C", "D"])
]


@pytest.mark.parametrize("outcome", ["unknown", "ambiguous"])
def test_cosines_are_unscaled_and_filtered(outcome):
    result = zs.review_scores(SPECIES, np.array([0.81, 0.79, 0.76, 0.68]), 0.4, outcome, None)
    assert [h.similarity for h in result["zero_shot_hints"]] == [0.81, 0.79, 0.76]
    assert not result["zero_shot_hints"][0].in_trained_vocab


@pytest.mark.parametrize(
    "scores,bg,reason",
    [
        ([0.71, 0.65, 0.64, 0.61], 0.2, "weak_match"),
        ([0.79, 0.75, 0.74, 0.72], 0.52, "weak_match"),
        ([0.79, 0.789, 0.788, 0.787], 0.2, "flat_match"),
    ],
)
def test_weak_and_flat(scores, bg, reason):
    assert zs.review_scores(SPECIES, np.array(scores), bg, "unknown", None) == {
        "suppressed_reason": reason
    }


def test_noise_and_missing_index(monkeypatch):
    def missing():
        raise FileNotFoundError

    monkeypatch.setattr(zs, "load_index", missing)
    assert zs.visual_review(None, "noise", []) == {
        "zero_shot_hints": [],
        "suppressed_reason": "noise_rejected",
    }
    assert zs.visual_review(None, "unknown", [])["suppressed_reason"] == "index_unavailable"


def test_known_warning_preserves_inputs(monkeypatch):
    matrix = np.array([[0.80], [0.75], [0.74], [0.61]])
    monkeypatch.setattr(zs, "load_index", lambda: (SPECIES, matrix, np.array([[0.3]])))
    candidates = [Candidate(species="Muntiacus muntjak", confidence=0.9)]
    original = candidates[0].model_dump()
    vector = np.array([2.0])
    result = zs.visual_review(vector, "known", candidates)
    assert result["corroboration_warning"].cosine_margin == pytest.approx(0.05)
    assert candidates[0].model_dump() == original and vector[0] == 2
    assert "zero_shot_hints" not in result
    matrix[1, 0] = 0.79
    assert not zs.visual_review(vector, "known", candidates)
