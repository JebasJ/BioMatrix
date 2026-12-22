import json

import pytest

from src import decision_experiment as experiment
from src.adaption_challenges import Anchor, challenges, verified_anchors


def test_verify_anchors_rejects_drift_duplicate_and_synthetic():
    modality = {
        "modality": "audio",
        "confidence": 0.8,
        "noise_score": 0.01,
        "novelty_score": 0.1,
        "classification": "known",
    }
    prompt = "Evidence: " + json.dumps(
        {"scenario": "observed recognition evidence", "modalities": [modality]}
    )
    ref = {
        "classification": "known",
        "candidates": ["Example species"],
        "investigation_priority": 0.2,
        "explanation": "Only audio evidence.",
    }
    source = [{"scenario": "observed", "prompt": prompt, "completion": json.dumps(ref)}]
    lookup = {("audio", 0.8, 0.1, 0.01, "known"): ["id"]}

    def export(**changes):
        return {"prompt": prompt, "enhanced_completion": json.dumps({**ref, **changes})}

    assert verified_anchors(source, [export(investigation_priority=0.4)], lookup)[0] == [
        Anchor("id", 0.2, 0.4)
    ]
    for rows in (
        [export(classification="noise")],
        [export(candidates=[])],
        [export(), export()],
        [export(investigation_priority=2)],
        [export(explanation="Confirmed new species")],
    ):
        assert not verified_anchors(source, rows, lookup)[0]
    assert not verified_anchors(source, [export()], {k: ["x", "y"] for k in lookup})[0]
    source[0]["scenario"] = "synthetic"
    assert not verified_anchors(source, [export()], lookup)[0]


def test_challenges_never_accept_other_splits(monkeypatch):
    with pytest.raises(ValueError, match="training IDs"):
        list(challenges([], [({"split": "validation"}, None)]))

    def duplicate(*_args):
        return [({"group_id": "seen"}, None)]

    monkeypatch.setattr(experiment, "split_evidence", duplicate)
    with pytest.raises(ValueError, match="group"):
        experiment.load_split("test", {"seen"})


def test_calibration_uses_validation_retention_and_preserves_non_known():
    cases = [
        experiment.Case(view, "known", "known", True, i / 20, [])
        for view in experiment.VIEWS
        for i in range(20)
    ]
    cutoffs = experiment.calibrate(cases, None)
    assert all(v == 0.05 for v in cutoffs.values())
    assert sum(experiment.decide(c, None, cutoffs) == "known" for c in cases) == 57
    for outcome in ("unknown", "ambiguous", "noise"):
        case = experiment.Case("audio", "unknown", outcome, False, 0.0, [])
        assert experiment.decide(case, None, cutoffs) == outcome


def test_preference_input_excludes_truth():
    case = experiment.Case("paired", "known", "known", True, 0.9, [0] * len(experiment.FEATURES))
    positive = experiment.preference(case)
    case.correct = False
    case.kind = "mismatch"
    negative = experiment.preference(case)
    assert positive["prompt"] == negative["prompt"]
    assert positive["chosen"] == negative["rejected"]
    assert json.loads(negative["chosen"]) == {"decision": "review"}


def test_matched_priority_control():
    cases = [experiment.Case("audio", "known", "known", bool(n % 2), 0.5, [n]) for n in range(4)]
    extra = [(c, Anchor(str(i), i / 4, i / 4)) for i, c in enumerate(cases)]
    assert experiment.fit(cases, extra, "original") == experiment.fit(cases, extra, "enhanced")
