import json

import pytest

from src.adaption_audit import audit, checks


def test_audit_recovers_fences_and_matches_by_prompt():
    original = {
        "classification": "unknown",
        "candidates": ["Genus species"],
        "explanation": "Only audio. Uncertain.",
    }
    source = [json.dumps({"prompt": p, "completion": json.dumps(original)}) for p in ["a", "b"]]
    enhanced = {
        "classification": "unknown",
        "candidate_species": original["candidates"],
        "evidence_based_explanation": original["explanation"],
    }
    exported = [
        json.dumps(
            {"prompt": "b", "enhanced_completion": "```json\n" + json.dumps(enhanced) + "\n```"}
        ),
        json.dumps({"prompt": "a", "enhanced_completion": "{}"}),
    ]
    r = audit(source, exported)
    assert r["matched"] == r["recoverable"] == 2
    assert r["export_valid"] == r["classification_preserved"] == r["species_preserved"] == 1
    assert r["missing_retained"] == r["uncertainty_retained"] == 1
    assert audit(source)["status"] == "export unavailable"


def test_audit_rejects_invented_claims():
    assert not checks("bad", "noise", [])["json_valid"]
    r = checks(
        {
            "classification": "known",
            "candidates": ["Genus other"],
            "explanation": "Confirmed new species",
        },
        "ambiguous",
        ["Genus species"],
        True,
        True,
    )
    assert r["unsupported_claim"]
    assert not any(
        r[k]
        for k in (
            "classification_preserved",
            "species_preserved",
            "uncertainty_preserved",
            "missing_caveat_preserved",
        )
    )


def test_modality_caveat_distinct_from_location():
    def retained(text):
        return checks({"classification": "noise", "explanation": text}, "noise", [], missing=True)[
            "missing_caveat_preserved"
        ]

    assert retained("Visual modalities are missing.")
    assert not retained("Missing geographic context.")


def test_guard_preserves_caveats_and_candidates():
    from types import SimpleNamespace

    import pytest

    from src.adaption_explain import grounded_text

    prediction = SimpleNamespace(
        classification="unknown",
        modalities=[SimpleNamespace(modality="image")],
        candidates=[SimpleNamespace(species="Genus species")],
    )
    result = grounded_text(prediction, "Several low scores.")
    assert "Only image" in result and "uncertain" in result and "Genus species" in result
    assert grounded_text(prediction, result) == result
    for text in (
        "Confirmed new species",
        "Only audio was available.",
        "Image evidence is missing.",
        "The Genus other call.",
        "",
    ):
        with pytest.raises(ValueError):
            grounded_text(prediction, text)


def test_adapted_examples_join_source_and_require_caveats(monkeypatch, tmp_path):
    from src import adaption_explain

    monkeypatch.setattr(adaption_explain, "MODELS", tmp_path)
    prompt = 'Evidence: {"modalities":[{"modality":"audio"}]}'
    ref = {
        "classification": "unknown",
        "candidates": ["Genus species"],
        "explanation": "Uncertain. Only audio evidence.",
    }
    path = tmp_path / "adapted_dataset.jsonl"
    (tmp_path / "adaption_source.jsonl").write_text(
        json.dumps({"prompt": prompt, "completion": ref})
    )
    for patch in (
        {"classification": "known"},
        {"candidates": []},
        {"explanation": "This candidate is uncertain."},
    ):
        path.write_text(json.dumps({"prompt": prompt, "enhanced_completion": {**ref, **patch}}))
        assert not adaption_explain.adapted_examples("unknown")
    path.write_text(
        json.dumps({"prompt": prompt, "enhanced_completion": ref, "enhanced_prompt": "ignored"})
    )
    examples = adaption_explain.adapted_examples("unknown")
    assert len(examples) == 1 and "ignored" not in json.dumps(examples)
    assert not adaption_explain.adapted_examples("known")


def test_adaption_synthetic_v2_explanations_pass_all_audit_checks(empty_occurrence_sample):
    from src.adaption_synthetic_v2 import _grounded_explanation
    from src.fusion import fuse
    from src.schemas import Candidate, ModalityEvidence

    a_known = ModalityEvidence(
        modality="audio",
        classification="known",
        candidates=[Candidate(species="Psilopogon viridis", confidence=0.72, modalities=["audio"])],
        confidence=0.72,
        novelty_score=0.12,
        noise_score=0.05,
        quality=0.80,
    )
    i_conflict = ModalityEvidence(
        modality="image",
        classification="known",
        candidates=[Candidate(species="Muntiacus muntjak", confidence=0.91, modalities=["image"])],
        confidence=0.91,
        novelty_score=0.10,
        noise_score=0.02,
        quality=0.80,
    )
    pred = fuse([a_known, i_conflict])
    assert pred.conflict is True and pred.classification == "ambiguous"
    text = _grounded_explanation(pred, [a_known, i_conflict], "multimodal_conflict")
    res = checks(
        {
            "classification": pred.classification,
            "candidates": [c.species for c in pred.candidates],
            "explanation": text,
        },
        pred.classification,
        [c.species for c in pred.candidates],
        missing=False,
        uncertain=True,
        require_list=True,
    )
    assert res["json_valid"] and res["classification_preserved"] and res["species_preserved"]
    assert res["uncertainty_preserved"] and not res["unsupported_claim"]
    assert "conflict" in text.lower()


def test_adaption_synthetic_v2_promote_decisive_and_saved_artifact_invariants():
    from src.adaption_synthetic_v2 import OUT_AUDIT, OUT_JSONL, _promote_decisive
    from src.fusion import GATE, decisive
    from src.schemas import Candidate, ModalityEvidence

    # Unit check: _promote_decisive aligns modality confidence and lead candidate confidence
    weak_img = ModalityEvidence(
        modality="image",
        classification="known",
        candidates=[
            Candidate(species="Muntiacus muntjak", confidence=0.49, modalities=["image"]),
            Candidate(species="Rusa unicolor", confidence=0.45, modalities=["image"]),
        ],
        confidence=0.49,
        novelty_score=0.10,
        noise_score=0.02,
        quality=0.80,
    )
    strong_img = _promote_decisive(weak_img, 0.7512, GATE[3])
    assert strong_img.confidence == strong_img.candidates[0].confidence == pytest.approx(0.7512)
    assert decisive(strong_img, *GATE[2:]) is True

    # Saved artifact check (skipped on source-only checkout)
    if not (OUT_JSONL.exists() and OUT_AUDIT.exists()):
        pytest.skip("Requires generated models/adaption_synthetic_v2 artifacts")
    rows = [json.loads(line) for line in OUT_JSONL.read_text().splitlines() if line.strip()]
    audit = json.loads(OUT_AUDIT.read_text())
    assert len(rows) == 200
    assert len({r["prompt"] for r in rows}) == 200
    assert audit["unique_prompts"] == 200
    assert audit["conflict_both_decisive"] == 60
    assert audit["conflict_candidate_confidence_consistent"] == 60
    conflicts = [r for r in rows if r["metadata"]["category"] == "multimodal_conflict"]
    assert len(conflicts) == 60
    for rec in conflicts:
        ev_json = json.loads(rec["prompt"].split("Evidence: ", 1)[1])
        mods = [ModalityEvidence(**m) for m in ev_json["modalities"]]
        assert len(mods) == 2
        assert abs(mods[0].confidence - mods[0].candidates[0].confidence) < 1e-6
        assert abs(mods[1].confidence - mods[1].candidates[0].confidence) < 1e-6
        assert decisive(mods[0], *GATE[:2]) is True
        assert decisive(mods[1], *GATE[2:]) is True
