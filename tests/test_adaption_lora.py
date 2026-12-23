"""Unit tests for Qwen 3.5 2B base vs Adaption LoRA scoring and zero-leakage checks."""

import json

from src.evaluate_adaption_lora import (
    build_prompt,
    expected_completion,
    extract_json_object,
    paired_bootstrap_diff,
    score_response,
    summarize_records,
)
from src.schemas import Candidate, ModalityEvidence, Prediction


def _sample_case(*, conflict=False, single=True, classification="unknown"):
    audio = ModalityEvidence(
        modality="audio",
        classification=classification,
        candidates=[Candidate(species="Pycnonotus jocosus", confidence=0.42, modalities=["audio"])]
        if classification != "noise"
        else [],
        confidence=0.42 if classification != "noise" else 0.02,
        novelty_score=0.82 if classification == "unknown" else 0.1,
        noise_score=0.95 if classification == "noise" else 0.05,
        quality=0.8,
    )
    modalities = [audio]
    if not single:
        modalities.append(
            ModalityEvidence(
                modality="image",
                classification="known",
                candidates=[
                    Candidate(species="Panthera tigris", confidence=0.91, modalities=["image"])
                ],
                confidence=0.91,
                novelty_score=0.05,
                noise_score=0.01,
                quality=0.85,
            )
        )
    pred = Prediction(
        classification="ambiguous" if conflict else classification,
        candidates=modalities[0].candidates
        if single
        else [modalities[0].candidates[0], modalities[1].candidates[0]],
        confidence=0.42,
        novelty_score=0.82 if classification == "unknown" else 0.1,
        noise_score=0.05,
        investigation_priority=0.712,
        conflict=conflict,
        modalities=modalities,
        ecological_context=[],
        explanation="The biological signal differs from reference patterns; retain as an unfamiliar pattern for review. Only audio evidence is available."
        if single
        else "Audio and image models disagree on the leading species candidate; conflict increases uncertainty.",
    )
    return {
        "case_id": "unit:test",
        "cohort": "canonical_8",
        "sample_ids": ["unit:1"],
        "group_ids": ["unit:g1"],
        "modalities": [m.modality for m in modalities],
        "synthetic": not single,
        "conflict": conflict,
        "prediction": pred,
        "prompt": build_prompt(pred, synthetic=not single),
        "reference": expected_completion(pred),
    }


def test_extract_json_strict_fenced_and_embedded():
    obj, strict, rec = extract_json_object('{"classification":"known"}')
    assert obj == {"classification": "known"} and strict and rec

    obj, strict, rec = extract_json_object('```json\n{"classification":"known"}\n```')
    assert obj == {"classification": "known"} and not strict and rec

    obj, strict, rec = extract_json_object('Here is the JSON: {"classification":"noise"} thanks')
    assert obj == {"classification": "noise"} and not strict and rec

    obj, strict, rec = extract_json_object("no json at all")
    assert obj is None and not strict and not rec

    # Truncated outer JSON containing an inner candidate object must NOT count as valid
    truncated = '```json\n{"classification": "unknown", "candidate_species": [{"species": "A", "confidence": 0.2}'
    obj, strict, rec = extract_json_object(truncated)
    assert obj is None and not strict and not rec


def test_score_response_exact_and_hallucination_and_conflict():
    case = _sample_case(conflict=False, single=True, classification="unknown")
    good = json.dumps(
        {
            "classification": "unknown",
            "candidates": ["Pycnonotus jocosus"],
            "investigation_priority": 0.72,
            "explanation": "Unfamiliar acoustic pattern needs review; only audio evidence is available.",
        }
    )
    scored = score_response(case, good)
    assert scored["strict_json_valid"]
    assert scored["schema_exact"]
    assert scored["classification_preserved"]
    assert scored["species_preserved"]
    assert scored["uncertainty_preserved"]
    assert scored["missing_caveat_preserved"]
    assert not scored["unsupported_claim"]
    assert not scored["modality_contradiction"]
    assert scored["all_strict_checks"]
    assert scored["grounded_guard_accepted"]
    assert scored["priority_within_0_05"]

    bad_mod = json.dumps(
        {
            "classification": "unknown",
            "candidates": ["Pycnonotus jocosus"],
            "investigation_priority": 0.20,
            "explanation": "Confirmed new species! Only image evidence is available.",
        }
    )
    bad_scored = score_response(case, bad_mod)
    assert bad_scored["unsupported_claim"]
    assert bad_scored["modality_contradiction"]
    assert not bad_scored["all_content_checks"]
    assert not bad_scored["grounded_guard_accepted"]

    conflict_case = _sample_case(conflict=True, single=False, classification="known")
    no_conflict_note = json.dumps(
        {
            "classification": "ambiguous",
            "candidates": ["Pycnonotus jocosus", "Panthera tigris"],
            "investigation_priority": 0.71,
            "explanation": "Identification is uncertain and needs review.",
        }
    )
    c_scored = score_response(conflict_case, no_conflict_note)
    assert not c_scored["conflict_caveat_preserved"]
    assert not c_scored["all_content_checks"]


def test_summarize_and_bootstrap():
    case = _sample_case(conflict=False, single=True, classification="unknown")
    raw = json.dumps(case["reference"])
    rec = {
        "modalities": ["audio"],
        "expected_classification": "unknown",
        "conflict": False,
        "latency_seconds": 1.0,
        "generated_tokens": 50,
        "scores": score_response(case, raw),
    }
    summary = summarize_records([rec, rec])
    assert summary["count"] == 2
    assert summary["rates"]["all_strict_checks"] == 1.0
    assert summary["priority"]["mae"] == 0.0
    ci = paired_bootstrap_diff([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])
    assert ci["delta"] == 1.0 and ci["ci95_low"] == 1.0
