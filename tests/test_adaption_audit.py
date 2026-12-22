import json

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
