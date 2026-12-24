"""Grounded Adaption-hosted scientific explanations for local inference results."""

import json
import os
from pathlib import Path
import re
import time
from datetime import UTC, datetime
from functools import lru_cache

from adaption import Adaption
from dotenv import load_dotenv

from .adaption_audit import MISSING, checks, decode
from .config import MODELS, ROOT
from .schemas import Prediction

HOSTED_MODEL = "gemma-4-26b-a4b-it"
INSTRUCTIONS = (
    "You are a biodiversity field scientist. Interpret the supplied classifier evidence only. "
    "Preserve the classification and species names exactly. Do not claim taxonomic discovery or fabricate physical evidence, habitats or locations. "
    "Unfamiliar observations are investigation candidates. Explain the observed evidence, uncertainty, missing modalities, or conflict. "
    "Return only a JSON object with classification and explanation. The explanation should contain two or three short sentences."
)


@lru_cache(maxsize=1)
def get_client():
    load_dotenv(ROOT / ".env")
    return Adaption(timeout=30, max_retries=1)


def adapted_examples(classification):
    """Pair the enhanced answer with its trusted original evidence, or skip it."""
    path = MODELS / "adapted_dataset.jsonl"
    source = MODELS / "adaption_source.jsonl"
    if not path.exists() or not source.exists():
        return []
    references = {}
    for line in source.read_text().splitlines():
        row = decode(line) or {}
        prompt = row.get("prompt")
        if isinstance(prompt, str):
            # An ambiguous join cannot establish the correct decision.
            references[prompt] = None if prompt in references else decode(row.get("completion"))
    results = []
    for line in path.read_text().splitlines():
        row = decode(line) or {}
        prompt = row.get("original_prompt") or row.get("prompt")
        ref = references.pop(prompt, None) if isinstance(prompt, str) else None
        if not ref or ref.get("classification") != classification or len(prompt) > 3500:
            continue
        names = ref.get("candidates")
        evidence = decode(prompt.partition("Evidence: ")[2]) or {}
        modalities = evidence.get("modalities")
        if (
            not isinstance(names, list)
            or not all(isinstance(n, str) and n.strip() for n in names)
            or not isinstance(modalities, list)
            or len(modalities) not in (1, 2)
        ):
            continue
        value = row.get("enhanced_completion")
        if isinstance(value, str):
            value = value.strip().removeprefix("```json").removesuffix("```").strip()
        completion = decode(value) or {}
        fields = checks(
            completion,
            classification,
            names,
            missing=len(modalities) == 1
            or bool(re.search(MISSING, str(ref.get("explanation", "")), re.IGNORECASE)),
            uncertain=classification in {"unknown", "ambiguous"},
            require_list=True,
        )
        if fields.pop("unsupported_claim") or not all(fields.values()):
            continue
        text = completion.get("explanation", completion.get("evidence_based_explanation"))
        if 15 <= len(text) <= 1600:
            results.append(
                {
                    "example_input": evidence,
                    "example_output": {"classification": classification, "explanation": text},
                }
            )
        if len(results) == 2:
            break
    return results


def grounded_text(prediction: Prediction, text: str):
    """Reject flagged claims and retain explicit limitations from the local evidence."""
    names = [c.species for c in prediction.candidates]
    single = len(prediction.modalities) == 1
    fields = checks(
        {"classification": prediction.classification, "explanation": text},
        prediction.classification,
        names,
        single,
        prediction.classification in {"ambiguous", "unknown"},
    )
    if fields["unsupported_claim"] or not fields["explanation_present"]:
        raise ValueError("Unsupported explanation")
    if single:
        sensor = prediction.modalities[0].modality
        other = "image|visual" if sensor == "audio" else "audio|acoustic"
        present = "audio|acoustic" if sensor == "audio" else "image|visual"
        if re.search(
            rf"\bonly (?:{other})\b|\b(?:{other})[ -]only\b|"
            rf"\b(?:no|without|missing) (?:{present})\b|"
            rf"\b(?:{present})(?: evidence| data)? (?:is )?(?:missing|unavailable|absent)\b",
            text,
            re.IGNORECASE,
        ):
            raise ValueError("Inconsistent modality")
        if not fields["missing_caveat_preserved"]:
            text += f" Only {sensor} evidence is available."
    if not fields["uncertainty_preserved"]:
        text += " The identification remains uncertain and needs review."
    if not fields["species_preserved"]:
        text += " The local model ranked " + ", ".join(names) + " as candidates for review."
    if len(text) > 1600:
        raise ValueError("Explanation exceeds length limit")
    return text


def explain(prediction: Prediction, use_adapted=False, *, diagnostics=None):
    start = time.monotonic()
    examples = adapted_examples(prediction.classification) if use_adapted else []
    context = prediction.model_dump(exclude={"explanation", "explanation_source"})
    # A bounded summary is sufficient for an explanatory model; segment evidence remains in the result.
    for modality in context["modalities"]:
        for key in ("global_matches", "zero_shot_hints", "corroboration_warning"):
            modality.pop(key, None)
        modality["segments"] = modality["segments"][:8]
    payload = {"evidence": context, "reference_examples": examples}
    record = {
        "time": datetime.now(UTC).isoformat(),
        "model": HOSTED_MODEL,
        "adapted_examples": len(examples),
        "accepted": False,
    }
    try:
        instructions = (
            INSTRUCTIONS
            + f" The required classification value is {prediction.classification!r}. If occurrence counts are zero or geographic context is missing, state that geographic plausibility remains undetermined."
        )
        result = None
        for attempt in range(2):
            response = get_client().responses.create(
                model=HOSTED_MODEL,
                instructions=instructions,
                input=json.dumps(payload),
                max_output_tokens=850,
                temperature=0.1,
            )
            text = response.output_text.strip()
            if diagnostics is not None:
                diagnostics["raw"] = text
            for position, character in enumerate(text):
                if character != "{":
                    continue
                try:
                    candidate, _ = json.JSONDecoder().raw_decode(text[position:])
                except ValueError:
                    continue
                if (
                    isinstance(candidate, dict)
                    and candidate.get("classification") == prediction.classification
                    and isinstance(candidate.get("explanation"), str)
                    and 15 <= len(candidate["explanation"]) <= 1600
                ):
                    result = candidate
                    break
            if result is not None:
                break
        if result is None:
            raise ValueError("Response did not preserve the evidence decision")
        explanation = grounded_text(prediction, result["explanation"])
        record["local_evidence_added"] = explanation != result["explanation"]
        prediction.explanation = explanation
        prediction.explanation_source = (
            "Adaption hosted model + adapted training examples"
            if examples
            else "Adaption hosted model, grounded on local evidence"
        )
        if record["local_evidence_added"]:
            prediction.explanation_source += " + local evidence checks"
        record["accepted"] = True
    except Exception as exc:  # noqa: BLE001 - preserve local fallback on SDK failures
        record["failure"] = type(exc).__name__
    record["duration_seconds"] = round(time.monotonic() - start, 2)
    if diagnostics is not None:
        diagnostics.update(record)
    log_dir = Path(os.environ.get("BIOMATRIX_LOG_DIR", MODELS))
    with (log_dir / "adaption_inference.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    return prediction
