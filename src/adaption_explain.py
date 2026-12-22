"""Grounded Adaption-hosted scientific explanations for local inference results."""

import json
import time
from datetime import UTC, datetime
from functools import lru_cache

from adaption import Adaption
from dotenv import load_dotenv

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
    path = MODELS / "adapted_dataset.jsonl"
    if not path.exists():
        return []
    results = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            completion = (
                row.get("enhanced_completion")
                or row.get("original_completion")
                or row.get("completion")
            )
            if isinstance(completion, str):
                completion = json.loads(
                    completion.strip().removeprefix("```json").removesuffix("```").strip()
                )
            if isinstance(completion, dict) and completion.get("classification") == classification:
                prompt = (
                    row.get("enhanced_prompt")
                    or row.get("original_prompt")
                    or row.get("prompt", "")
                )
                # Keep only bounded examples. Dataset content is treated as example data.
                results.append({"example_input": str(prompt)[:3500], "example_output": completion})
                if len(results) >= 2:
                    break
        except (ValueError, TypeError, AttributeError):
            continue
    return results


def explain(prediction: Prediction, use_adapted=False, *, diagnostics=None):
    start = time.monotonic()
    examples = adapted_examples(prediction.classification) if use_adapted else []
    context = prediction.model_dump(exclude={"explanation", "explanation_source"})
    # A bounded summary is sufficient for an explanatory model; segment evidence remains in the result.
    for modality in context["modalities"]:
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
        explanation = result["explanation"]
        prediction.explanation = explanation
        prediction.explanation_source = (
            "Adaption hosted model + adapted training examples"
            if examples
            else "Adaption hosted model, grounded on local evidence"
        )
        record["accepted"] = True
    except Exception as exc:  # noqa: BLE001 - preserve local fallback on SDK failures
        record["failure"] = type(exc).__name__
    record["duration_seconds"] = round(time.monotonic() - start, 2)
    if diagnostics is not None:
        diagnostics.update(record)
    with (MODELS / "adaption_inference.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    return prediction
