"""Create, adapt and export evidence-grounded biodiversity instruction data."""

import argparse
import fcntl
import json
import time

import numpy as np
from adaption import Adaption, APIConnectionError, APIStatusError
from dotenv import load_dotenv

from .config import MODELS, PROCESSED, ROOT, SEED
from .fusion import fuse
from .schemas import Candidate, ModalityEvidence

RUN_FILE = MODELS / "adaption_run.json"
SOURCE_FILE = MODELS / "adaption_source.jsonl"
OUTPUT_FILE = MODELS / "adapted_dataset.jsonl"
MODEL = "Qwen/Qwen3.5-4B"
BLUEPRINT = (
    "You are a biodiversity evidence reviewer. Preserve the numeric evidence, names and outcome constraints. "
    "Return a single valid JSON object with classification, candidates, investigation_priority and explanation. "
    "Ground every conclusion in supplied evidence. Never assert discovery of a new species or invent a location, "
    "habitat or observation. A potentially unfamiliar signal warrants review. Missing or conflicting modalities increase uncertainty. "
    "Synthetic cases describe simulated evidence, not confirmed field observations."
)


def client():
    load_dotenv(ROOT / ".env")
    return Adaption(timeout=90, max_retries=2)


def read_index(modality):
    filename = "audio_index.jsonl" if modality == "audio" else "vision_index.jsonl"
    return [json.loads(line) for line in (PROCESSED / filename).read_text().splitlines()]


def evidence_rows(modality, split="train"):
    stem = "audio" if modality == "audio" else "vision"
    rows = read_index(modality)
    result = np.load(MODELS / f"{stem}_{split}.npz")
    classes = json.loads((MODELS / f"{stem}_metrics.json").read_text())["classes"]
    evidence = []
    for position, index in enumerate(result["indices"]):
        row = rows[int(index)]
        # The generated training task incorporates only evidence, never hidden test labels.
        probabilities = result["probabilities"][position]
        classification = str(result["outcomes"][position])
        candidates = [
            Candidate(
                species=classes[i],
                confidence=float(probabilities[i]),
                modalities=[modality],
            )
            for i in np.argsort(probabilities)[::-1][:3]
            if probabilities[i] >= 0.025
        ]
        if classification == "noise":
            candidates = []
        item = ModalityEvidence(
            modality=modality,
            classification=classification,
            candidates=candidates,
            confidence=float(probabilities.max()),
            novelty_score=float(result["novelty"][position]),
            noise_score=float(result["noise"][position]),
            quality=0.75,
            notes=["Quality is a nominal case parameter for this instruction example."],
        )
        evidence.append((item, row))
    return evidence


def build_source():
    rng = np.random.default_rng(SEED)
    examples = {modality: evidence_rows(modality) for modality in ("audio", "image")}
    selected = []
    for items in examples.values():
        order = rng.permutation(len(items))[:650]
        selected.extend(([items[int(index)][0]], items[int(index)][1], False) for index in order)
    # Synthetic, controlled evidence cases exercise unknowns, missing signals and conflicts.
    for index in range(350):
        first, row = examples["audio"][int(rng.integers(len(examples["audio"])))]
        second, _ = examples["image"][int(rng.integers(len(examples["image"])))]
        if index % 3 == 0:
            simulated = first.model_copy(
                update={
                    "classification": "unknown",
                    "novelty_score": float(rng.uniform(0.72, 0.98)),
                    "noise_score": float(rng.uniform(0.01, 0.2)),
                    "confidence": float(rng.uniform(0.1, 0.35)),
                }
            )
            selected.append(([simulated], row, True))
        elif index % 3 == 1:
            selected.append(([first, second], row, True))
        else:
            simulated = second.model_copy(
                update={
                    "classification": "ambiguous",
                    "confidence": float(rng.uniform(0.12, 0.35)),
                    "quality": float(rng.uniform(0.1, 0.35)),
                }
            )
            selected.append(([simulated], row, True))
    with SOURCE_FILE.open("w") as output:
        for entries, row, synthetic in selected:
            prediction = fuse(
                entries, row.get("latitude"), row.get("longitude"), row.get("timestamp")
            )
            evidence = {
                "scenario": "simulated evidence" if synthetic else "observed recognition evidence",
                "modalities": [item.model_dump(exclude={"segments"}) for item in entries],
                "ecological_context": prediction.ecological_context,
            }
            completion = {
                "classification": prediction.classification,
                "candidates": [item.species for item in prediction.candidates],
                "investigation_priority": round(prediction.investigation_priority, 3),
                "explanation": prediction.explanation,
            }
            prompt = (
                "Review this biodiversity evidence. Return classification, candidate species, investigation priority from 0 to 1, and an evidence-based explanation as JSON. Evidence: "
                + json.dumps(evidence, separators=(",", ":"))
            )
            output.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "completion": json.dumps(completion, separators=(",", ":")),
                        "source": row["source"],
                        "scenario": "synthetic" if synthetic else "observed",
                    }
                )
                + "\n"
            )
    print(
        "Prepared",
        len(selected),
        "Adaption instruction rows from training evidence",
        flush=True,
    )
    return len(selected)


def state():
    return json.loads(RUN_FILE.read_text()) if RUN_FILE.exists() else {}


def save_state(value):
    lock = RUN_FILE.with_suffix(".lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        current = state()
        current.update(value)
        temporary = RUN_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps(current, indent=2, default=str))
        temporary.replace(RUN_FILE)
        fcntl.flock(handle, fcntl.LOCK_UN)


def wait_ingestion(api, dataset_id):
    for _ in range(120):
        status = api.datasets.get_status(dataset_id)
        if status.status == "failed":
            raise RuntimeError("Adaption dataset ingestion failed")
        if status.row_count is not None:
            return status.row_count
        time.sleep(5)
    raise TimeoutError("Adaption dataset ingestion is still running")


def adapt_data(api, launch=True):
    current = state()
    if not SOURCE_FILE.exists():
        build_source()
    if not current.get("source_dataset_id"):
        uploaded = api.datasets.upload_file(
            SOURCE_FILE, name="Beyond the Canopy — evidence review training data"
        )
        current["source_dataset_id"] = uploaded.dataset_id
        save_state(current)
    count = wait_ingestion(api, current["source_dataset_id"])
    print("Adaption ingested rows:", count, flush=True)
    if current.get("adapted_dataset_id"):
        return current
    params = {
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
        "recipe_specification": {
            "recipes": {
                "deduplication": True,
                "prompt_rephrase": True,
                "reasoning_traces": False,
            }
        },
        "brand_controls": {"blueprint": BLUEPRINT},
        "training_type": "instruction_dataset",
        "job_specification": {
            "max_rows": min(count, 1650),
            "idempotency_key": "canopy-evidence-v1",
        },
    }
    quote = api.datasets.adapt(current["source_dataset_id"], estimate=True, **params)
    current["estimated_credits"] = quote.estimated_credits_consumed
    current["estimated_minutes"] = quote.estimated_minutes
    save_state(current)
    print(
        "Adaption adaptation estimate:",
        quote.estimated_credits_consumed,
        "credits,",
        quote.estimated_minutes,
        "minutes",
        flush=True,
    )
    if not launch:
        return current
    run = api.datasets.adapt(current["source_dataset_id"], **params)
    current.update(
        {
            "adapted_dataset_id": run.dataset_id,
            "run_id": run.run_id,
            "adaptation_status": "running",
        }
    )
    save_state(current)
    print("Adaption adaptation run started:", run.run_id, flush=True)
    return current


def download_adapted(api):
    current = state()
    identifier = current["adapted_dataset_id"]
    if current.get("adaptation_status") != "succeeded":
        status = api.datasets.get_status(identifier)
        if status.status != "succeeded":
            raise RuntimeError("Adaptation has not completed")
    download = api.datasets.download(identifier, file_format="jsonl")
    content = download.read()
    # Some deployments use JSON containing a signed download URL.
    try:
        payload = json.loads(content)
        if isinstance(payload, list):
            content = b"\n".join(json.dumps(row).encode() for row in payload) + b"\n"
        if isinstance(payload, dict) and any(key in payload for key in ("url", "download_url")):
            import requests

            response = requests.get(payload.get("url") or payload["download_url"], timeout=120)
            response.raise_for_status()
            content = response.content
    except (ValueError, TypeError):
        pass
    rows = [json.loads(line) for line in content.decode("utf-8-sig").splitlines() if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Adaption export did not contain JSONL rows")
    temporary = OUTPUT_FILE.with_suffix(".part")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
    temporary.replace(OUTPUT_FILE)
    current = state()
    current["adapted_rows"] = len(rows)
    save_state(current)
    print("Adapted dataset exported:", current["adapted_rows"], "rows", flush=True)
    try:
        evaluation = api.datasets.get_evaluation(identifier)
        (MODELS / "adaption_data_evaluation.json").write_text(
            json.dumps(evaluation.model_dump(exclude_none=True), indent=2, default=str)
        )
    except (APIConnectionError, APIStatusError) as error:
        print("Adaption data quality report unavailable:", type(error).__name__, flush=True)
    from .evaluate_adaption import evaluate

    evaluate(adapted=False)
    evaluate(adapted=True)
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "estimate", "adapt", "download"])
    args = parser.parse_args()
    if args.action == "prepare":
        build_source()
        return
    api = client()
    if args.action == "estimate":
        adapt_data(api, False)
    elif args.action == "adapt":
        adapt_data(api, True)
    else:
        try:
            download_adapted(api)
        except Exception as exc:  # noqa: BLE001 - redact SDK errors at the CLI boundary
            code = getattr(exc, "status_code", None)
            raise SystemExit(
                f"Adaption export/evaluation failed: {type(exc).__name__} {code or ''}"
            ) from None


if __name__ == "__main__":
    main()
