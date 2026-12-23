"""Prepare and launch one compact AutoScientist fine-tuning experiment."""

import argparse
import json
import tarfile
import time

from adaption import APIConnectionError, APIStatusError

from .adaption_pipeline import SOURCE_FILE, client, save_state, state
from .config import MODELS

SMALL_MODEL = "Qwen/Qwen3.5-2B"


def wait_ready(api, dataset_id, attempts=120):
    for _ in range(attempts):
        status = api.datasets.get_status(dataset_id)
        if status.status == "succeeded":
            return status
        if status.status == "failed":
            raise RuntimeError("AutoScientist source dataset failed ingestion")
        time.sleep(5)
    raise TimeoutError("AutoScientist source dataset is not ready")


def prepare(api):
    current = state()
    if current.get("adaptation_status") == "succeeded" and current.get("adapted_rows", 0) >= 1000:
        identifier = current["adapted_dataset_id"]
        current["training_dataset_type"] = "adapted"
    else:
        # The raw-data training path runs independently while the full adaptation process completes.
        identifier = current.get("raw_training_dataset_id")
        if not identifier:
            upload = api.datasets.upload_file(
                SOURCE_FILE,
                name="Beyond the Canopy — AutoScientist training",
                processing_mode="raw",
                column_mapping={"prompt": "prompt", "completion": "completion"},
            )
            identifier = upload.dataset_id
            current["raw_training_dataset_id"] = identifier
            save_state(current)
        wait_ready(api, identifier)
        current = state()
        current["training_dataset_type"] = "raw evidence instructions"
    current["training_dataset_id"] = identifier
    save_state(current)
    recommendation = api.autoscientist.recommend_hyperparams(
        dataset_id=identifier,
        model=SMALL_MODEL,
        augmentation_domain_rows=0,
        augmentation_general_rows=0,
    )
    (MODELS / "adaption_training_recommendation.json").write_text(
        json.dumps(recommendation.model_dump(exclude_none=True), indent=2, default=str)
    )
    print(
        "AutoScientist recommendation:",
        recommendation.model_dump(exclude_none=True),
        flush=True,
    )
    return identifier


def launch(api):
    current = state()
    if current.get("training_run_id"):
        print("Existing training run", current["training_run_id"], flush=True)
        return
    identifier = current.get("training_dataset_id") or prepare(api)
    run = api.autoscientist.create(
        dataset_id=identifier,
        model=SMALL_MODEL,
        training_method="instruction",
        max_iterations=1,
        augmentation_domain_rows=0,
        augmentation_general_rows=0,
        hyperparams={"training_type": "lora"},
        idempotency_key="canopy-evidence-qwen2b-v1",
    )
    current = state()
    current.update(
        {
            "training_run_id": run.id,
            "training_status": run.status,
            "training_model": SMALL_MODEL,
        }
    )
    save_state(current)
    print("AutoScientist training launched:", run.id, run.status, flush=True)


def monitor(api):
    current = state()
    run_id = current["training_run_id"]
    while True:
        try:
            run = api.autoscientist.get(run_id)
        except APIConnectionError:
            print("AutoScientist status temporarily unavailable; retrying", flush=True)
            time.sleep(45)
            continue
        except APIStatusError as error:
            if error.status_code < 500 and error.status_code != 429:
                raise
            print("AutoScientist status temporarily unavailable; retrying", flush=True)
            time.sleep(45)
            continue
        current = state()
        current["training_status"] = run.status
        save_state(current)
        details = run.model_dump(exclude_none=True)
        (MODELS / "adaption_training_status.json").write_text(
            json.dumps(details, indent=2, default=str)
        )
        print("AutoScientist status:", run.status, flush=True)
        if run.status in ("failed", "cancelled", "canceled"):
            return
        if run.status == "succeeded" and run.download_available:
            checkpoint = MODELS / "adaption_checkpoint.tar.gz"
            if not checkpoint.exists():
                temporary = checkpoint.with_suffix(".part")
                with api.autoscientist.with_streaming_response.download(run_id) as response:
                    response.stream_to_file(temporary)
                if not tarfile.is_tarfile(temporary):
                    raise ValueError("AutoScientist checkpoint export is not a valid archive")
                temporary.replace(checkpoint)
            current = state()
            current["checkpoint_path"] = str(checkpoint)
            current["training_best_win_rate"] = run.best_win_rate
            save_state(current)
            print("AutoScientist checkpoint saved:", checkpoint, flush=True)
            return
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "launch", "monitor"])
    args = parser.parse_args()
    api = client()
    {"prepare": prepare, "launch": launch, "monitor": monitor}[args.action](api)
