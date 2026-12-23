"""Compare a fixed-weight addition of AnimalCLAP focal recordings on validation only."""

import json
from collections import Counter

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import collect_animalclap as corpus
from scripts.collect_field_frogs import OUT as FROGS

from .acoustic import score_windows
from .animalclap import OUT, rank_metrics
from .audio_expansion import EXPERIMENT, pcm_digest
from .audio_integrity import quarantine
from .audio_transfer import inputs, training_features
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .config import MODELS
from .features import decode_audio
from .field_audio import OUT as FIELD
from .field_audio import prior_hashes
from .field_transfer import weak_bag
from .open_set import classification_metrics
from .perch import OUT as PERCH
from .perch import PerchEncoder
from .train_calls import load_inputs, session_splits
from .train_screened import fit_ridge_classifier


def verify_inventory(records, plan, prior):
    planned = {r["id"]: r for r in plan}
    seen = set(prior)
    for r in records:
        key = r["id"]
        if (
            key not in planned
            or not key.isdigit()
            or any(r[k] != v for k, v in planned.pop(key).items())
        ):
            raise ValueError("Recording is outside the fixed selection")
        if r["pcm_sha256"] in seen:
            raise ValueError("Repeated audio in training addition")
        seen.add(r["pcm_sha256"])


def verified_records():
    records = json.loads((corpus.OUT / "inventory.json").read_text())
    plan = corpus.selection()
    if plan != json.loads((corpus.OUT / "plan.json").read_text()):
        raise ValueError("Changed AnimalCLAP selection")
    # Reuse the field audit's PCM fingerprints. Never score the locked Type B holdout.
    prior = prior_hashes()
    field = json.loads((FIELD / "report.json").read_text())
    prior.update(r["pcm_sha256"] for r in field["checks"].values())
    prior.update(
        pcm_digest(FROGS / key) for key in json.loads((FROGS / "inventory.json").read_text())
    )
    verify_inventory(records, plan, prior)
    if not records or any(pcm_digest(corpus.OUT / r["id"]) != r["pcm_sha256"] for r in records):
        raise ValueError("Empty or changed AnimalCLAP sample")
    return records, len(prior)


class PerchBags:
    """Use the same top-two pooling protocol for Perch and BirdNET."""

    def __init__(self, classes, device):
        self.model = PerchEncoder(classes, device=device)

    def encode(self, windows, sample_rate):
        if sample_rate != 32000:
            raise ValueError("Expected 32 kHz audio")
        return self.model.encode(windows)[:2]


def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows, classes = load_inputs()
    records, prior = verified_records()
    print("Verified", len(records), "new recordings against", prior, "waveforms", flush=True)
    info = json.loads((MODELS / "birdnet_screened/birdnet_metrics.json").read_text())
    split = quarantine(rows, session_splits(rows), info["quarantined_files"])
    train = np.flatnonzero((split == "train") & [r["kind"] == "known" for r in rows])
    val = np.flatnonzero(split == "validation")
    extra_rows = list(map(json.loads, (EXPERIMENT / "manifest.jsonl").read_text().splitlines()))
    extra_train = [i for i, r in enumerate(extra_rows) if r["split"] == "train"]
    report = {
        "previous_waveforms": prior,
        "files": len(records),
        "species": dict(Counter(r["species"] for r in records)),
        "scope": "Validation only. File labels are weak, pooled once per recording. No production changes.",
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for method, main_path, extra_path in [
        ("birdnet", MODELS / "birdnet_features_mapped.npz", EXPERIMENT / "features.npz"),
        ("perch", PERCH / "original.npz", PERCH / "expansion.npz"),
    ]:
        base = inputs(rows, classes, main_path)
        valid = base.subset(val)
        y = np.array([[s == r["species"] for s in classes] for r in records])
        extra = training_features(inputs(extra_rows, classes, extra_path).subset(extra_train))
        if method == "birdnet":
            encoder = BirdnetEncoder(device, classes, BIRDNET_ALIASES)
            bundle = joblib.load(MODELS / "birdnet_screened/birdnet_transfer.joblib")
        else:
            encoder = PerchBags(classes, "cpu")
        x = []
        for record, target in zip(records, y, strict=True):
            samples = decode_audio(
                corpus.OUT / record["id"], sample_rate_target=32000, local_only=True
            )
            x.append(weak_bag(encoder, samples, target))
        pooled = (np.vstack([extra["focal"][0], x]), np.vstack([extra["focal"][1], y]))
        kinds = np.array([r["kind"] for r in valid.rows])
        known = kinds == "known"
        report[method] = {}
        for arm, weak in [("original", extra["focal"]), ("expanded", pooled)]:
            head = fit_ridge_classifier(base.x[train], base.y[train], (extra["strong"], weak))
            scores = head.predict_proba(valid.x)
            result = {"ridge_only": rank_metrics(scores[known], valid.y[known])}
            if method == "birdnet":
                if arm == "original":
                    np.testing.assert_allclose(
                        scores, bundle["classifier"].predict_proba(valid.x), rtol=1e-5, atol=1e-6
                    )
                scores, noise, _, _ = score_windows(
                    {**bundle, "classifier": head},
                    valid.prior,
                    valid.x,
                    valid.context,
                    encoder.matched,
                )
                result["screened"] = classification_metrics(
                    scores,
                    valid.x,
                    noise,
                    valid.y,
                    kinds,
                    classes,
                    bundle["prototypes"],
                    bundle["calibration"],
                    True,
                    bundle["novelty_model"],
                    valid.context,
                )
            report[method][arm] = result
            print(
                method,
                arm,
                result["ridge_only"],
                result.get("screened", {}).get("known_top1_accuracy"),
                flush=True,
            )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        run()
