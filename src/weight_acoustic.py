"""Refit only the local classifier and freeze every other targeted model component."""

import json

import joblib
import numpy as np
import torch
from sklearn import config_context
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .acoustic import score_windows
from .config import MODELS
from .evaluate_acoustic import extra_rows, interval, recording_features
from .train_acoustic import species_summary
from .train_calls import load_inputs, session
from .validate_targeted import inputs, session_weights, timing_weights

OUT = MODELS / "acoustic_targeted"


def refit(bundle, x, y, weights):
    with config_context(enable_metadata_routing=True):
        classifier = clone(bundle["classifier"])
        classifier[-1].estimator.set_fit_request(sample_weight=True)
        classifier.fit(x, y, sample_weight=weights)
    return {**bundle, "classifier": classifier}


def evaluate(models, rows, device):
    model = models["targeted"]
    p, x, c, d, matched, _ = recording_features(rows, model, device)
    truth = np.array([[n in r["labels"] for n in model["classes"]] for r in rows])
    groups = np.array([session(r) for r in rows])
    threshold = model["calibration"]["species_threshold"]
    report = {}
    for name, bundle in models.items():
        scores, _, _, outcomes = score_windows(bundle, p, x, c, matched, d)
        hits = truth[np.arange(len(rows)), scores.argmax(1)].astype(int)
        if name == "targeted":
            base, gate = hits, outcomes
        if not np.array_equal(gate, outcomes):
            raise ValueError("Decision policy changed during the ranking experiment")
        report[name] = {
            **species_summary(scores, truth, groups, threshold),
            "known_windows": len(rows),
            "correct": int(hits.sum()),
            "accepted_correct": int(hits[np.asarray(outcomes) == "known"].sum()),
            "change_vs_targeted_95pct": interval(hits - base, groups),
        }
    return report


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = joblib.load(OUT / "birdnet_transfer.joblib")
    audit = json.loads((OUT / "timing.json").read_text())
    train, classes, x, y, _ = inputs()
    if classes != bundle["classes"] or bundle["local_weight"] == 0:
        raise ValueError("Expected a targeted classifier with nonzero local weight")
    with np.load(OUT / "birdnet_train.npz") as saved:
        ids = set(saved["ids"])
        if any(r["id"] not in ids or r["split"] != "train" for r in train):
            raise ValueError("Classifier training manifest differs from the targeted run")
    # The fitted pipeline normalizes embeddings before the local classifier.
    weights = session_weights([session(r) for r in train])
    timing = timing_weights(train, np.arange(len(train)), audit)
    models = {
        "targeted": bundle,
        "balanced": refit(bundle, x, y, weights),
        "timing": refit(bundle, x, y, timing),
    }
    original, _ = load_inputs()
    report = {}
    for part in ("validation", "test", "external"):
        rows = (
            extra_rows(classes)
            if part == "external"
            else [r for r in original if r["split"] == part]
        )
        known = [r for r in rows if r["kind"] == "known"]
        if {session(r) for r in known} & {session(r) for r in train}:
            raise ValueError("Evaluation session appears in training")
        report[part] = evaluate(models, known, device)
        print(part, {n: v["correct"] for n, v in report[part].items()}, flush=True)
    (OUT / "weighting.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
