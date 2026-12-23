"""Fit score calibration on validation, freeze the mapping, then audit the test split."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .batch import offline
from .confidence import CALIBRATION, HEADS, estimate, fingerprint, logit
from .config import MODELS, SEED
from .evaluate import split_evidence
from .evaluate_acoustic import interval
from .train_calls import session


def accepted(rows, split):
    """Count false accepts of noise and unfamiliar examples as mistakes."""
    if any(r["split"] != split for r, _ in rows):
        raise ValueError("Unexpected split for calibration")
    examples = [
        (
            e.candidates[0].confidence,
            r["kind"] == "known" and e.candidates[0].species in r["labels"],
            session(r),
        )
        for r, e in rows
        if e.classification == "known" and e.candidates
    ]
    if not examples:
        raise ValueError("No accepted species to calibrate")
    return tuple(map(np.asarray, zip(*examples, strict=True)))


def fit(scores, hits):
    model = LogisticRegression(random_state=SEED, max_iter=1000)
    model.fit([[logit(x)] for x in scores], hits)
    return {"slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}


def metrics(scores, hits):
    scores = np.asarray(scores)
    error = scores - hits
    bins = np.minimum((scores * 10).astype(int), 9)
    return {
        "brier": float(np.mean(error**2)),
        "ece": float(np.abs(np.bincount(bins, weights=error)).sum() / len(hits)),
        "mean_score": float(scores.mean()),
    }


def summary(scores, hits, groups, mapped):
    errors = (np.asarray(mapped) - hits) ** 2 - (scores - hits) ** 2
    return {
        "examples": len(hits),
        "groups": len(set(groups)),
        "correct": int(hits.sum()),
        "accuracy": float(hits.mean()),
        "raw": metrics(scores, hits),
        "calibrated": metrics(mapped, hits),
        "brier_change_95": interval(errors, groups),
    }


def develop(rows):
    scores, hits, groups = accepted(rows, "validation")
    oof = np.zeros(len(hits))
    for tr, va in GroupKFold(5).split(scores, groups=groups):
        fold = fit(scores[tr], hits[tr])
        oof[va] = [estimate(x, fold) for x in scores[va]]
    report = summary(scores, hits, groups, oof)
    fitted = fit(scores, hits)
    active = fitted["slope"] > 0 and report["calibrated"]["brier"] < report["raw"]["brier"]
    return {
        **fitted,
        "examples": len(hits),
        "groups": len(set(groups)),
        "passed_validation": active,
    }, report


def audit(validation, test, mapping):
    for key in (session, lambda r: r["id"]):
        if {key(r) for r, _ in validation} & {key(r) for r, _ in test}:
            raise ValueError("Validation and test overlap")
    scores, hits, groups = accepted(test, "test")
    return summary(scores, hits, groups, [estimate(x, mapping) for x in scores])


def main():
    if json.loads((MODELS / "vision_selection.json").read_text())["prefix"] not in (
        "dino",
        "bioclip2",
    ):
        raise ValueError("Expected DINOv2 or BioCLIP-2 visual classifier")
    mapping = {}
    reports = {}
    validation = {}
    for modality in HEADS:
        validation[modality] = split_evidence(modality, "validation")
        entry, cv = develop(validation[modality])
        mapping[modality] = {**entry, "head_sha256": fingerprint(modality)}
        reports[modality] = {"validation_group_oof": cv}
    for modality in HEADS:
        reports[modality]["fit"] = mapping[modality]
        reports[modality]["test"] = audit(
            validation[modality], split_evidence(modality, "test"), mapping[modality]
        )
    # Only the acoustic mapping is used by the investigation view.
    CALIBRATION.write_text(
        json.dumps({"audio": mapping["audio"]}, indent=2, allow_nan=False) + "\n"
    )
    result = json.dumps(reports, indent=2, allow_nan=False)
    (MODELS / "species_confidence_evaluation.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
