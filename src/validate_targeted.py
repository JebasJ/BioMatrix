"""Compare frozen BirdNET embedding classifiers on identical held-out Western Ghats sites."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from scripts.collect_targeted_audio import TARGETS

from .config import MODELS, SEED
from .evaluate_acoustic import interval
from .targeted_audio import FOLDER, load_rows
from .train_calls import load_inputs, session, session_splits


def site(row):
    group = session(row)
    return group.rsplit(":", 1)[0] if group.startswith("ghats:") else group


def site_folds(sites, reference):
    """Additional training examples from the held-out sites are never eligible."""
    indices = np.flatnonzero(reference)
    for _, test in GroupKFold(n_splits=5).split(indices, groups=sites[indices]):
        held = indices[test]
        train = np.flatnonzero(~np.isin(sites, sites[held]))
        yield train, held


def session_weights(groups):
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[ids]
    return weights / weights.mean()


def timing_weights(rows, train, audit):
    """Keep every training example and downweight weak alignment by a factor of four."""
    weights = session_weights([session(rows[i]) for i in train])
    for j, i in enumerate(train):
        row = rows[i]
        if row["source"].startswith("Western Ghats"):
            recording = audit["files"][Path(row["path"]).name]
            rank = recording["alignment_percentile"]
            if rank is not None and rank < audit["cutoff"]:
                weights[j] *= 0.25
    return weights / weights.mean()


def predict(x, y, train, held, weights):
    scores = []
    for label in y[train].T:
        if not label.any() or label.all():
            raise ValueError("A training fold lacks positive or negative examples for a species")
        model = LogisticRegression(
            alpha=0.1, class_weight="balanced", max_iter=300, random_state=SEED
        )
        model.fit(x[train], label, sample_weight=weights)
        scores.append(model.predict_proba(x[held])[:, 1])
    return np.stack(scores, axis=1)


def inputs():
    rows, classes = load_inputs()
    keep = np.array([r["kind"] == "known" for r in rows]) & (session_splits(rows) == "train")
    extra = load_rows()
    with (
        np.load(MODELS / "birdnet_features_mapped.npz") as old,
        np.load(FOLDER / "features.npz") as new,
    ):
        if new["classes"].tolist() != classes or new["ids"].tolist() != [r["id"] for r in extra]:
            raise ValueError("Mismatched targeted features. Rerun src.train_acoustic --targeted.")
        features = np.concatenate([old["embeddings"][keep], new["embeddings"]])
    existing = [r for r, include in zip(rows, keep) if include]
    rows = existing + extra
    y = np.array([[n in r["labels"] for n in classes] for r in rows])
    original = np.arange(len(rows)) < len(existing)
    return rows, classes, features, y, original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timing", action="store_true", help="Also test weighting by timing evidence."
    )
    args = parser.parse_args()
    rows, classes, x, y, original = inputs()
    x = normalize(x)
    sites = np.array([site(r) for r in rows])
    groups = np.array([session(r) for r in rows])
    reference = original & np.array([s.startswith("ghats:") for s in sites])
    scores = {name: np.zeros_like(y, dtype=float) for name in ("original", "expanded", "balanced")}
    if args.timing:
        audit = json.loads((MODELS / "acoustic_targeted/timing.json").read_text())
        scores["timing"] = np.zeros_like(y, dtype=float)
    folds = []
    for train, held in site_folds(sites, reference):
        fold = {"held_sites": sorted(set(sites[held])), "windows": len(held)}
        for name, predictions in scores.items():
            take = train[original[train]] if name == "original" else train
            weights = session_weights(groups[take]) if name == "balanced" else None
            if name == "timing":
                weights = timing_weights(rows, take, audit)
            predictions[held] = predict(x, y, take, held, weights)
            hits = y[held, predictions[held].argmax(1)]
            fold[name] = {"training": len(take), "top1": float(hits.mean())}
        folds.append(fold)
        print("Fold", len(folds), fold, flush=True)

    report = {
        "folds": folds,
        "reference_windows": int(reference.sum()),
        "sites": len(set(sites[reference])),
        "seed": SEED,
    }
    truth = y[reference]
    target_indices = [classes.index(n) for n in TARGETS]
    for name, predictions in scores.items():
        p = predictions[reference]
        first = p.argmax(1)
        hits = truth[np.arange(len(first)), first].astype(int)
        if name == "original":
            baseline = hits
        if name == "balanced":
            balanced = hits
        ap = {
            n: float(average_precision_score(truth[:, i], p[:, i]))
            for i, n in enumerate(classes)
            if truth[:, i].any()
        }
        report[name] = {
            "top1": float(hits.mean()),
            "correct": int(hits.sum()),
            "top1_change_95pct": interval(hits - baseline, sites[reference]),
            "macro_average_precision": float(np.mean(list(ap.values()))),
            "target_average_precision": float(np.mean([ap[n] for n in TARGETS])),
            "targets": {
                classes[i]: {
                    "windows": int(truth[:, i].sum()),
                    "correct_first": int((truth[:, i] & (first == i)).sum()),
                    "predicted_first": int((first == i).sum()),
                    "average_precision": ap[classes[i]],
                }
                for i in target_indices
            },
        }
        if name == "timing":
            report[name]["change_vs_balanced_95pct"] = interval(hits - balanced, sites[reference])
    out = MODELS / "acoustic_targeted" / "site_validation.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
