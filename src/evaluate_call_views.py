"""Offline matched study of call-centered fitting and annotation-free species ranking."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .audio_expansion import EXPERIMENT
from .audio_integrity import audit, quarantine
from .audio_transfer import baseline, inputs, training_features
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .call_views import encoder_digest, features, training_crops
from .check_audio_sessions import checked_files, windows
from .config import MODELS
from .evaluate_acoustic import interval
from .evaluate_audio_review import encode
from .perch import datasets
from .train_acoustic import species_summary
from .train_calls import session, session_splits
from .train_screened import fit_ridge_classifier
from .validate_targeted import site, site_folds

OUT = MODELS / "call_views"
# Match the previously screened expanded classifier in every arm.
WEIGHT = 0.65
CUTOFF = 0.31
REFERENCE = "window_native"


def site_basis(x, groups, dimensions=4):
    """Estimate directions of between-site variation using fitting sites only."""
    means = np.stack([normalize(x[groups == g]).mean(0) for g in np.unique(groups)])
    _, s, axes = np.linalg.svd(means - means.mean(0), full_matrices=False)
    return axes[: min(dimensions, int(np.sum(s > 1e-6)))]


def project(x, basis):
    return x if basis is None else x - (x @ basis.T) @ basis


def fit_heads(train, idx, sites, crops, extras):
    if any(train.rows[i]["split"] != "train" for i in idx):
        raise ValueError("Non-training row in species fit")
    local = np.char.startswith(sites[idx], "ghats:")
    basis = site_basis(train.x[idx][local], sites[idx][local])
    heads = {}
    base = (train.x, train.y)
    for name, (x, y) in {"window": base, **crops, "projected": base}.items():
        projection = basis if name == "projected" else None
        pools = [(project(a, projection), b) for a, b in extras]
        head = fit_ridge_classifier(project(x[idx], projection), y[idx], pools)
        heads[name] = (head, projection)
    return heads


def rank(heads, x, prior, short_prior, short_x):
    """Pool short views without using labels, species boxes, sites or neighboring windows."""
    scores = {}
    for name, (head, basis) in heads.items():
        original = WEIGHT * prior + (1 - WEIGHT) * head.predict_proba(project(x, basis))
        scores[name + "_native"] = original
        if name == "projected":
            continue
        short = WEIGHT * short_prior.max(1) + (1 - WEIGHT) * head.predict_proba(short_x.mean(1))
        scores[name + "_short"] = short
        scores[name + "_both"] = (original + short) / 2
    return scores


def hits(truth, p):
    return truth[np.arange(len(truth)), p.argmax(1)]


def species_cutoffs(truth, scores, sites):
    """Fit secondary-label cutoffs on site-held training predictions only."""
    if truth.shape != scores.shape or len(truth) != len(sites) or not np.isfinite(scores).all():
        raise ValueError("Misaligned threshold training data")
    top = scores.argmax(1)
    grid = np.arange(5, 51) / 100
    thresholds = np.full(scores.shape[1], CUTOFF)
    support = []
    for j, positive in enumerate(truth.T):
        support.append(len(np.unique(sites[positive])))
        if support[-1] < 3:
            continue
        predicted = (scores[:, j, None] >= grid) | (top[:, None] == j)
        quality = 2 * predicted[positive].sum(0) / (positive.sum() + predicted.sum(0))
        best = grid[quality == quality.max()]
        thresholds[j] = best[np.argmin(abs(best - CUTOFF))]
    return thresholds, support


def label_metrics(truth, scores, cutoffs):
    """Always retain the first choice, as in the original known-species metric."""
    predicted = scores >= cutoffs
    predicted[np.arange(len(truth)), scores.argmax(1)] = True
    active = truth.any(0)
    return {
        "macro_f1": float(
            f1_score(truth[:, active], predicted[:, active], average="macro", zero_division=0)
        ),
        "predicted_labels": int(predicted.sum()),
        "extra_correct_labels": int((predicted & truth).sum() - hits(truth, scores).sum()),
    }


def comparison(truth, scores, groups, classes, *, decisions=None, timing=None):
    ref = hits(truth, scores[REFERENCE])
    active = truth.any(0)
    result = {}
    for name, p in scores.items():
        if not np.isfinite(p).all() or p.shape != truth.shape:
            raise ValueError("Invalid class scores")
        hit = hits(truth, p)
        summary = species_summary(p, truth, groups, CUTOFF if name != "default" else 0.12)
        ap = average_precision_score(truth[:, active], p[:, active], average=None)
        summary.update(
            {
                "correct": int(hit.sum()),
                "macro_ap": float(np.mean(ap)),
                "per_species_ap": dict(
                    zip(np.array(classes)[active].tolist(), ap.tolist(), strict=True)
                ),
                "delta_vs_window": interval(hit.astype(int) - ref, groups),
            }
        )
        if decisions is not None:
            summary["correct_accepted"] = int((hit & (decisions == "known")).sum())
        if timing is not None:
            summary["strong_hits"] = int(hit[timing].sum())
            summary["other_hits"] = int(hit[~timing].sum())
        result[name] = summary
    paired = {}
    for view in ("native", "short", "both"):
        delta = hits(truth, scores["centered_" + view]).astype(int) - hits(
            truth, scores["shuffled_" + view]
        )
        paired[view] = {"hits": int(delta.sum()), "delta_95pct": interval(delta, groups)}
    return {
        "count": len(ref),
        "groups": len(set(groups)),
        "models": result,
        "centered_vs_shuffled": paired,
    }


def site_validation(train, sites, crops, short, extras, classes):
    mask = np.char.startswith(sites, "ghats:")
    output = {}
    counts = np.zeros(len(sites), int)
    folds = []
    for fit, held in site_folds(sites, mask):
        if np.intersect1d(sites[fit], sites[held]).size:
            raise ValueError("Site crosses a fold")
        heads = fit_heads(train, fit, sites, crops, extras)
        local = np.searchsorted(np.flatnonzero(mask), held)
        scores = rank(heads, train.x[held], train.prior[held], short[0][local], short[1][local])
        counts[held] += 1
        fold = {"count": len(held), "held_sites": np.unique(sites[held]).tolist(), "correct": {}}
        for name, p in scores.items():
            if name not in output:
                output[name] = np.zeros_like(train.y, dtype=np.float32)
            output[name][held] = p
            fold["correct"][name] = int(hits(train.y[held], p).sum())
        folds.append(fold)
        print("Fold", len(folds), fold["correct"], flush=True)
    if not np.array_equal(counts, mask.astype(int)):
        raise ValueError("Expected one held prediction per Western Ghats training window")
    timing = json.loads((MODELS / "acoustic_targeted/timing.json").read_text())
    files = [
        timing["files"][Path(r["path"]).name]
        for r, keep in zip(train.rows, mask, strict=True)
        if keep
    ]
    strong = np.array([(r["alignment_percentile"] or 0) >= timing["cutoff"] for r in files])
    short_files = np.array([r["seconds"] == 240 for r in files])
    report = comparison(
        train.y[mask], {k: p[mask] for k, p in output.items()}, sites[mask], classes, timing=strong
    )
    report.update(
        folds=folds,
        strong=int(strong.sum()),
        strong_sites=len(np.unique(sites[mask][strong])),
        four_minute_strong=int((strong & short_files).sum()),
        four_minute_other=int((~strong & short_files).sum()),
    )
    for name, scores in output.items():
        hit = hits(train.y[mask], scores[mask])
        report["models"][name]["four_minute_strong_hits"] = int(hit[strong & short_files].sum())
        report["models"][name]["four_minute_other_hits"] = int(hit[~strong & short_files].sum())
    thresholds, support = species_cutoffs(train.y[mask], output[REFERENCE][mask], sites[mask])
    report["positive_sites"] = support
    report["cutoffs"] = thresholds.tolist()
    return report


def select(cv, validation):
    """Require better site CV and no loss in average site accuracy or validation macro F1."""
    base = cv[REFERENCE]
    eligible = [
        name
        for name in cv
        if not name.startswith("shuffled")
        and cv[name]["correct"] > base["correct"]
        and cv[name]["session_top1"] >= base["session_top1"]
        and validation[name]["macro_f1"] >= validation[REFERENCE]["macro_f1"]
    ]
    return max(eligible, key=lambda k: cv[k]["correct"], default=REFERENCE)


def known(sample):
    return sample.subset([i for i, r in enumerate(sample.rows) if r["kind"] == "known"])


def main():
    torch.set_num_threads(4)
    classes, parts = datasets()
    rows = parts["original"]
    split = session_splits(rows)
    blocked, integrity = audit(rows, split, parts["additional"])
    split = quarantine(rows, split, blocked)
    original = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz")
    external = inputs(parts["expansion"], classes, EXPERIMENT / "features.npz")
    held = {r["group"] for r in external.rows if r["split"] == "holdout"}
    extra = external.subset([i for i, r in enumerate(external.rows) if r["split"] == "train"])
    if any(r["group"] in held for r in extra.rows):
        raise ValueError("Expansion group leak")
    pools = list(training_features(extra).values())
    train = known(original.subset(np.flatnonzero(split == "train")))
    sites = np.array([site(r) for r in train.rows])
    mask = np.char.startswith(sites, "ghats:")
    train_rows = [r for r, m in zip(train.rows, mask, strict=True) if m]
    encoder = BirdnetEncoder(
        torch.device("cuda" if torch.cuda.is_available() else "cpu"), classes, BIRDNET_ALIASES
    )
    weights = encoder_digest(encoder)
    short = features("train", train_rows, encoder, classes, weights)
    plans = training_crops(train_rows, classes)
    anchor, control = plans["centered"][0], plans["shuffled"][0]
    crops = {}
    coverage = {}
    for name, (positions, visible) in plans.items():
        local = train.x.copy()
        local[mask] = short[1][np.arange(len(positions)), positions]
        crops[name] = (local, train.y)
        coverage[name] = {
            "labels": int(train.y[mask].sum()),
            "retained": int(visible.sum()),
            "fully_covered": int((train.y[mask] == visible).all(1).sum()),
            "empty": int((~visible.any(1)).sum()),
        }
        if name == "centered":
            if not visible.any(1).all() or (visible & ~train.y[mask]).any():
                raise ValueError("Invalid targets after centering")
            targets = train.y.copy()
            targets[mask] = visible
            crops["visible"] = (local, targets)
    report = {
        "weights_sha256": weights,
        "classes": classes,
        "ridge_alpha": 1.0,
        "prior_weight": WEIGHT,
        "quarantined_recordings": len(blocked),
        "screened_pairs": len(integrity["pairs"]),
        "training_known": len(train.rows),
        "coverage": coverage,
        "crop_counts": np.bincount(anchor, minlength=3).tolist(),
        "different_control_crops": int((anchor != control).sum()),
        "site_cv": site_validation(train, sites, crops, short, pools, classes),
    }
    heads = fit_heads(train, np.arange(len(sites)), sites, crops, pools)
    production = joblib.load(MODELS / "birdnet_transfer.joblib")
    if production["classes"] != classes or production.get("aliases"):
        raise ValueError("Expected the original BirdNET vocabulary")

    def score(key, sample):
        extra_views = features(key, sample.rows, encoder, classes, weights)
        scores = rank(heads, sample.x, sample.prior, *extra_views)
        scores["default"], decisions = baseline(sample, production, encoder.exact_matched)
        groups = np.array([r["group"] if "group" in r else session(r) for r in sample.rows])
        report[key] = comparison(sample.y, scores, groups, classes, decisions=decisions)
        report[key]["secondary_labels"] = {
            "global": label_metrics(sample.y, scores[REFERENCE], CUTOFF),
            "per_species": label_metrics(
                sample.y, scores[REFERENCE], np.array(report["site_cv"]["cutoffs"])
            ),
        }
        print(key, {name: m["correct"] for name, m in report[key]["models"].items()}, flush=True)

    score("validation", known(original.subset(np.flatnonzero(split == "validation"))))
    choice = select(report["site_cv"]["models"], report["validation"]["models"])
    report["selected"] = choice
    print("Locked by CV and validation", choice, flush=True)
    score("test", known(original.subset(np.flatnonzero(split == "test"))))
    score("additional", known(inputs(parts["additional"], classes, EXPERIMENT / "additional.npz")))
    score(
        "timed",
        known(
            external.subset(
                [
                    i
                    for i, r in enumerate(external.rows)
                    if r["source"] == "strong" and r["split"] == "holdout"
                ]
            )
        ),
    )
    paths, _, _ = checked_files()
    reserve = [r for r in windows(paths, classes) if r["kind"] == "known"]
    score("reserved", encode(reserve, classes, encoder))
    OUT.mkdir(exist_ok=True, parents=True)
    joblib.dump(
        {"classes": classes, "heads": heads, "weights_sha256": weights, "selected": choice},
        OUT / "heads.joblib",
    )
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
