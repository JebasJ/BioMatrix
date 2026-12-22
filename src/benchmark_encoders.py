"""Compare Perch and BirdNET rankings on identical sessions, without changing production."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .acoustic import transfer_features
from .audio_expansion import EXPERIMENT
from .audio_integrity import audit as audit_recordings
from .audio_integrity import quarantine
from .audio_transfer import (
    Samples,
    baseline,
    cnn_scores,
    fit_head,
    fit_stack,
    inputs,
    summarize,
    threshold,
    training_features,
)
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, score_logits
from .config import MODELS, SEED
from .evaluate_acoustic import interval
from .perch import OUT, datasets, fingerprint
from .train_acoustic import species_summary
from .train_calls import session, session_splits
from .validate_targeted import site, site_folds

BIRD_CACHES = {
    "original": MODELS / "birdnet_features_mapped.npz",
    "expansion": EXPERIMENT / "features.npz",
    "additional": EXPERIMENT / "additional.npz",
}


@dataclass
class Pair:
    bird: Samples
    perch: Samples

    @property
    def rows(self):
        return self.bird.rows

    def subset(self, indices):
        return Pair(self.bird.subset(indices), self.perch.subset(indices))


def load_pair(name, rows, classes):
    path = OUT / f"{name}.npz"
    with np.load(path) as cached:
        if cached["fingerprint"].item() != fingerprint(rows, classes):
            raise ValueError(f"Stale feature cache for {name}")
    if name != "expansion":
        for row in rows:
            row["group"] = site(row) if name == "original" else session(row)
    return Pair(inputs(rows, classes, BIRD_CACHES[name]), inputs(rows, classes, path))


def fit_models(train, extra):
    """Fit identical probes and cross-fitted heads, then learn a joint score from held-site features."""
    models, stacked = {}, []
    previous = None
    for name in ("bird", "perch"):
        data = getattr(train, name)
        models[f"{name}_probe"] = fit_head(data, {})
        model, features, folds = fit_stack(data, extra[name])
        models[name] = model
        if previous is not None and not np.array_equal(folds, previous):
            raise ValueError("Unequal inner folds")
        previous = folds
        stacked.append(features)
    design = np.concatenate(stacked, axis=-1)
    combined = LogisticRegression(max_iter=500, random_state=SEED).fit(
        design.reshape(-1, design.shape[-1]), train.bird.y.ravel()
    )
    models["joint"] = {"coef": combined.coef_[0], "bias": combined.intercept_[0]}
    return models


def rank(data, models):
    results, feature_sets = {}, []
    for name in ("bird", "perch"):
        sample = getattr(data, name)
        results[f"{name}_native"] = sample.prior
        probe = models[f"{name}_probe"]
        results[f"{name}_probe"] = normalize(sample.x) @ probe["weight"].T + probe["bias"]
        model = models[name]
        features = transfer_features(sample.x, sample.prior, model["head"])
        results[f"{name}_expanded"] = expit(features @ model["coef"] + model["bias"])
        feature_sets.append(features)
    joint = models["joint"]
    results["joint"] = expit(np.concatenate(feature_sets, axis=-1) @ joint["coef"] + joint["bias"])
    return results


def site_validation(train, extra):
    """Never train a stack, ridge head or standardization on the outer evaluation sites."""
    sites = np.array([r["group"] for r in train.rows])
    reference = np.char.startswith(sites, "ghats:")
    outputs, summaries = {}, []
    fold_ids = np.full(len(sites), -1)
    for i, (fit, held) in enumerate(site_folds(sites, reference)):
        if np.intersect1d(sites[fit], sites[held]).size or np.any(fold_ids[held] != -1):
            raise ValueError("Site overlap")
        fold_ids[held] = i
        scores = rank(train.subset(held), fit_models(train.subset(fit), extra))
        fold = {"sites": sorted(set(sites[held])), "windows": len(held)}
        for name, values in scores.items():
            if name not in outputs:
                outputs[name] = np.zeros(train.bird.y.shape)
            outputs[name][held] = values
            fold[name] = float(train.bird.y[held, values.argmax(1)].mean())
        summaries.append(fold)
        print("Outer fold", i + 1, fold, flush=True)
    if not np.array_equal(reference, fold_ids >= 0):
        raise ValueError("Incomplete site evaluation")
    truth = train.bird.y[reference]
    blocks = sites[reference]
    predictions = {name: x[reference] for name, x in outputs.items()}
    hits = {
        name: truth[np.arange(len(truth)), x.argmax(1)].astype(int)
        for name, x in predictions.items()
    }
    metrics = {}
    for name, values in predictions.items():
        hit = hits[name]
        active = truth.any(0)
        metrics[name] = {
            "correct": int(hit.sum()),
            "top1": float(hit.mean()),
            "site_top1": float(np.mean([hit[blocks == s].mean() for s in np.unique(blocks)])),
            "macro_ap": float(
                average_precision_score(truth[:, active], values[:, active], average="macro")
            ),
            "delta_vs_bird_native_95pct": interval(hit - hits["bird_native"], blocks),
            "delta_vs_bird_expanded_95pct": interval(hit - hits["bird_expanded"], blocks),
        }
    np.savez_compressed(
        OUT / "site_scores.npz",
        ids=[r["id"] for r, keep in zip(train.rows, reference) if keep],
        folds=fold_ids[reference],
        sites=blocks,
        **predictions,
    )
    return {"count": len(truth), "sites": len(set(blocks)), "folds": summaries, "metrics": metrics}


def gate_metrics(data, scores, decisions):
    kinds = np.array([r["kind"] for r in data.rows])
    correct = data.bird.y[np.arange(len(kinds)), scores.argmax(1)] & (kinds == "known")
    accepted = decisions == "known"
    unknown = kinds == "unknown"
    noise = kinds == "noise"
    return {
        "known": int((kinds == "known").sum()),
        "known_accepted": int((accepted & (kinds == "known")).sum()),
        "accepted": int(accepted.sum()),
        "correct_accepted": int((accepted & correct).sum()),
        "accepted_precision": float(correct[accepted].mean()) if accepted.any() else None,
        "unknown": int(unknown.sum()),
        "false_known": int((unknown & accepted).sum()),
        "unknown_recall": float((decisions[unknown] == "unknown").mean())
        if unknown.any()
        else None,
        "noise": int(noise.sum()),
        "noise_recall": float((decisions[noise] == "noise").mean()) if noise.any() else None,
    }


def rescue(data, scores, decisions, margin):
    """Only rescue non-noise windows when both native models and the selected ranker agree."""
    if margin is None:
        return decisions.copy()
    bird, perch = data.bird, data.perch
    target = scores.argmax(1)
    agree = (bird.prior.argmax(1) == target) & (perch.prior.argmax(1) == target)
    bird_gap = score_logits(bird.prior.max(1)) - score_logits(bird.context[:, 0])
    perch_gap = score_logits(perch.prior.max(1)) - perch.context[:, 0]
    allow = agree & (np.minimum(bird_gap, perch_gap) >= margin) & (decisions != "noise")
    return np.where(allow, "known", decisions)


def choose_margin(data, scores, decisions):
    """Require no extra false accepts or loss in unfamiliar recall on validation."""
    original = gate_metrics(data, scores, decisions)
    best = original
    selected = None
    trials = {}
    if not original["unknown"]:
        return selected, trials
    for margin in (4, 2, 1, 0, -1, -2):
        trial = gate_metrics(data, scores, rescue(data, scores, decisions, margin))
        trials[str(margin)] = trial
        if (
            trial["false_known"] <= original["false_known"]
            and trial["unknown_recall"] >= original["unknown_recall"]
            and trial["correct_accepted"] > best["correct_accepted"]
            and trial["accepted_precision"] >= (original["accepted_precision"] or 0)
        ):
            selected, best = margin, trial
    return selected, trials


def timing_breakdown(rows, y, scores, audit):
    buckets = {}
    for i, row in enumerate(rows):
        if not row["source"].startswith("Western Ghats"):
            continue
        rank = audit["files"][Path(row["path"]).name]["alignment_percentile"]
        name = "strong" if rank is not None and rank >= audit["cutoff"] else "other"
        if name not in buckets:
            buckets[name] = {"windows": 0, **dict.fromkeys(scores, 0)}
        buckets[name]["windows"] += 1
        for key, score in scores.items():
            buckets[name][key] += int(y[i, score[i].argmax()])
    return buckets


def compare(data, models, bundle, classes):
    mapped = np.array([c not in BIRDNET_ALIASES for c in classes])
    production, decisions = baseline(data.bird, bundle, mapped)
    scores = {"default": production, **rank(data, models)}
    scores["cnn"] = cnn_scores(data.bird, classes)
    return scores, decisions


def select(data, scores, default_cutoff):
    known = np.flatnonzero([r["kind"] == "known" for r in data.rows])
    validation = data.bird.subset(known)
    groups = np.array([r["group"] for r in validation.rows])
    results = {}
    for name, values in scores.items():
        if name in ("default", "cnn"):
            cutoff = default_cutoff if name == "default" else 0.35
            results[name] = species_summary(values[known], validation.y, groups, cutoff)
        elif name.endswith(("_native", "_probe")):
            # Native logits and ridge scores have different scales. Match quantiles on validation.
            cutoffs = np.quantile(values[known], np.linspace(0.8, 1.0, 49))
            results[name] = max(
                (species_summary(values[known], validation.y, groups, float(t)) for t in cutoffs),
                key=lambda entry: entry["macro_f1"],
            )
        else:
            results[name] = threshold(values[known], validation)
    eligible = [k for k in scores if k.endswith(("_native", "_expanded")) or k == "joint"]
    selected = max(eligible, key=lambda k: results[k]["macro_f1"] + results[k]["session_top1"])
    return selected, results


def evaluate(
    data, models, bundle, classes, thresholds, selected, margin, audit, blocked, focal=False
):
    scores, decisions = compare(data, models, bundle, classes)
    target = "weak" if focal else "known"
    keep = np.flatnonzero([r["kind"] == target for r in data.rows])
    sample = data.bird.subset(keep)
    known_scores = {k: s[keep] for k, s in scores.items()}
    result = {
        "ranking": {
            k: summarize(
                sample,
                s,
                thresholds[k],
                known_scores["default"],
                None if focal else decisions[keep],
            )
            for k, s in known_scores.items()
        }
    }
    if not focal:
        # Also report the subset for which even the frozen checkpoints have no flagged copies.
        clean = [i for i, row in enumerate(sample.rows) if Path(row["path"]).name not in blocked]
        if len(clean) < len(keep):
            clean_sample = sample.subset(clean)
            result["without_repeats"] = {
                k: summarize(
                    clean_sample,
                    s[clean],
                    thresholds[k],
                    known_scores["default"][clean],
                    decisions[keep[clean]],
                )
                for k, s in known_scores.items()
            }
        result["gate"] = {
            "default": gate_metrics(data, scores["default"], decisions),
            "fixed": gate_metrics(data, scores[selected], decisions),
            "rescue": gate_metrics(
                data, scores[selected], rescue(data, scores[selected], decisions, margin)
            ),
        }
        result["timing"] = timing_breakdown(sample.rows, sample.y, known_scores, audit)
    return result


def main():
    torch.set_num_threads(4)
    classes, rows = datasets()
    base, expansion, additional = (
        load_pair(k, rows[k], classes) for k in ("original", "expansion", "additional")
    )
    split = session_splits(base.rows)
    blocked, integrity = audit_recordings(base.rows, split, additional.rows)
    screened = quarantine(base.rows, split, blocked)
    integrity["removed_train_windows"] = int((screened != split).sum())
    split = screened
    print("Quarantined", len(blocked), "recording IDs", flush=True)
    (OUT / "integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")
    train = base.subset(
        np.flatnonzero((split == "train") & np.array([r["kind"] == "known" for r in base.rows]))
    )
    val = base.subset(np.flatnonzero(split == "validation"))
    train_groups = {r["group"] for r in expansion.rows if r["split"] == "train"}
    if train_groups.intersection(r["group"] for r in expansion.rows if r["split"] == "holdout"):
        raise ValueError("Expansion groups overlap")
    additions = expansion.subset([i for i, r in enumerate(expansion.rows) if r["split"] == "train"])
    extra = {k: training_features(getattr(additions, k)) for k in ("bird", "perch")}
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    if bundle["classes"] != classes or bundle.get("aliases"):
        raise ValueError("Default BirdNET classifier mismatch")
    report = {"classes": classes, "seed": SEED, "training_windows": len(train.rows)}
    report["site_validation"] = site_validation(train, extra)
    models = fit_models(train, extra)
    scores, decisions = compare(val, models, bundle, classes)
    selected, validation = select(val, scores, bundle["calibration"]["species_threshold"])
    thresholds = {k: d["threshold"] for k, d in validation.items()}
    margin, report["margin_trials"] = choose_margin(val, scores[selected], decisions)
    report.update(selected=selected, validation=validation, rescue_margin=margin)
    report["validation_gate"] = {
        "default": gate_metrics(val, scores["default"], decisions),
        "fixed": gate_metrics(val, scores[selected], decisions),
        "rescue": gate_metrics(
            val, scores[selected], rescue(val, scores[selected], decisions, margin)
        ),
    }
    print("Selected", selected, margin, validation, flush=True)
    # Freeze before looking at test labels, including the two previous external benchmarks.
    joblib.dump(
        {
            "classes": classes,
            "models": models,
            "selected": selected,
            "thresholds": thresholds,
            "rescue_margin": margin,
        },
        OUT / "heads.joblib",
    )
    audit = json.loads((MODELS / "acoustic_targeted/timing.json").read_text())
    tests = {"original": base.subset(np.flatnonzero(split == "test")), "additional": additional}
    for source in ("strong", "focal"):
        tests[source] = expansion.subset(
            [
                i
                for i, r in enumerate(expansion.rows)
                if r["source"] == source and r["split"] == "holdout"
            ]
        )
    for key, data in tests.items():
        report[key] = evaluate(
            data,
            models,
            bundle,
            classes,
            thresholds,
            selected,
            margin,
            audit,
            blocked,
            key == "focal",
        )
        print(key, {k: r["correct"] for k, r in report[key]["ranking"].items()}, flush=True)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
