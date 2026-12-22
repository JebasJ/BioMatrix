"""Compare an isolated cross-fitted acoustic classifier with and without independent data."""

import json
from collections import defaultdict
from dataclasses import dataclass

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .acoustic import legacy_inputs, score_windows, transfer_features, transfer_scores
from .audio_expansion import EXPERIMENT
from .audio_model import AudioEncoder
from .batch import offline
from .config import DATA, MODELS, ROOT, SEED
from .evaluate_acoustic import extra_rows as additional_sessions
from .evaluate_acoustic import interval
from .features import audio_window, decode_audio, spectrogram
from .train_acoustic import extract_features, species_summary
from .train_calls import load_inputs, session, session_splits


@dataclass
class Samples:
    rows: list
    x: np.ndarray
    prior: np.ndarray
    context: np.ndarray
    y: np.ndarray

    def subset(self, indices):
        return Samples(
            [self.rows[i] for i in indices],
            self.x[indices],
            self.prior[indices],
            self.context[indices],
            self.y[indices],
        )


def inputs(rows, classes, path):
    with np.load(path) as saved:
        if saved["classes"].tolist() != classes or saved["ids"].tolist() != [r["id"] for r in rows]:
            raise ValueError("Cached BirdNET classes or observations differ")
        y = np.asarray([[name in row["labels"] for name in classes] for row in rows])
        return Samples(rows, saved["embeddings"], saved["prior"], saved["context"], y)


def bags(rows):
    by_record = defaultdict(list)
    for i, row in enumerate(rows):
        by_record[row["recording"]].append(i)
    return list(by_record.values())


def training_features(extra):
    """Give each weak recording one vote, pooling up to two high-support clips."""
    known = extra.subset([i for i, r in enumerate(extra.rows) if r["kind"] == "known"])
    weak = extra.subset([i for i, r in enumerate(extra.rows) if r["kind"] == "weak"])
    x, y = [], []
    for ix in bags(weak.rows):
        target = weak.y[ix[0]]
        if target.sum() != 1 or not (weak.y[ix] == target).all():
            raise ValueError("Focal label mismatch")
        strength = weak.prior[ix][:, target].ravel()
        selected = np.array(ix)[np.argsort(strength)[-2:]]
        x.append(weak.x[selected].mean(0))
        y.append(target)
    return {"strong": (known.x, known.y), "focal": (np.asarray(x), np.asarray(y))}


def group_folds(groups):
    groups = np.asarray(groups)
    yield from GroupKFold(n_splits=5).split(groups, groups=groups)


def fit_head(samples, extra):
    """Equal aggregate influence for each source. Standardize using the original training pool."""
    pools = [(samples.x, samples.y), *extra.values()]
    x = normalize(np.vstack([p[0] for p in pools]))
    targets = np.vstack([p[1] for p in pools]).astype(float)
    weights = np.concatenate([np.full(len(a), len(samples.x) / len(a)) for a, _ in pools])
    model = Ridge(alpha=1.0).fit(x, targets, sample_weight=weights)
    ref = model.predict(x[: len(samples.x)])
    return {
        "weight": model.coef_,
        "bias": model.intercept_,
        "mean": ref.mean(0),
        "std": np.maximum(ref.std(0), 0.01),
    }


def fit_stack(samples, extra):
    """Out-of-fold features for fitting the shared calibration model."""
    groups = [r["group"] for r in samples.rows]
    folds = np.full(len(groups), -1)
    features = np.zeros((*samples.y.shape, 4))
    for fold, (train, held) in enumerate(group_folds(groups)):
        head = fit_head(samples.subset(train), extra)
        features[held] = transfer_features(samples.x[held], samples.prior[held], head)
        folds[held] = fold
    if (folds < 0).any():
        raise ValueError("Unscored training observations")
    model = LogisticRegression(max_iter=500, random_state=SEED).fit(
        features.reshape(-1, 4), samples.y.ravel()
    )
    return (
        {"head": fit_head(samples, extra), "coef": model.coef_[0], "bias": model.intercept_[0]},
        features,
        folds,
    )


def predict(samples, model):
    return transfer_scores(samples.x, samples.prior, model)


def threshold(scores, samples):
    groups = np.array([r["group"] for r in samples.rows])
    return max(
        (species_summary(scores, samples.y, groups, float(t)) for t in np.linspace(0.03, 0.5, 48)),
        key=lambda record: record["macro_f1"],
    )


def baseline(samples, bundle, matched):
    prior, context = legacy_inputs(samples.prior, samples.context, matched)
    probs, _, _, decisions = score_windows(bundle, prior, samples.x, context, matched)
    return probs, np.asarray(decisions)


def cnn_scores(samples, classes):
    """Compare the existing small log-mel encoder on exactly the same observations."""
    weights = torch.load(MODELS / "audio.pt", map_location="cpu", weights_only=True)
    if weights["classes"] != classes:
        raise ValueError("Unexpected audio encoder labels")
    model = AudioEncoder(len(classes))
    model.load_state_dict(weights["state"])
    model.eval()
    paths = defaultdict(list)
    for i, row in enumerate(samples.rows):
        paths[row["path"]].append(i)
    result = np.zeros(samples.y.shape)
    with torch.inference_mode():
        for path, indices in paths.items():
            wave = decode_audio(ROOT / path, local_only=True)
            for start in range(0, len(indices), 32):
                block = indices[start : start + 32]
                specs = np.stack(
                    [spectrogram(audio_window(wave, samples.rows[i]["offset"])) for i in block]
                )
                logits, _, _ = model(torch.from_numpy(specs).unsqueeze(1))
                result[block] = logits.sigmoid().numpy()
    return result


def rejection_summary(samples, bundle, matched):
    # Ranking heads use a common frozen open-set policy throughout this experiment.
    _, decisions = baseline(samples, bundle, matched)
    kinds = np.array([r["kind"] for r in samples.rows])
    return {
        k: {
            "total": int((kinds == k).sum()),
            "correct": int(((kinds == k) & (decisions == k)).sum()),
            "predicted_known": int(((kinds == k) & (decisions == "known")).sum()),
        }
        for k in sorted(set(kinds))
    }


def summarize(samples, scores, cutoff, reference, decisions=None):
    if samples.rows[0]["kind"] == "weak":
        # Holistic recording-level retrieval. Never count focal windows as labelled trials.
        files = bags(samples.rows)
        scores = np.stack([scores[g].max(0) for g in files])
        reference = np.stack([reference[g].max(0) for g in files])
        samples = samples.subset([g[0] for g in files])
    groups = np.array([r["group"] for r in samples.rows])
    truth = samples.y
    hit = truth[np.arange(len(truth)), scores.argmax(1)]
    before = truth[np.arange(len(truth)), reference.argmax(1)]
    report = {
        "count": len(hit),
        "top1": float(hit.mean()),
        "correct": int(hit.sum()),
        "species": int(truth.any(0).sum()),
        "groups": len(set(groups)),
        "paired_delta_95pct": interval(hit.astype(int) - before.astype(int), groups),
    }
    report["per_class"] = [
        {"support": int(col.sum()), "first_hits": int(((scores.argmax(1) == i) & col).sum())}
        for i, col in enumerate(truth.T)
    ]
    if decisions is not None:
        report.update(species_summary(scores, truth, groups, cutoff))
        report["correct_accepted"] = int((hit & (decisions == "known")).sum())
    return report


def main():
    rows, classes = load_inputs()
    split = session_splits(rows)
    for row in rows:
        group = session(row)
        row["group"] = group.rsplit(":", 1)[0] if group.startswith("ghats:") else group
    original = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz")
    extra_rows = list(map(json.loads, (EXPERIMENT / "manifest.jsonl").read_text().splitlines()))
    train_groups = {r["group"] for r in extra_rows if r["split"] == "train"}
    if train_groups.intersection(r["group"] for r in extra_rows if r["split"] == "holdout"):
        raise ValueError("Expansion groups overlap")
    cache = EXPERIMENT / "features.npz"
    with offline():
        extract_features(extra_rows, classes, cache)
    expansion = inputs(extra_rows, classes, cache)
    extra = training_features(
        expansion.subset([i for i, r in enumerate(extra_rows) if r["split"] == "train"])
    )
    known = np.array([r["kind"] == "known" for r in rows])
    training = original.subset(np.flatnonzero((split == "train") & known))
    validation = original.subset(np.flatnonzero((split == "validation") & known))
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    if bundle["classes"] != classes or bundle.get("aliases"):
        raise ValueError("Unexpected production classifier")
    matched = np.asarray([c != "Iole indica" for c in classes])
    val_scores, _ = baseline(validation, bundle, matched)
    thresholds = {"production": bundle["calibration"]["species_threshold"]}
    groups = np.array([r["group"] for r in validation.rows])
    trials = {
        "production": species_summary(val_scores, validation.y, groups, thresholds["production"])
    }
    trials["prior"] = threshold(validation.prior, validation)
    thresholds["prior"] = trials["prior"]["threshold"]
    thresholds["cnn"] = 0.35
    models = {}
    for name, sources in (
        ("original", {}),
        ("plus_strong", {"strong": extra["strong"]}),
        ("plus_focal", {"focal": extra["focal"]}),
        ("both", extra),
    ):
        model, features, folds = fit_stack(training, sources)
        scores = predict(validation, model)
        trials[name] = threshold(scores, validation)
        thresholds[name] = trials[name]["threshold"]
        models[name] = model
        np.savez_compressed(
            EXPERIMENT / f"{name}_oof.npz",
            ids=[r["id"] for r in training.rows],
            fold=folds,
            features=features,
            classes=classes,
        )
        print("Validation", name, trials[name], flush=True)
    selected = max(models, key=lambda k: trials[k]["macro_f1"] + trials[k]["session_top1"])
    # Lock all heads and cutoffs before scoring any original or new held-out rows.
    joblib.dump(
        {"classes": classes, "models": models, "thresholds": thresholds, "selected": selected},
        EXPERIMENT / "heads.joblib",
    )
    report = {
        "classes": classes,
        "validation": trials,
        "selected_experiment": selected,
        "training_rows": len(training.rows),
        "additions": {k: len(x) for k, (x, _) in extra.items()},
    }
    tests = {"original": original.subset(np.flatnonzero((split == "test") & known))}
    for source, kind in (("strong", "known"), ("focal", "weak")):
        tests[source] = expansion.subset(
            [i for i, r in enumerate(extra_rows) if r["split"] == "holdout" and r["kind"] == kind]
        )
    report["gate"] = {
        "original": rejection_summary(
            original.subset(np.flatnonzero(split == "test")), bundle, matched
        ),
        "strong": rejection_summary(
            expansion.subset(
                [
                    i
                    for i, r in enumerate(extra_rows)
                    if r["split"] == "holdout" and r["source"] == "strong"
                ]
            ),
            bundle,
            matched,
        ),
    }
    # Recheck the development sessions where the previous targeted model regressed.
    if (DATA / "Western_Ghats/external_test/selection.json").exists():
        records = additional_sessions(classes)
        for row in records:
            row["group"] = session(row)
        cache = EXPERIMENT / "additional.npz"
        with offline():
            extract_features(records, classes, cache)
        additional = inputs(records, classes, cache)
        tests["additional"] = additional.subset(
            [i for i, r in enumerate(records) if r["kind"] == "known"]
        )
        report["gate"]["additional"] = rejection_summary(additional, bundle, matched)
    for name, test in tests.items():
        old, decision = baseline(test, bundle, matched)
        scores = {
            "production": old,
            "prior": test.prior,
            "cnn": cnn_scores(test, classes),
            **{k: predict(test, m) for k, m in models.items()},
        }
        report[name] = {
            k: summarize(test, s, thresholds[k], old, decision if name != "focal" else None)
            for k, s in scores.items()
        }
        print(name, {k: d["correct"] for k, d in report[name].items()}, flush=True)
    (EXPERIMENT / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
