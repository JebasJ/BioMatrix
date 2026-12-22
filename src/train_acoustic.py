"""Fit local species heads on pretrained BirdNET embeddings and evaluate transfer learning."""

import argparse
import json

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from .acoustic import window_batches
from .birdnet_features import (
    BIRDNET_ALIASES,
    BirdnetEncoder,
    acoustic_scores,
    outside_score,
    score_logits,
)
from .call_detector import CallDetector, predict_calls
from .config import MODELS, PROCESSED, SEED
from .open_set import (
    assess,
    calibrate,
    class_prototypes,
    classification_metrics,
)
from .train_calls import (
    boxes,
    detector_inputs,
    fit_detector,
    prepare_spectra,
    session,
    session_splits,
)


def extract_features(rows, classes, cache):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eligible = [
        index
        for index, row in enumerate(rows)
        if row["split"] != "unlabelled" and "augmentation" not in row
    ]
    encoder = BirdnetEncoder(device, classes, BIRDNET_ALIASES)
    print(
        "BirdNET taxonomy matches",
        int(encoder.matched.sum()),
        "/",
        len(classes),
        flush=True,
    )
    ids = np.array([rows[i]["id"] for i in eligible])
    if cache.exists():
        with np.load(cache) as saved:
            if (
                np.array_equal(saved["ids"], ids)
                and np.array_equal(saved["classes"], classes)
                and np.array_equal(saved["indices"], eligible)
                and np.array_equal(saved["birdnet_indices"], encoder.indices)
            ):
                return cache
    all_indices = []
    all_embeddings = []
    all_prior = []
    all_context = []
    for indices, clips in window_batches(rows, indices=eligible):
        p, e, c = encoder.encode(clips, sample_rate=32000, return_context=True)
        all_embeddings.append(e)
        all_prior.append(p)
        all_context.append(c)
        all_indices.extend(indices)
        if len(all_indices) % 480 == 0:
            print("BirdNET embeddings", len(all_indices), "/", len(eligible), flush=True)
    all_indices = np.asarray(all_indices)
    features = np.concatenate(all_embeddings)
    prior = np.concatenate(all_prior)
    context = np.concatenate(all_context)
    order = np.argsort(all_indices)
    if not np.array_equal(all_indices[order], eligible):
        raise ValueError("Extracted windows do not match the audio index")
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        indices=all_indices[order],
        ids=ids,
        classes=np.array(classes),
        birdnet_indices=encoder.indices,
        embeddings=features[order],
        prior=prior[order],
        context=context[order],
    )
    tmp.replace(cache)
    return cache


def training_data(targeted=False):
    """Preserve the base row indices, then append the optional training-only shard."""
    rows = [json.loads(line) for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()]
    classes = json.loads((PROCESSED / "audit.json").read_text())["classes"]["audio"]
    shards = [(rows, MODELS / "birdnet_features_mapped.npz")]
    if targeted:
        from .targeted_audio import FOLDER, load_rows

        extra = load_rows()
        if {session(r) for r in rows} & {session(r) for r in extra}:
            raise ValueError("Targeted training overlaps the original manifest")
        shards.append((extra, FOLDER / "features.npz"))

    selected, indices, features = [], [], []
    offset = 0
    for records, cache in shards:
        extract_features(records, classes, cache)
        with np.load(cache) as data:
            if (data["birdnet_indices"] < 0).any():
                raise ValueError("Check BirdNET vocabulary before computing relative odds.")
            indices.append(offset + data["indices"])
            selected.extend(records[i] for i in data["indices"])
            features.append(tuple(data[k] for k in ("embeddings", "prior", "context")))
        offset += len(records)
    arrays = tuple(np.concatenate(parts) for parts in zip(*features))
    return selected, classes, np.concatenate(indices), arrays


def training_spectra(rows, device, extra_count):
    if not extra_count:
        return prepare_spectra(rows, device)
    from .targeted_audio import FOLDER

    original = prepare_spectra(rows[:-extra_count], device)
    extra = prepare_spectra(rows[-extra_count:], device, FOLDER / "spectra.npy")
    return np.concatenate([original, extra])


def species_summary(scores, truth, groups, threshold):
    hits = truth[np.arange(len(scores)), scores.argmax(1)]
    pred = scores >= threshold
    pred[np.arange(len(pred)), scores.argmax(1)] = True
    active = truth.sum(0) > 0
    return {
        "macro_f1": float(
            f1_score(truth[:, active], pred[:, active], average="macro", zero_division=0)
        ),
        "top1": float(hits.mean()),
        "session_top1": float(np.mean([hits[groups == g].mean() for g in np.unique(groups)])),
        "threshold": float(threshold),
    }


def choose_blend(bundle, x, prior, calls, truth, groups):
    # Prefer models that generalize across sessions and recover multilabel calls.
    # Do not let long, heavily annotated recordings dominate model selection.
    trials = []
    for local_weight, call_weight in [(0.0, 0.0), (0.2, 0.0), (0.0, 0.2), (0.2, 0.2), (0.2, 0.35)]:
        cfg = {**bundle, "local_weight": local_weight, "call_weight": call_weight}
        scores = acoustic_scores(cfg, x, prior, calls)
        summary = max(
            (species_summary(scores, truth, groups, t) for t in np.arange(0.15, 0.36, 0.025)),
            key=lambda v: v["macro_f1"],
        )
        trials.append({**summary, "call_weight": call_weight, "local_weight": local_weight})
    best = max(trials, key=lambda v: v["macro_f1"] + v["session_top1"])
    bundle.update(call_weight=best["call_weight"], local_weight=best["local_weight"])
    return best, trials


def calibrate_outside(novelty, noise, kinds, noise_threshold):
    bio = kinds != "noise"
    known = kinds == "known"
    margin = 0.035
    best = (-1.0, 1.0)
    for threshold in np.linspace(0, 1, 201):
        flagged = (novelty >= threshold + margin) & (noise < noise_threshold)
        if flagged[known].mean() <= 0.20:
            score = f1_score(
                kinds[bio] == "unknown", flagged[bio], average="macro", zero_division=0
            )
            best = max(best, (float(score), float(threshold)))
    return {
        "novelty_threshold": best[1],
        "ambiguous_margin": margin,
        "novelty_method": "relative BirdNET inside/outside odds",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-detector",
        action="store_true",
        help="Fit the time-frequency detector before selecting a blend.",
    )
    parser.add_argument(
        "--targeted",
        action="store_true",
        help="Include the audited training-only recordings in a separate experiment.",
    )
    args = parser.parse_args()
    out = MODELS / ("acoustic_targeted" if args.targeted else "acoustic_candidate")
    out.mkdir(exist_ok=True)
    directory = out if args.targeted else MODELS
    rows, classes, all_indices, (x, prior, context) = training_data(args.targeted)
    extra_count = sum(r["source"] == "Western Ghats targeted training" for r in rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spectra = training_spectra(rows, device, extra_count)
    if args.train_detector or not (directory / "call_detector.pt").exists():
        fit_detector(rows, classes, spectra, directory)
    split = session_splits(rows)
    groups = np.array([session(r) for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    targets = np.array([[n in r["labels"] for n in classes] for r in rows])
    train = split == "train"
    val = split == "validation"
    test = split == "test"
    known = train & (kinds == "known")
    known_val = val & (kinds == "known")
    if not targets[known].any(0).all():
        raise ValueError("Missing known species after session isolation")
    checkpoint = torch.load(directory / "call_detector.pt", map_location="cpu", weights_only=True)
    if checkpoint["classes"] != classes:
        raise ValueError("Call detector label order mismatch")
    if checkpoint.get("inputs") != detector_inputs(rows, split, boxes(classes)):
        raise ValueError("Call detector inputs have changed. Rerun with --train-detector.")
    detector = CallDetector(len(classes))
    detector.load_state_dict(checkpoint["state"])
    detector.to(device).eval()
    calls = np.concatenate(
        [
            predict_calls(
                detector, torch.tensor(spectra[i : i + 64], device=device, dtype=torch.float32)
            )
            for i in range(0, len(rows), 64)
        ]
    )
    local = make_pipeline(
        Normalizer(),
        OneVsRestClassifier(
            LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=300, random_state=SEED)
        ),
    )
    local.fit(x[known], targets[known])
    noise_classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=10, class_weight="balanced", max_iter=300, random_state=SEED),
    )
    noise_features = np.concatenate([x, context], axis=1)
    noise_classifier.fit(noise_features[train], kinds[train] == "noise")
    noise = noise_classifier.predict_proba(noise_features)[:, 1]
    prototypes = class_prototypes(x[known], targets[known])
    raw = score_logits(prior[known])
    bundle = {
        "classifier": local,
        "classes": classes,
        "aliases": BIRDNET_ALIASES,
        "prototypes": prototypes,
        "noise_classifier": noise_classifier,
        "use_global_context": True,
        "call_state": {k: t.numpy() for k, t in checkpoint["state"].items()},
        "score_stats": {
            "prior_mean": raw.mean(0),
            "prior_std": raw.std(0).clip(0.4),
            "calls_mean": calls[known].mean(0),
            "calls_std": calls[known].std(0).clip(0.1),
        },
    }
    best, trials = choose_blend(
        bundle,
        x[known_val],
        prior[known_val],
        calls[known_val],
        targets[known_val],
        groups[known_val],
    )
    scores = acoustic_scores(bundle, x, prior, calls)
    novelty = outside_score(prior, context)
    calibration = calibrate(scores[val], x[val], noise[val], kinds[val], prototypes)
    calibration.update(
        calibrate_outside(novelty[val], noise[val], kinds[val], calibration["noise_threshold"])
    )
    calibration["species_threshold"] = best["threshold"]
    bundle["calibration"] = calibration
    print("Validation", best, "thresholds", calibration, flush=True)
    _, outcomes = assess(scores, x, noise, prototypes, calibration, novelty_scores=novelty)
    outcomes = np.array(outcomes)

    def metrics(mask):
        values = classification_metrics(
            scores[mask],
            x[mask],
            noise[mask],
            targets[mask],
            kinds[mask],
            classes,
            prototypes,
            calibration,
            True,
            novelty_scores=novelty[mask],
        )
        known_mask = mask & (kinds == "known")
        hit = targets[known_mask][np.arange(known_mask.sum()), scores[known_mask].argmax(1)]
        values["known_correct_accepted"] = int(np.sum(hit & (outcomes[known_mask] == "known")))
        values["session_top1"] = species_summary(
            scores[known_mask], targets[known_mask], groups[known_mask], best["threshold"]
        )["session_top1"]
        values["predicted_first"] = {
            name: int(n)
            for name, n in zip(
                classes, np.bincount(scores[known_mask].argmax(1), minlength=len(classes))
            )
        }
        return values

    report = {
        "model": "BirdNET 3.0 + frequency and time supervised call detector",
        "device": device,
        "classes": classes,
        "matched_pretrained_classes": len(classes),
        "validation_macro_f1": best["macro_f1"],
        "validation_trials": trials,
        "calibration": calibration,
        "targeted_training_windows": extra_count,
        "training_windows": int(train.sum()),
        "species_classifier_training_windows": int(known.sum()),
        "excluded_windows": int((split == "excluded").sum()),
        "excluded_sessions": np.unique(groups[split == "excluded"]).tolist(),
        "detector_epoch": checkpoint["epoch"],
        "detector_inputs": checkpoint["inputs"],
        "validation": metrics(val),
        "test": metrics(test),
        "note": "Western Ghats grouped by site/date. Thresholds and epoch selected on validation. Pretraining overlap unverified.",
    }
    joblib.dump(bundle, out / "birdnet_transfer.joblib")
    for name, mask in [("train", train), ("validation", val), ("test", test)]:
        np.savez_compressed(
            out / f"birdnet_{name}.npz",
            probabilities=scores[mask],
            noise=noise[mask],
            embeddings=x[mask],
            novelty=novelty[mask],
            outcomes=outcomes[mask],
            indices=all_indices[mask],
            ids=np.array([r["id"] for r in rows])[mask],
        )
    (out / "birdnet_metrics.json").write_text(json.dumps(report, indent=2))
    print("Test", report["test"], flush=True)


if __name__ == "__main__":
    main()
