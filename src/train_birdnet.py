"""Fit local species heads on pretrained BirdNET embeddings and evaluate transfer learning."""

import json
from collections import defaultdict
import numpy as np
import torch
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

from .config import PROCESSED, MODELS, ROOT, SEED
from .features import decode_audio
from .open_set import (
    calibrate,
    class_prototypes,
    classification_metrics,
    assess,
    fit_novelty_classifier,
)
from .birdnet_features import BirdnetEncoder, combined_probabilities


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [
        json.loads(line)
        for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    classes = json.loads((PROCESSED / "audit.json").read_text())["classes"]["audio"]
    eligible = [
        index
        for index, row in enumerate(rows)
        if row["split"] != "unlabelled" and "augmentation" not in row
    ]
    encoder = BirdnetEncoder(device, classes)
    print(
        "BirdNET exact taxonomy matches",
        int(encoder.matched.sum()),
        "/",
        len(classes),
        flush=True,
    )
    cache = MODELS / "birdnet_features_context.npz"
    saved = np.load(cache) if cache.exists() else None
    if saved is not None:
        stored_indices = saved["indices"]
        stored_ids = (
            saved["ids"]
            if "ids" in saved.files
            else np.array([rows[i]["id"] for i in stored_indices])
        )
        valid = all(
            i < len(rows) and rows[i]["id"] == identifier
            for i, identifier in zip(stored_indices, stored_ids)
        )
        if (
            not valid
            or ("classes" in saved.files and list(saved["classes"]) != classes)
            or saved["prior"].shape[1] != len(classes)
        ):
            saved = None
    all_indices = list(saved["indices"]) if saved is not None else []
    all_embeddings = [saved["embeddings"]] if saved is not None else []
    all_prior = [saved["prior"]] if saved is not None else []
    all_context = [saved["context"]] if saved is not None else []
    existing = set(all_indices)
    paths = defaultdict(list)
    for i in eligible:
        if i not in existing:
            paths[rows[i]["path"]].append(i)
    queued = []
    queued_ids = []

    def flush():
        if not queued:
            return
        p, e, c = encoder.encode(queued, sample_rate=32000, return_context=True)
        all_embeddings.append(e)
        all_prior.append(p)
        all_context.append(c)
        all_indices.extend(queued_ids)
        queued.clear()
        queued_ids.clear()

    for path, indices in paths.items():
        samples = decode_audio(ROOT / path, sample_rate_target=32000)
        for index in indices:
            start = round(rows[index]["offset"] * 32000)
            clip = samples[start : start + 128000]
            queued.append(np.pad(clip, (0, max(0, 128000 - len(clip)))))
            queued_ids.append(index)
            if len(queued) >= 12:
                flush()
        if len(all_indices) % 480 < 12 and len(all_indices) > 0:
            print(
                "BirdNET embeddings", len(all_indices), "/", len(eligible), flush=True
            )
    flush()
    all_indices = np.asarray(all_indices)
    features = np.concatenate(all_embeddings)
    prior = np.concatenate(all_prior)
    context = np.concatenate(all_context)
    np.savez_compressed(
        cache,
        indices=all_indices,
        ids=np.array([rows[i]["id"] for i in all_indices]),
        classes=np.array(classes),
        embeddings=features,
        prior=prior,
        context=context,
    )
    selected = [rows[i] for i in all_indices]
    split = np.asarray([r["split"] for r in selected])
    kinds = np.asarray([r["kind"] for r in selected])
    targets = np.array(
        [[float(name in row["labels"]) for name in classes] for row in selected],
        dtype=np.float32,
    )
    train = split == "train"
    val = split == "validation"
    test = split == "test"
    noise_classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=300, random_state=SEED
        ),
    )
    noise_features = np.concatenate([features, context], axis=1)
    noise_classifier.fit(noise_features[train], kinds[train] == "noise")
    prototypes = class_prototypes(
        features[train & (kinds == "known")], targets[train & (kinds == "known")]
    )
    known_val = val & (kinds == "known")
    truth = targets[known_val]
    active = truth.sum(0) > 0
    best = (-1, 0, 0.35)
    classifier = None
    supplemental = np.array(
        [row["source"] == "Western Ghats supplemental training" for row in selected]
    )
    pools = {"all_training": train}
    if supplemental.any():
        pools["original_training"] = train & ~supplemental
        rng = np.random.default_rng(SEED)
        supplemental_groups = sorted(
            {
                row["group_id"]
                for row in selected
                if row["source"] == "Western Ghats supplemental training"
            }
        )
        sampled = set(
            rng.choice(
                supplemental_groups,
                size=max(1, len(supplemental_groups) // 2),
                replace=False,
            )
        )
        pools["half_supplemental_groups"] = train & np.array(
            [
                not supplemental[i] or row["group_id"] in sampled
                for i, row in enumerate(selected)
            ]
        )
    validation_trials = []
    selected_pool = "all_training"
    for pool_name, mask in pools.items():
        candidate = make_pipeline(
            StandardScaler(),
            OneVsRestClassifier(
                LogisticRegression(
                    C=0.025, class_weight="balanced", max_iter=300, random_state=SEED
                ),
                n_jobs=1,
            ),
        )
        candidate.fit(features[mask], targets[mask])
        pool_best = (-1, 0, 0.35)
        for candidate_weight in (0, 0.25, 0.5, 0.75, 1):
            p = combined_probabilities(
                candidate,
                features[known_val],
                prior[known_val],
                encoder.matched,
                candidate_weight,
            )
            for candidate_threshold in np.linspace(0.06, 0.50, 23):
                predicted = p >= candidate_threshold
                predicted[np.arange(len(p)), p.argmax(axis=1)] = True
                score = f1_score(
                    truth[:, active],
                    predicted[:, active],
                    average="macro",
                    zero_division=0,
                )
                if score > pool_best[0]:
                    pool_best = (
                        float(score),
                        float(candidate_weight),
                        float(candidate_threshold),
                    )
        validation_trials.append(
            {
                "pool": pool_name,
                "training_windows": int(mask.sum()),
                "validation_macro_f1": pool_best[0],
            }
        )
        if pool_best[0] > best[0]:
            best = pool_best
            classifier = candidate
            selected_pool = pool_name
    print(
        "Audio pool selection:",
        validation_trials,
        "selected",
        selected_pool,
        flush=True,
    )
    _, weight, threshold = best
    print(
        "BirdNET calibrated blend weight/threshold",
        weight,
        threshold,
        "validation macro F1",
        best[0],
        flush=True,
    )

    def predictions(mask):
        return combined_probabilities(
            classifier, features[mask], prior[mask], encoder.matched, weight
        ), noise_classifier.predict_proba(noise_features[mask])[:, 1]

    vp, vn = predictions(val)
    calibration = calibrate(vp, features[val], vn, kinds[val], prototypes)
    calibration["species_threshold"] = threshold
    novelty_model = fit_novelty_classifier(
        vp, features[val], vn, kinds[val], prototypes, calibration, context[val]
    )
    tp, tn = predictions(test)
    novelty, outcomes = assess(
        tp, features[test], tn, prototypes, calibration, novelty_model, context[test]
    )
    metrics = classification_metrics(
        tp,
        features[test],
        tn,
        targets[test],
        kinds[test],
        classes,
        prototypes,
        calibration,
        True,
        novelty_model,
        context[test],
    )
    joblib.dump(
        {
            "classifier": classifier,
            "noise_classifier": noise_classifier,
            "classes": classes,
            "prototypes": prototypes,
            "calibration": calibration,
            "weight": weight,
            "novelty_model": novelty_model,
            "use_global_context": True,
        },
        MODELS / "birdnet_transfer.joblib",
    )
    for name, mask in [("train", train), ("validation", val), ("test", test)]:
        p, n = predictions(mask)
        nov, status = assess(
            p, features[mask], n, prototypes, calibration, novelty_model, context[mask]
        )
        np.savez_compressed(
            MODELS / f"birdnet_{name}.npz",
            probabilities=p,
            noise=n,
            embeddings=features[mask],
            novelty=nov,
            outcomes=np.array(status),
            indices=all_indices[mask],
        )
    report = {
        "model": "BirdNET 3.0 pretrained bioacoustic embedding + class-balanced local heads",
        "device": str(device),
        "classes": classes,
        "matched_pretrained_classes": int(encoder.matched.sum()),
        "validation_macro_f1": best[0],
        "pretrained_weight": weight,
        "calibration": calibration,
        "test": metrics,
        "training_windows": int(train.sum()),
        "species_classifier_training_windows": int(pools[selected_pool].sum()),
        "selected_training_pool": selected_pool,
        "validation_trials": validation_trials,
        "note": "Local source-group holdout; overlap with upstream pretrained corpus is unverified.",
    }
    (MODELS / "birdnet_metrics.json").write_text(json.dumps(report, indent=2))
    print("BirdNET test:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
