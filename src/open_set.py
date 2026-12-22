"""Calibrate novelty scores against held-out source groups and biological negatives."""

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score


def unit_vectors(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def class_prototypes(embeddings, targets):
    normalized = unit_vectors(embeddings)
    prototypes = np.array(
        [normalized[targets[:, index] > 0].mean(axis=0) for index in range(targets.shape[1])]
    )
    return unit_vectors(prototypes)


def raw_novelty(probabilities, embeddings, prototypes):
    similarities = unit_vectors(embeddings) @ prototypes.T
    distance = np.clip(1 - similarities.max(axis=1), 0, 1)
    uncertainty = 1 - probabilities.max(axis=1)
    return 0.55 * distance + 0.45 * uncertainty


def calibrate(probabilities, embeddings, noise_scores, kinds, prototypes):
    kinds = np.asarray(kinds)
    raw = raw_novelty(probabilities, embeddings, prototypes)
    known_values = raw[kinds == "known"]
    unknown_values = raw[kinds == "unknown"]
    low = float(np.quantile(known_values, 0.20)) if len(known_values) else 0
    high = float(np.quantile(unknown_values, 0.85)) if len(unknown_values) else low + 0.3
    high = max(high, low + 0.04)
    novelty = np.clip((raw - low) / (high - low), 0, 1)
    biological = kinds != "noise"
    unknown_target = kinds[biological] == "unknown"
    threshold = max(
        np.linspace(0.10, 0.95, 35),
        key=lambda t: f1_score(
            unknown_target, novelty[biological] >= t, average="macro", zero_division=0
        ),
    )
    noise_threshold = max(
        np.linspace(0.10, 0.95, 35),
        key=lambda t: f1_score(
            kinds == "noise", noise_scores >= t, average="macro", zero_division=0
        ),
    )
    return {
        "novelty_low": low,
        "novelty_high": high,
        "novelty_threshold": float(threshold),
        "noise_threshold": float(noise_threshold),
        "ambiguous_margin": 0.08,
    }


def assess(
    probabilities,
    embeddings,
    noise_scores,
    prototypes,
    calibration,
    novelty_model=None,
    context=None,
    novelty_scores=None,
):
    if novelty_scores is not None:
        novelty = np.asarray(novelty_scores)
    elif novelty_model is not None:
        novelty = novelty_model.predict_proba(
            novelty_features(probabilities, embeddings, noise_scores, prototypes, context)
        )[:, 1]
    else:
        raw = raw_novelty(probabilities, embeddings, prototypes)
        novelty = np.clip(
            (raw - calibration["novelty_low"])
            / (calibration["novelty_high"] - calibration["novelty_low"]),
            0,
            1,
        )
    outcomes = []
    threshold = calibration["novelty_threshold"]
    for index, score in enumerate(novelty):
        if noise_scores[index] >= calibration["noise_threshold"]:
            outcomes.append("noise")
        elif abs(score - threshold) < calibration["ambiguous_margin"]:
            outcomes.append("ambiguous")
        elif score >= threshold:
            outcomes.append("unknown")
        else:
            outcomes.append("known")
    return novelty, outcomes


def classification_metrics(
    probabilities,
    embeddings,
    noise_scores,
    targets,
    kinds,
    classes,
    prototypes,
    calibration,
    multilabel,
    novelty_model=None,
    context=None,
    novelty_scores=None,
):
    kinds = np.asarray(kinds)
    known = kinds == "known"
    biological = kinds != "noise"
    novelty, outcomes = assess(
        probabilities,
        embeddings,
        noise_scores,
        prototypes,
        calibration,
        novelty_model,
        context,
        novelty_scores,
    )
    if multilabel:
        predicted = probabilities[known] >= calibration.get("species_threshold", 0.35)
        # Guarantee one candidate for known-recognition-only measurement.
        predicted[np.arange(len(predicted)), probabilities[known].argmax(axis=1)] = True
    else:
        predicted = np.eye(len(classes), dtype=bool)[probabilities[known].argmax(axis=1)]
    support = targets[known].sum(axis=0)
    active = support > 0
    macro = f1_score(
        targets[known][:, active],
        predicted[:, active],
        average="macro",
        zero_division=0,
    )
    precision, recall, micro, _ = precision_recall_fscore_support(
        targets[known], predicted, average="micro", zero_division=0
    )
    unknown = kinds == "unknown"
    noise = kinds == "noise"
    outcomes = np.asarray(outcomes)
    return {
        "known_macro_f1": float(macro),
        "known_micro_f1": float(micro),
        "known_precision": float(precision),
        "known_recall": float(recall),
        "known_top1_accuracy": float(
            targets[known][np.arange(known.sum()), probabilities[known].argmax(axis=1)].mean()
        ),
        "unknown_auroc": float(roc_auc_score(unknown[biological], novelty[biological]))
        if len(set(unknown[biological])) > 1
        else None,
        "unknown_recall": float((outcomes[unknown] == "unknown").mean()) if unknown.any() else None,
        "known_false_unknown_rate": float((outcomes[known] == "unknown").mean()),
        "noise_recall": float((outcomes[noise] == "noise").mean()) if noise.any() else None,
        "noise_f1": float(f1_score(noise, outcomes == "noise", zero_division=0)),
        "support": {key: int((kinds == key).sum()) for key in ("known", "unknown", "noise")},
        "class_support": {name: int(count) for name, count in zip(classes, support)},
        "outcomes": {
            key: int((outcomes == key).sum()) for key in ("known", "unknown", "noise", "ambiguous")
        },
    }


def novelty_features(probabilities, embeddings, noise_scores, prototypes, context=None):
    ordered = np.sort(probabilities, axis=1)
    distance = 1 - (unit_vectors(embeddings) @ prototypes.T).max(axis=1)
    features = np.stack(
        [
            ordered[:, -1],
            ordered[:, -1] - ordered[:, -2],
            probabilities.mean(axis=1),
            distance,
            noise_scores,
            probabilities.std(axis=1),
        ],
        axis=1,
    )
    if context is not None:
        features = np.concatenate(
            [features, context, (context[:, 0] - ordered[:, -1])[:, None]], axis=1
        )
    return features


def fit_novelty_classifier(
    probabilities,
    embeddings,
    noise_scores,
    kinds,
    prototypes,
    calibration,
    context=None,
):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    kinds = np.asarray(kinds)
    biological = kinds != "noise"
    inputs = novelty_features(probabilities, embeddings, noise_scores, prototypes, context)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.15, class_weight="balanced", max_iter=300),
    )
    model.fit(inputs[biological], kinds[biological] == "unknown")
    scores = model.predict_proba(inputs)[:, 1]
    # The threshold is selected on the calibration set, with a conservative false-unknown target.
    # Keep the ambiguous band for observations close to the decision boundary.
    margin = 0.035
    candidates = []
    for threshold in np.linspace(0.25, 0.85, 121):
        assigned = (scores >= threshold + margin) & (noise_scores < calibration["noise_threshold"])
        false_rate = assigned[kinds == "known"].mean()
        if false_rate <= 0.20:
            candidates.append(
                (
                    f1_score(
                        kinds[biological] == "unknown",
                        assigned[biological],
                        average="macro",
                        zero_division=0,
                    ),
                    float(threshold),
                )
            )
    calibration["novelty_threshold"] = (
        max(candidates)[1] if candidates else float(np.quantile(scores[kinds == "known"], 0.85))
    )
    calibration["ambiguous_margin"] = margin
    calibration["novelty_method"] = "validation-fitted logistic open-set score"
    return model
