"""Produce held-group audio evidence with fold-specific rejection models."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .birdnet_features import combined_probabilities
from .config import SEED
from .open_set import assess, calibrate, class_prototypes, fit_novelty_classifier
from .validate_targeted import site


def linked_sites(rows, pairs):
    """Keep sites linked by repeated waveforms in the same training fold."""
    parent = {}

    def root(key):
        while key in parent:
            key = parent[key]
        return key

    for pair in pairs:
        a, b = sorted(root("ghats:" + name.split("_")[2]) for name in pair["files"])
        if a != b:
            parent[b] = a
    return np.array([root(site(row)) for row in rows])


def fold_prototypes(features, targets):
    """A species absent from this fold has no prototype for nearest-class distance."""
    supported = np.asarray(targets).any(0)
    if not supported.any():
        raise ValueError("No known species in training fold")
    return class_prototypes(features, targets[:, supported])


def audio_oof(samples, train, validation, groups, fit_species, matched, weight):
    """Cross-fit both heads and the rejection policy. Keep hyperparameters fixed."""
    x, prior, context = samples.x, samples.prior, samples.context
    kinds = np.array([row["kind"] for row in samples.rows])
    noise_x = np.concatenate([x, context], axis=1)
    if np.intersect1d(train, validation).size:
        raise ValueError("Calibration overlaps training")
    if set(np.array([r["split"] for r in samples.rows])[train]) != {"train"} or any(
        samples.rows[i]["split"] != "validation" for i in validation
    ):
        raise ValueError("Invalid fold split")
    probabilities = np.zeros((len(train), len(matched)), dtype=np.float32)
    noise = np.zeros(len(train), dtype=np.float32)
    novelty = np.zeros(len(train), dtype=np.float32)
    outcomes = np.empty(len(train), dtype="U10")
    folds = np.full(len(train), -1, dtype=int)
    for fold, (fit, held) in enumerate(GroupKFold(n_splits=5).split(train, groups=groups[train])):
        fit_idx, held_idx = train[fit], train[held]
        held_groups = np.unique(groups[held_idx])
        if np.isin(groups[fit_idx], held_groups).any():
            raise ValueError("Train OOF group overlap")
        cal = validation[~np.isin(groups[validation], held_groups)]
        if set(kinds[cal]) != {"known", "noise", "unknown"}:
            raise ValueError("Missing calibration category for held sites")
        known = fit_idx[kinds[fit_idx] == "known"]
        prototypes = fold_prototypes(x[known], samples.y[known])
        noise_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=300, random_state=SEED),
        ).fit(noise_x[fit_idx], kinds[fit_idx] == "noise")
        head = fit_species(fit_idx, known)
        indices = np.concatenate([cal, held_idx])
        p = combined_probabilities(head, x[indices], prior[indices], matched, weight)
        n = noise_model.predict_proba(noise_x[indices])[:, 1]
        size = len(cal)
        config = calibrate(p[:size], x[cal], n[:size], kinds[cal], prototypes)
        gate = fit_novelty_classifier(
            p[:size], x[cal], n[:size], kinds[cal], prototypes, config, context[cal]
        )
        novelty[held], outcomes[held] = assess(
            p[size:], x[held_idx], n[size:], prototypes, config, gate, context[held_idx]
        )
        folds[held], probabilities[held], noise[held] = fold, p[size:], n[size:]
    if (folds < 0).any() or not all(np.isfinite(v).all() for v in (probabilities, noise, novelty)):
        raise ValueError("Incomplete audio OOF predictions")
    return {
        "probabilities": probabilities,
        "noise": noise,
        "novelty": novelty,
        "outcomes": outcomes,
        "folds": folds,
        "groups": groups[train],
    }
