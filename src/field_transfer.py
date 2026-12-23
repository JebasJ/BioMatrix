"""Measure the effect of adding single-label Kerala recordings at a fixed weight."""

import json

import numpy as np

from .acoustic import score_windows
from .audio_expansion import EXPERIMENT
from .audio_integrity import quarantine
from .audio_transfer import inputs, training_features
from .config import MODELS
from .features import decode_audio
from .open_set import classification_metrics
from .train_calls import load_inputs, session_splits
from .train_screened import fit_ridge_classifier


def weak_bag(encoder, samples, target):
    """Reuse the focal protocol. Only the pooled representation receives a file label."""
    if target.sum() != 1 or not len(samples):
        raise ValueError("Expected one known label and nonempty audio")
    starts = np.linspace(
        0, max(0, len(samples) - 128000), min(12, int(np.ceil(len(samples) / 128000)))
    )
    windows = []
    for start in np.rint(starts).astype(int):
        clip = samples[start : start + 128000]
        windows.append(np.pad(clip, (0, 128000 - len(clip))))
    prior, x = encoder.encode(windows, sample_rate=32000)
    selected = np.argsort(prior[:, target].ravel())[-2:]
    return x[selected].mean(0)


def new_bags(items, folder, model):
    x, y = [], []
    for item in items:
        if (
            item["split"] != "development"
            or item["state"] != "kerala"
            or item["labels"] != item["all_labels"]
            or not item["local"]
        ):
            raise ValueError("Invalid training file or split")
        target = np.array([s in item["labels"] for s in model.audio_classes])
        samples = decode_audio(folder / item["id"], sample_rate_target=32000, local_only=True)
        x.append(weak_bag(model.birdnet, samples, target))
        y.append(target)
    return np.stack(x), np.stack(y)


def validation(items, folder, model):
    """Refit the same ranking head twice. Freeze the production and screened checkpoints."""
    info = json.loads((MODELS / "birdnet_screened/birdnet_metrics.json").read_text())
    bundle = model.transfer
    if bundle["selected_candidate"] != "ridge_expanded":
        raise ValueError("Expected the frozen expanded Ridge head")
    rows, classes = load_inputs()
    if classes != model.audio_classes:
        raise ValueError("Taxonomy mismatch")
    split = quarantine(rows, session_splits(rows), info["quarantined_files"])
    train = np.flatnonzero((split == "train") & np.array([r["kind"] == "known" for r in rows]))
    base = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz")
    validation = base.subset(np.flatnonzero(split == "validation"))
    extra_rows = list(map(json.loads, (EXPERIMENT / "manifest.jsonl").read_text().splitlines()))
    previous = inputs(extra_rows, classes, EXPERIMENT / "features.npz")
    extra = training_features(
        previous.subset([i for i, r in enumerate(extra_rows) if r["split"] == "train"])
    )
    added = new_bags(items, folder, model)
    # Retain equal aggregate influence for original, strong and weak sources.
    pooled = tuple(np.vstack(pair) for pair in zip(extra["focal"], added, strict=True))
    report = {
        "new_recordings": len(items),
        "old_weak": len(extra["focal"][0]),
        "original": len(train),
    }
    for key, focal in (("screened", extra["focal"]), ("plus_kerala", pooled)):
        head = fit_ridge_classifier(base.x[train], base.y[train], (extra["strong"], focal))
        if key == "screened":
            np.testing.assert_allclose(
                head.predict_proba(validation.x),
                bundle["classifier"].predict_proba(validation.x),
                rtol=1e-5,
                atol=1e-6,
            )
        scores, noise, _, _ = score_windows(
            {**bundle, "classifier": head},
            validation.prior,
            validation.x,
            validation.context,
            model.birdnet.matched,
        )
        report[key] = classification_metrics(
            scores,
            validation.x,
            noise,
            validation.y,
            [r["kind"] for r in validation.rows],
            classes,
            bundle["prototypes"],
            bundle["calibration"],
            True,
            bundle["novelty_model"],
            validation.context,
        )
    return report
