"""Fit training-only contrast models on paired audio. Never touch production checkpoints."""

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.collect_paired_audio import OUT as PRIOR
from scripts.collect_verified_calls import lock
from src.audio_expansion import EXPERIMENT
from src.audio_integrity import quarantine
from src.audio_transfer import inputs
from src.audit_timing import CUTOFF
from src.batch import offline
from src.birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from src.check_audio_sessions import windows
from src.config import MODELS, ROOT
from src.evaluate_audio_rank import training_pools
from src.evaluate_audio_review import encode, evidence
from src.train_calls import load_inputs, session_splits
from src.train_screened import fit_ridge_classifier, select_threshold

from .collect import OUT, eligible, training_exclusions
from .repair import align, checked_inventory, disposition

TRAIN = OUT / "training"
FIT = TRAIN / "fit"


def training_rows(rows, pairs, files, held, inventory):
    """Build both arms with the same windows. Unknown and unresolved labels are excluded."""
    original, corrected = [], []
    for row in rows:
        path = ROOT / row["path"]
        if (
            path not in pairs
            or path.parent != TRAIN / "media"
            or pairs[path].parent != path.parent
            or not eligible(path.name, set(), held)
        ):
            raise ValueError("Training session overlaps protected data or lacks a pair")
        item = inventory[pairs[path].name]
        if item["western"] != path.name or item["split"] != "train":
            raise ValueError("Expected a verified training pair")
        status = files[path.name]
        if status["type_a"] != pairs[path].name:
            raise ValueError("Unmatched timing metadata")
        action = disposition(status["western_rank"], status["type_a_rank"])
        if row["kind"] != "known" or action == "unresolved":
            continue
        raw = dict(
            row, split="train", source_url=item["western_url"], license=item["western_license"]
        )
        original.append(raw)
        updated = raw.copy()
        if action == "replace":
            updated.update(
                path=str(pairs[path].relative_to(ROOT)),
                source="India Ecoacoustics Type A",
                source_id=pairs[path].name,
                source_url=item["source"],
                license=item["license"],
            )
        corrected.append(updated)
    if not corrected:
        raise ValueError("No aligned training windows")
    return original, corrected


def training_filter(rows, split, audit):
    """Only use training windows that pass the pre-existing spectral timing check."""
    if audit["cutoff"] != CUTOFF:
        raise ValueError("Changed timing cutoff")
    selected = []
    for i, (row, role) in enumerate(zip(rows, split, strict=True)):
        if role != "train" or row["kind"] != "known":
            continue
        if row["split"] != "train":
            raise ValueError("Unexpected held-out training row")
        if row["source"].startswith("Western"):
            rank = audit["files"][Path(row["path"]).name]["alignment_percentile"]
            if disposition(rank) != "retain":
                continue
        selected.append(i)
    return selected


def summarize(head_scores, validation):
    truth = validation.y
    hit = truth[np.arange(len(truth)), head_scores.argmax(1)]
    f1, cutoff = select_threshold(head_scores, truth)
    return {"top1_hits": int(hit.sum()), "macro_f1": f1, "threshold": cutoff}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = checked_inventory(training=True)
    alignment = align(pairs, device, training=True)
    rows, classes = load_inputs()
    files = {r["western"]: r for r in alignment["files"]}
    # windows() creates generic evaluation records. Only the separate training inventory
    # can enter this function, and it must pass a second session/time exclusion check.
    pairs = {p: q for p, q in pairs.items() if p.name in files}
    held = training_exclusions()
    raw, repaired = training_rows(
        windows(list(pairs), classes),
        pairs,
        files,
        held,
        json.loads((TRAIN / "inventory.json").read_text()),
    )
    FIT.mkdir(exist_ok=True)
    lock(FIT / "paired_manifest.json", repaired)
    encoder = BirdnetEncoder(device, classes, BIRDNET_ALIASES)
    if not encoder.matched.all():
        raise ValueError("Missing species mapping")
    original = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz")
    expanded = inputs(
        [json.loads(line) for line in (EXPERIMENT / "manifest.jsonl").read_text().splitlines()],
        classes,
        EXPERIMENT / "features.npz",
    )
    extra = tuple(training_pools(expanded).values())
    info = json.loads((MODELS / "birdnet_screened/birdnet_metrics.json").read_text())
    split = quarantine(rows, session_splits(rows), info["quarantined_files"])
    known = np.array([r["kind"] == "known" for r in rows])
    prior = {r["western_ghats"] for r in json.loads((PRIOR / "plan.json").read_text()).values()}
    duplicates = {
        name for r in json.loads((TRAIN / "duplicates.json").read_text()) for name in r["files"]
    }
    before = int(((split == "train") & known).sum())
    split = quarantine(rows, split, prior)
    after_prior = int(((split == "train") & known).sum())
    split = quarantine(rows, split, duplicates)
    for name in {
        Path(r["path"]).name
        for r, role in zip(rows, split, strict=True)
        if role == "train" and r["source"].startswith("Western")
    }:
        if not eligible(name, prior, held):
            raise ValueError("Inherited training file overlaps a held session")
    all_train = np.flatnonzero((split == "train") & known)
    audit = json.loads((MODELS / "acoustic_targeted/timing.json").read_text())
    selected = training_filter(rows, split, audit)
    cleaned = original.subset(selected)
    lock(FIT / "trusted_training_ids.json", [r["id"] for r in cleaned.rows])
    validation = original.subset(np.flatnonzero((split == "validation") & known))
    baseline = evidence(validation, joblib.load(MODELS / "birdnet_transfer.joblib"))[0]
    report = {
        "known_validation_windows": len(validation.rows),
        "excluded_prior_audit_windows": before - after_prior,
        "excluded_new_duplicate_windows": after_prior - len(all_train),
        "training_windows": len(all_train),
        "retained": len(cleaned.rows),
        "new_training_windows": len(raw),
        "paired_actions": dict(Counter(row["action"] for row in files.values())),
        "default": summarize(baseline, validation),
        "arms": {},
    }
    # Same external training pools, regularization and blend search for every arm.
    for name, pool, added in [
        ("all", original.subset(all_train), None),
        ("timing", cleaned, None),
        ("paired_original", cleaned, raw),
        ("paired_corrected", cleaned, repaired),
    ]:
        x, y = pool.x, pool.y
        if added:
            features = encode(added, classes, encoder)
            x, y = np.vstack((x, features.x)), np.vstack((y, features.y))
        head = fit_ridge_classifier(x, y, extra)
        local = head.predict_proba(validation.x)
        scores = {}
        for w in (0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
            scores[str(w)] = summarize((1 - w) * validation.prior + w * local, validation)
        report["arms"][name] = scores
        if name == "paired_corrected":
            joblib.dump(
                {
                    "classes": classes,
                    "classifier": head,
                    "aliases": BIRDNET_ALIASES,
                    "scope": "Validation-only ranking study. No production gate.",
                },
                FIT / "ridge.joblib",
            )
    (FIT / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    torch.set_num_threads(3)
    with offline(), threadpool_limits(limits=1):
        main()
