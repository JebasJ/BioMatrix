"""Compare frozen models on the original split and on untouched site/date sessions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from .acoustic import encode_windows, legacy_inputs, load_detector, score_windows, window_batches
from .birdnet_features import BirdnetEncoder
from .config import DATA, MODELS, SEED
from .prepare import canonical, read_rows, strong_windows
from .train_calls import load_inputs, session

OUT = MODELS / "acoustic_candidate"


def extra_rows(classes):
    """Never add external evaluation recordings to the training manifest."""
    directory = DATA / "Western_Ghats" / "external_test"
    files = json.loads((directory / "selection.json").read_text())
    existing = {session(r) for r in load_inputs()[0]}
    names = {
        r["Species eBird Code"]: canonical(r["Scientific Name"])
        for r in read_rows("Western_Ghats/species.csv")
    }
    annotations = defaultdict(list)
    for a in read_rows("Western_Ghats/annotation.csv"):
        if a["Filename"] in files and float(a["End Time (s)"]) > float(a["Start Time (s)"]):
            annotations[a["Filename"]].append(
                (
                    float(a["Start Time (s)"]),
                    float(a["End Time (s)"]),
                    names.get(a["Species eBird Code"], "Unidentified biological observation"),
                )
            )
    records = []
    for file in files:
        if Path(file).name != file or not annotations[file]:
            raise ValueError("Invalid external recording")
        key = session({"source": "Western Ghats", "path": file})
        if key in existing:
            raise ValueError("External session overlaps previous data")
        existing.add(key)
        for r in strong_windows(
            directory / file, annotations[file], "external:" + file, "Western Ghats"
        ):
            r.split = "test"
            if not set(r.labels) <= set(classes):
                r.kind = "unknown"
            records.append(r.model_dump())
    return records


def recording_features(rows, candidate, device):
    encoder = BirdnetEncoder(device, candidate["classes"], candidate["aliases"])
    detector = load_detector(candidate, device)
    batches = []
    order = []
    for indices, clips in window_batches(rows):
        order.extend(indices)
        batches.append(encode_windows(encoder, clips, detector))
    restore = np.argsort(order)
    p, x, c, d = [np.concatenate(values)[restore] for values in zip(*batches)]
    return p, x, c, d, encoder.matched, encoder.exact_matched


def external_inputs(rows, candidate, device):
    p, x, c, d, matched, exact_matched = recording_features(rows, candidate, device)
    old, original = legacy_inputs(p, c, exact_matched)
    baseline = joblib.load(MODELS / "birdnet_transfer.joblib")
    if baseline["classes"] != candidate["classes"] or baseline.get("aliases"):
        raise ValueError("Baseline and candidate vocabularies differ")
    return (
        score_windows(baseline, old, x, original, exact_matched),
        score_windows(candidate, p, x, c, matched, d),
    )


def original_inputs(out=OUT):
    rows, classes = load_inputs()
    records = [r for r in rows if r["split"] == "test"]

    def saved(folder):
        with np.load(folder / "birdnet_test.npz") as results:
            index = json.loads((folder / "birdnet_metrics.json").read_text())
            if index["classes"] != classes:
                raise ValueError("Mismatched species order")
            suffix = "context" if folder == MODELS else "mapped"
            with np.load(MODELS / f"birdnet_features_{suffix}.npz") as d:
                ids = dict(zip(d["indices"], d["ids"]))
            positions = {ids[i]: j for j, i in enumerate(results["indices"])}
            expected = [r["id"] for r in records]
            if len(positions) != len(results["indices"]) or set(positions) != set(expected):
                raise ValueError("Mismatched test windows")
            order = [positions[name] for name in expected]
            return tuple(
                results[k][order] for k in ("probabilities", "noise", "novelty", "outcomes")
            )

    return records, saved(MODELS), saved(out)


def interval(hit_diff, groups):
    # Paired block bootstrap. Resample whole site/date groups, not adjacent windows.
    rng = np.random.default_rng(SEED)
    _, ids = np.unique(groups, return_inverse=True)
    totals = np.bincount(ids, weights=hit_diff)
    counts = np.bincount(ids)
    draws = rng.integers(0, len(counts), size=(2000, len(counts)))
    changes = totals[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(changes, [0.025, 0.975]).tolist()


def call_breakdown(targets, kinds, scores, outcome, classes):
    """Separate single-species errors and joint retrieval of familiar and unfamiliar calls."""
    known = kinds == "known"
    unknown = kinds == "unknown"
    top = scores.argmax(1)
    hit = targets[np.arange(len(scores)), top]
    single = known & (targets.sum(1) == 1)
    mixed = unknown & targets.any(1)
    flag = outcome == "unknown"
    return {
        "single_species": {
            name: {
                "windows": int((single & targets[:, i]).sum()),
                "correct": int((single & targets[:, i] & hit).sum()),
            }
            for i, name in enumerate(classes)
            if (single & targets[:, i]).any()
        },
        "multiple_known": int((known & ~single).sum()),
        "multiple_known_correct": int((known & ~single & hit).sum()),
        "mixed": int(mixed.sum()),
        "mixed_known_correct": int((mixed & hit).sum()),
        "mixed_flagged": int((mixed & flag).sum()),
        "mixed_both_correct": int((mixed & hit & flag).sum()),
        "only_unknown": int((unknown & ~mixed).sum()),
        "only_unknown_flagged": int((unknown & ~mixed & flag).sum()),
    }


def compare(rows, baseline, candidate, classes, out=OUT):
    kinds = np.array([r["kind"] for r in rows])
    groups = np.array([session(r) for r in rows])
    known = kinds == "known"
    unknown = kinds == "unknown"
    bio = known | unknown
    targets = np.array([[n in r["labels"] for n in classes] for r in rows])
    truth = targets[known]
    active = truth.sum(0) > 0
    report = {
        "windows": len(rows),
        "sessions": len(set(groups)),
        "known_sessions": len(set(groups[known])),
        "known": int(known.sum()),
        "unknown": int(unknown.sum()),
        "represented_species": int(active.sum()),
    }
    for name, species, gate in [
        ("baseline", baseline, baseline),
        ("candidate", candidate, candidate),
        ("hybrid", candidate, baseline),
    ]:
        probs = species[0][known]
        novelty = gate[2]
        outcome = np.asarray(gate[3])
        top = probs.argmax(1)
        threshold = json.loads(
            ((MODELS if name == "baseline" else out) / "birdnet_metrics.json").read_text()
        )["calibration"]["species_threshold"]
        pred = probs >= threshold
        pred[np.arange(len(top)), top] = True
        hits = truth[np.arange(len(top)), top]
        accepted = hits & (outcome[known] == "known")
        reported = int((outcome == "known").sum())
        if name == "baseline":
            base_hits = hits.astype(int)
        report[name] = {
            "correct_top1": int(hits.sum()),
            "calls": call_breakdown(targets, kinds, species[0], outcome, classes),
            "top1": float(hits.mean()),
            "session_top1": float(
                np.mean([hits[groups[known] == g].mean() for g in np.unique(groups[known])])
            ),
            "correct_accepted": int(accepted.sum()),
            "reported_known": reported,
            "correct_share_of_reported": float(accepted.sum() / reported) if reported else None,
            "macro_f1": float(
                f1_score(truth[:, active], pred[:, active], average="macro", zero_division=0)
            ),
            "unknown_recall": float((outcome[unknown] == "unknown").mean()),
            "known_false_unknown_rate": float((outcome[known] == "unknown").mean()),
            "unknown_auroc": float(roc_auc_score(unknown[bio], novelty[bio])),
            "noise_f1": float(f1_score(kinds == "noise", outcome == "noise"))
            if (~bio).any()
            else None,
            "paired_top1_delta_95pct": interval(hits.astype(int) - base_hits, groups[known]),
        }
    return report


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targeted", action="store_true", help="Evaluate the targeted expansion.")
    args = parser.parse_args()
    out = MODELS / "acoustic_targeted" if args.targeted else OUT
    model = joblib.load(out / "birdnet_transfer.joblib")
    classes = model["classes"]
    result = {"original": compare(*original_inputs(out), classes, out)}
    external = extra_rows(classes)
    if args.targeted:
        from .targeted_audio import load_rows

        if {session(r) for r in load_rows()} & {session(r) for r in external}:
            raise ValueError("Targeted audio overlaps external evaluation")
    input_pair = external_inputs(external, model, "cuda" if torch.cuda.is_available() else "cpu")
    result["external"] = compare(external, *input_pair, classes, out)
    (out / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
