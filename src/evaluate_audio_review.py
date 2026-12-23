"""Validation-only audio review selection and frozen comparisons on identical windows."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import product

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.collect_verified_calls import OUT as VERIFIED
from scripts.collect_verified_calls import selection

from .acoustic import legacy_inputs, score_windows, window_batches
from .audio_expansion import EXPERIMENT, FOCAL, INDIA, pcm_digest
from .audio_review import MARGIN_REVIEW, ReviewPolicy, review_decisions
from .audio_transfer import Samples, inputs
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files, windows
from .config import MODELS, PROCESSED, ROOT
from .evaluate import compare, matched_pairs, split_evidence
from .evaluate_acoustic import extra_rows, interval
from .prepare import strong_windows
from .train_calls import load_inputs, session
from .train_screened import make_audio_evidence

OUT = MODELS / "audio_review"


def evidence(samples, bundle):
    exact = np.array([name not in BIRDNET_ALIASES for name in bundle["classes"]])
    p, c = legacy_inputs(samples.prior, samples.context, exact)
    return score_windows(bundle, p, samples.x, c, exact)


def masks(samples, scores):
    kinds = np.array([r["kind"] for r in samples.rows])
    top = scores.argmax(1)
    known = kinds == "known"
    unknown = kinds == "unknown"
    return {
        "known": known,
        "correct": known & samples.y[np.arange(len(top)), top],
        "unknown": unknown,
        "mixed": unknown & samples.y.any(1),
        "pure": unknown & ~samples.y.any(1),
        "noise": kinds == "noise",
    }


def counts(m, status):
    accepted = status == "known"
    correct = int((accepted & m["correct"]).sum())
    total = int(accepted.sum())
    return {
        "accepted": total,
        "correct_accepted": correct,
        "wrong_accepted": total - correct,
        "precision": correct / total if total else None,
        "identification_f1": 2 * correct / (total + int(m["known"].sum()))
        if m["known"].any()
        else None,
        "false_known": int((accepted & m["unknown"]).sum()),
        "mixed_accepted": int((accepted & m["mixed"]).sum()),
        "noise_accepted": int((accepted & m["noise"]).sum()),
        "correct_by_decision": dict(Counter(status[m["correct"]].tolist())),
        "unknown_by_decision": dict(Counter(status[m["unknown"]].tolist())),
    }


def select_policy(samples, scores, outcomes):
    """Maximize correct identification F1 under validation safety constraints."""
    if not samples.rows or any(r["split"] != "validation" for r in samples.rows):
        raise ValueError("Selection requires validation data exclusively")
    m = masks(samples, scores)
    if not m["known"].any() or not m["unknown"].any():
        raise ValueError("Missing validation category")
    reference = counts(m, np.asarray(outcomes))
    feasible = []
    limits = ("wrong_accepted", "false_known", "mixed_accepted", "noise_accepted")
    for gap, confidence, outside in product(range(0, 201, 25), range(3, 10), range(5)):
        policy = ReviewPolicy(gap / 1000, confidence / 10, float(outside))
        updated = review_decisions(scores, samples.prior, samples.context, outcomes, policy)
        result = counts(m, np.asarray(updated))
        if result["correct_accepted"] < reference["correct_accepted"]:
            continue
        if all(result[k] <= reference[k] for k in limits):
            feasible.append((result["identification_f1"], -result["false_known"], policy))
    if not feasible or max(feasible)[0] <= reference["identification_f1"]:
        raise ValueError("No validation improvement over default")
    return max(feasible)[2], len(feasible)


def session_diagnostics(m, groups, status, novelty):
    """Separate concentration of false accepts from the quality of the novelty ranking."""
    false = m["unknown"] & (status == "known")
    ranked = Counter(groups[false].tolist()).most_common()
    other = m["unknown"] & ~np.isin(groups, [name for name, _ in ranked[:3]])
    select = m["correct"] | m["pure"]
    return {
        "unknown_groups": len(np.unique(groups[m["unknown"]])),
        "groups_with_false_known": len(ranked),
        "top_three_false_known": [n for _, n in ranked[:3]],
        "remaining_unknown": int(other.sum()),
        "remaining_false_known": int((false & other).sum()),
        "pure_vs_correct_novelty_auc": (
            float(roc_auc_score(m["pure"][select], novelty[select]))
            if m["pure"].any() and m["correct"].any()
            else None
        ),
    }


def compare_policy(samples, pred, groups):
    scores, _, _, original = pred
    base = np.asarray(original)
    new = np.asarray(review_decisions(scores, samples.prior, samples.context, base))
    return compare_decisions(samples, scores, groups, base, new, "margin_review"), new


def compare_decisions(samples, scores, groups, base, new, name):
    """Measure matched changes in acceptance with session-level paired intervals."""
    groups = np.asarray(groups)
    m = masks(samples, scores)
    delta = (new == "known").astype(int) - (base == "known").astype(int)
    result = {
        "support": {name: int(mask.sum()) for name, mask in m.items()},
        "groups": len(np.unique(groups)),
        "default": counts(m, base),
        name: counts(m, new),
        "demoted": int((delta < 0).sum()),
        "promoted": int((delta > 0).sum()),
        "unknown_or_noise_changed": int(
            ((new != base) & np.isin(base, ["noise", "unknown"])).sum()
        ),
    }
    for key, mask, effect in (
        ("false_known", m["unknown"], delta),
        ("correct_accepted", m["known"], delta * m["correct"]),
    ):
        if mask.any():
            result[key + "_delta_95pct"] = interval(effect[mask], groups[mask])
            changes = [effect[mask & (groups == g)].mean() for g in np.unique(groups[mask])]
            result[key + "_mean_group_delta"] = float(np.mean(changes))
    return result


def pair_results(rows, classes, pred, decisions):
    image = split_evidence("image", "test")
    evidence_rows = make_audio_evidence(rows, classes, *pred[:3], decisions)
    same, different = matched_pairs(evidence_rows, image, "test")
    return {"clean": compare(same, "gated"), "mismatch": compare(different, "gated")}


def encode(rows, classes, encoder):
    batches, order = [], []
    for ids, clips in window_batches(rows):
        order.extend(ids)
        batches.append(encoder.encode(clips, 32000, return_context=True))
    if sorted(order) != list(range(len(rows))) or not rows:
        raise ValueError("Incomplete audio batch")
    prior, features, context = [np.concatenate(col)[np.argsort(order)] for col in zip(*batches)]
    y = np.array([[c in row["labels"] for c in classes] for row in rows])
    return Samples(rows, features, prior, context, y)


def existing_audio_hashes(held_paths):
    """Check expansion media against prior training and evaluation audio."""
    existing = {
        ROOT / r["path"]
        for r in map(json.loads, (PROCESSED / "audio_index.jsonl").read_text().splitlines())
    }
    existing.update(held_paths)
    existing.update((ROOT / "data/Western_Ghats").glob("*/WGH_*.flac"))
    for directory in (INDIA, FOCAL):
        previous = json.loads((directory / "inventory.json").read_text())
        if isinstance(previous, dict):
            previous = previous.values()
        existing.update(directory / r["id"] for r in previous)
    return {pcm_digest(path) for path in sorted(existing)}


def verified_rows(classes, held_paths):
    records = json.loads((VERIFIED / "inventory.json").read_text())
    plan = selection()
    if set(records) != set(plan) or not records:
        raise ValueError("Verified session plan changed")
    prior_pcm = existing_audio_hashes(held_paths)
    focal_check = FOCAL.parent / "focal_check" / "inventory.json"
    if focal_check.exists():
        prior_pcm.update(r["pcm_sha256"] for r in json.loads(focal_check.read_text()))
    rows = []
    for name, row in records.items():
        path = VERIFIED / name
        if (
            any(row[k] != v for k, v in plan[name].items())
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError("Changed verified recording or metadata")
        digest = pcm_digest(path)
        if digest in prior_pcm:
            raise ValueError("Duplicate audio in independent evaluation")
        prior_pcm.add(digest)
        clips = list(strong_windows(path, row["annotations"], "verified:" + name, "India A"))
        if not clips:
            raise ValueError("No usable verified bird calls")
        for clip in clips:
            if set(clip.labels).intersection(classes):
                raise ValueError("Known species present in unknown reference")
            clip.kind, clip.split = "unknown", "test"
            rows.append({**clip.model_dump(), "group": row["session"]})
    return rows


def unknown_breakdown(sample, groups, decisions):
    """Count abstentions separately from explicit novelty detection on new calls."""
    if not all(r["kind"] == "unknown" for r in sample.rows):
        raise ValueError("Expected exclusively unfamiliar reference calls")
    results = {}
    for name, statuses in decisions.items():
        status = np.asarray(statuses)
        if len(status) != len(groups):
            raise ValueError("Unaligned unknown decisions")
        results[name] = {
            "decisions": dict(Counter(status.tolist())),
            "equal_group_false_known": float(
                np.mean([(status[groups == g] == "known").mean() for g in np.unique(groups)])
            ),
            "groups_with_false_known": len(set(groups[status == "known"])),
            "unknown_recall": float((status == "unknown").mean()),
        }
    return results


def main(include_verified):
    torch.set_num_threads(4)
    rows, classes = load_inputs()
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    if bundle["classes"] != classes or bundle.get("aliases"):
        raise ValueError("Expected original production vocabulary")
    data = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz")
    val = data.subset([j for j, row in enumerate(rows) if row["split"] == "validation"])
    vp = evidence(val, bundle)
    best, eligible = select_policy(val, vp[0], vp[3])
    if best != MARGIN_REVIEW:
        raise ValueError(f"Validation policy changed: {best}. Stop before evaluating test sets.")
    report = {"policy": best._asdict(), "selection": "validation only", "feasible": eligible}
    report["model_sha256"] = hashlib.sha256(
        (MODELS / "birdnet_transfer.joblib").read_bytes()
    ).hexdigest()
    report["validation"], _ = compare_policy(val, vp, list(map(session, val.rows)))
    print("Locked policy", best, "eligible", eligible, flush=True)
    test = data.subset([j for j, row in enumerate(rows) if row["split"] == "test"])
    tp = evidence(test, bundle)
    report["original"], decisions = compare_policy(test, tp, list(map(session, test.rows)))
    report["pairs"] = {
        "default": pair_results(test.rows, classes, tp, tp[3]),
        "margin_review": pair_results(test.rows, classes, tp, decisions),
    }
    more = inputs(extra_rows(classes), classes, EXPERIMENT / "additional.npz")
    external = inputs(
        list(map(json.loads, (EXPERIMENT / "manifest.jsonl").read_text().splitlines())),
        classes,
        EXPERIMENT / "features.npz",
    )
    strong = external.subset(
        [
            i
            for i, row in enumerate(external.rows)
            if row["source"] == "strong" and row["split"] == "holdout"
        ]
    )
    paths, _, _ = checked_files()
    encoder = BirdnetEncoder(
        torch.device("cuda" if torch.cuda.is_available() else "cpu"), classes, BIRDNET_ALIASES
    )
    reserved = encode(windows(paths, classes), classes, encoder)
    reference = json.loads((MODELS / "birdnet_screened/session_check.json").read_text())
    checkpoint = MODELS / "birdnet_screened/birdnet_transfer.joblib"
    if reference["models_sha256"] != {
        "baseline": report["model_sha256"],
        "screened_full": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }:
        raise ValueError("Checkpoints differ from the reserved session comparison")
    screened = joblib.load(checkpoint)
    if screened["classes"] != classes or screened.get("aliases") != BIRDNET_ALIASES:
        raise ValueError("Screened vocabulary changed")
    cohorts = {"additional": more, "timed": strong, "reserved": reserved}
    if include_verified:
        cohorts["verified_unknown"] = encode(verified_rows(classes, paths), classes, encoder)
    for label, sample in cohorts.items():
        groups = np.array([r["group"] if "group" in r else session(r) for r in sample.rows])
        pred = evidence(sample, bundle)
        result, updated = compare_policy(sample, pred, groups)
        if label in ("reserved", "verified_unknown"):
            second = score_windows(
                screened, sample.prior, sample.x, sample.context, encoder.matched
            )
        if label == "verified_unknown":
            result["by_model"] = unknown_breakdown(
                sample,
                groups,
                {"default": pred[3], "margin_review": updated, "screened_full": second[3]},
            )
            result["species"] = sorted({name for r in sample.rows for name in r["labels"]})
        if label == "reserved":
            alias = np.array([name in BIRDNET_ALIASES for name in classes])
            alias_hits = alias[pred[0].argmax(1)] & masks(sample, pred[0])["correct"]
            outside_changed = sample.prior[:, alias].max(1) > sample.context[:, 0]
            result["correct_alias_hits"] = int(alias_hits.sum())
            result["alias_hits_also_leading_outside"] = int((alias_hits & outside_changed).sum())
            result["alias_hits_by_decision"] = dict(
                Counter(np.asarray(pred[3])[alias_hits].tolist())
            )
            for arm, prediction in (("default", pred), ("screened_full", second)):
                m = masks(sample, prediction[0])
                status = np.asarray(prediction[3])
                result[arm + "_diagnostics"] = session_diagnostics(m, groups, status, prediction[2])
                result[arm + "_diagnostics"]["counts"] = counts(m, status)
                expected = reference["baseline" if arm == "default" else arm]
                if expected["correct_top1"] != int(m["correct"].sum()) or any(
                    expected[k] != result[arm + "_diagnostics"]["counts"][k]
                    for k in ("false_known", "correct_accepted")
                ):
                    raise ValueError("Frozen session predictions differ from prior evaluation")
        report[label] = result
    OUT.mkdir(exist_ok=True)
    path = OUT / ("verified.json" if include_verified else "comparison.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for label in ("validation", "original", *cohorts):
        print(
            label,
            [
                (v["correct_accepted"], v["false_known"], v["wrong_accepted"])
                for v in (report[label][k] for k in ("default", "margin_review"))
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verified",
        action="store_true",
        help="Include the separate India A unknown-only evaluation.",
    )
    with offline(), threadpool_limits(limits=1):
        main(parser.parse_args().verified)
