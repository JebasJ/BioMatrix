"""Select a training-reference check on validation, then replay the frozen policy offline."""

import argparse
import json
from itertools import product

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .acoustic import legacy_inputs
from .audio_expansion import EXPERIMENT
from .audio_rank import OUT as BANK
from .audio_rank import (
    digest,
    load_ranker,
    load_references,
    rank_scores,
    reference_votes,
    rerank_known,
)
from .audio_review import REFERENCE_REVIEW, ReferencePolicy, reference_decisions, review_decisions
from .audio_transfer import inputs
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files, windows
from .config import MODELS
from .evaluate_audio_rank import training_pools
from .evaluate_audio_review import (
    compare_decisions,
    counts,
    encode,
    evidence,
    masks,
    pair_results,
    verified_rows,
)
from .evaluate_monotonic import grouped_novelty
from .perch import datasets
from .train_calls import session, session_splits

OUT = MODELS / "audio_review" / "reference.json"


def select_policy(sample, scores, votes, original, grouped):
    """Require safe acceptance counts with both saved and cross-fitted novelty decisions."""
    if not sample.rows or any(r["split"] != "validation" for r in sample.rows):
        raise ValueError("Selection requires validation rows exclusively")
    m = masks(sample, scores)
    if not all(m[key].any() for key in ("known", "unknown", "noise")):
        raise ValueError("Missing validation category")
    arms = [np.asarray(x) for x in (original, grouped)]
    baselines = [counts(m, x) for x in arms]
    candidates = []
    for params in product(
        (0.005, 0.025, 0.05, 0.10, 0.20),
        (0, 0.05, 0.10),
        (0.02, 0.05, 0.10, 0.20, 0.40),
        (0.20, 0.30, 0.40, 0.50),
    ):
        policy = ReferencePolicy(*params)
        f1 = []
        for old, baseline in zip(arms, baselines, strict=True):
            new = np.asarray(
                reference_decisions(scores, sample.prior, sample.context, votes, old, policy)
            )
            metrics = counts(m, new)
            retained = int(((new == "known") & (old == "known") & m["correct"]).sum())
            if (
                retained < 0.80 * baseline["correct_accepted"]
                or metrics["correct_accepted"] < baseline["correct_accepted"]
                or any(
                    metrics[k] > baseline[k]
                    for k in ("wrong_accepted", "false_known", "mixed_accepted", "noise_accepted")
                )
            ):
                break
            f1.append(metrics["identification_f1"])
        else:
            candidates.append((sum(f1) / len(f1), policy))
    if not candidates or max(candidates)[0] <= np.mean([v["identification_f1"] for v in baselines]):
        raise ValueError("No validation improvement over default")
    return max(candidates)[1], len(candidates)


def compare(sample, scores, votes, original):
    groups = [r["group"] if "group" in r else session(r) for r in sample.rows]
    base = np.asarray(original)
    new = np.asarray(reference_decisions(scores, sample.prior, sample.context, votes, base))
    result = compare_decisions(sample, scores, groups, base, new, "reference_review")
    if result["unknown_or_noise_changed"]:
        raise ValueError("Changed a noise or unknown decision")
    m = masks(sample, scores)
    margin = review_decisions(scores, sample.prior, sample.context, base)
    result["margin_review"] = counts(m, np.asarray(margin))
    result["correct_lost"] = int((m["correct"] & (base == "known") & (new != "known")).sum())
    result["correct_recovered"] = int((m["correct"] & (base != "known") & (new == "known")).sum())
    return result, new


def compare_ranking(sample, scores, votes, ridge, original):
    """Check both orders on isolated validation clips without changing the frozen policy."""
    if not sample.rows or any(r["split"] != "validation" for r in sample.rows):
        raise ValueError("Rank and review comparison requires validation rows exclusively")
    proposed = rank_scores(sample.prior, ridge, votes)

    def review(values):
        return np.asarray(
            reference_decisions(values, sample.prior, sample.context, votes, original)
        )

    reviewed = review(scores)
    ranked = rerank_known(scores, proposed, original)
    trials = {
        "review": (scores, reviewed),
        "rank_then_review": (ranked, review(ranked)),
        "review_then_rank": (rerank_known(scores, proposed, reviewed), reviewed),
    }
    result = {}
    for key, (values, decisions) in trials.items():
        m = masks(sample, values)
        result[key] = {"top1": int(m["correct"].sum()), **counts(m, decisions)}
    return result


def validate(sample, bundle, bank, *, ranker=None):
    scores, noise, _, original = evidence(sample, bundle)
    exact = np.array([name not in BIRDNET_ALIASES for name in bundle["classes"]])
    _, outside = legacy_inputs(sample.prior, sample.context, exact)
    ev = {"scores": scores, "noise": noise, "embedding": sample.x, "out_leg": outside}
    kinds = np.array([r["kind"] for r in sample.rows])
    _, grouped = grouped_novelty(ev, sample.rows, kinds, bundle)
    votes = reference_votes(sample.x, *bank)
    best, eligible = select_policy(sample, scores, votes, original, grouped)
    if best != REFERENCE_REVIEW:
        raise ValueError(f"Validation policy changed to {best}. Stopping before test replay.")
    print("Locked on validation", best, "eligible", eligible, flush=True)
    report = {
        "policy": best._asdict(),
        "eligible": eligible,
        "reference_recordings": len(bank[0]),
        "bank_sha256": digest(BANK / "references.npz"),
        "model_sha256": digest(MODELS / "birdnet_transfer.joblib"),
        "validation": compare(sample, scores, votes, original)[0],
        "validation_grouped": compare(sample, scores, votes, grouped)[0],
    }
    if ranker is not None:
        ridge = ranker.predict_proba(sample.x)
        report["ranking"] = {
            name: compare_ranking(sample, scores, votes, ridge, decisions)
            for name, decisions in (("saved", original), ("grouped", grouped))
        }
    return report


def main(validation_only=False, extended=False, compare_rank=False):
    torch.set_num_threads(4)
    classes, parts = datasets()
    rows = parts["original"]
    roles = session_splits(rows)
    data = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz")
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    if (
        bundle["classes"] != classes
        or bundle.get("aliases")
        or not bundle.get("use_global_context")
    ):
        raise ValueError("Expected the original BirdNET head")
    encoder = BirdnetEncoder(
        torch.device("cuda" if torch.cuda.is_available() else "cpu"), classes, BIRDNET_ALIASES
    )
    bank = load_references(classes, encoder.model_path)
    external = inputs(parts["expansion"], classes, EXPERIMENT / "features.npz")
    focal = training_pools(external)["focal"]
    if not all(np.array_equal(a, b) for a, b in zip(bank, focal, strict=True)):
        raise ValueError("Bank differs from the training-only focal recordings")
    ranker = load_ranker(classes, encoder.model_path)[0] if compare_rank else None
    report = validate(
        data.subset(np.flatnonzero(roles == "validation")), bundle, bank, ranker=ranker
    )
    if compare_rank:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.with_name("rank_validation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    if validation_only or compare_rank:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    paths, _, _ = checked_files()
    cohorts = {
        "original": data.subset(np.flatnonzero(roles == "test")),
        "additional": inputs(parts["additional"], classes, EXPERIMENT / "additional.npz"),
        "timed": external.subset(
            [
                i
                for i, row in enumerate(external.rows)
                if row["source"] == "strong" and row["split"] == "holdout"
            ]
        ),
        "reserved": encode(windows(paths, classes), classes, encoder),
    }
    if extended:
        cohorts["verified_unknown"] = encode(verified_rows(classes, paths), classes, encoder)
    for name, sample in cohorts.items():
        pred = evidence(sample, bundle)
        result, decisions = compare(sample, pred[0], reference_votes(sample.x, *bank), pred[3])
        report[name] = result
        if name == "original":
            report["pairs"] = {
                arm: pair_results(sample.rows, classes, pred, outcomes)
                for arm, outcomes in (("default", pred[3]), ("reference_review", decisions))
            }
        print(
            name,
            [
                (v["correct_accepted"], v["wrong_accepted"], v["false_known"])
                for v in (result[k] for k in ("default", "margin_review", "reference_review"))
            ],
            flush=True,
        )
    if extended:
        from .check_focal_calls import compare_recordings

        report["focal"] = compare_recordings(("baseline", "reference_review"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true", help="Stop before test replay")
    parser.add_argument(
        "--extended", action="store_true", help="Include verified unknown and full focal recordings"
    )
    parser.add_argument(
        "--compare-rank",
        action="store_true",
        help="Compare both combinations with the screened ranker on validation only",
    )
    args = parser.parse_args()
    with offline(), threadpool_limits(limits=1):
        main(args.validation_only, args.extended, args.compare_rank)
