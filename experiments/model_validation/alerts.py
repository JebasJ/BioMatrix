"""Select an unfamiliar-alert rule on validation and audit its held-out tradeoffs."""

import json
from collections import defaultdict
from itertools import product

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.collect_wabad import OUT as WABAD
from src.batch import offline
from src.birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from src.config import DATA, MODELS
from src.evaluate_acoustic import interval
from src.evaluate_audio_review import verified_rows
from src.evaluate_monotonic import encode_clips, encode_rows
from src.evaluate_noise import background_rows
from src.field_audio import minute, timed_references, valid
from src.monotonic_review import monotonic_scores
from src.train_calls import load_inputs, session, session_splits

OUT = DATA / "expansion/experiments/model_validation"
RATE = 32_000
CANDIDATE_LIMIT = 4


def prepare(rows, classes, evidence):
    vocabulary = set(classes)
    kinds = np.asarray(
        [
            "mixed"
            if r["kind"] == "unknown" and vocabulary.intersection(r["labels"])
            else r["kind"]
            for r in rows
        ]
    )
    prior = evidence["prior"]
    best, outside_gap = monotonic_scores(prior, evidence["context"])
    margin = best - np.partition(prior, -2, axis=1)[:, -2]
    agree = prior.argmax(1) == evidence["scores"].argmax(1)
    candidates = np.argsort(-evidence["scores"], axis=1, kind="stable")[:, :CANDIDATE_LIMIT]
    correct_candidate = np.array(
        [
            any(classes[i] in row["labels"] for i in p)
            for row, p in zip(rows, candidates, strict=True)
        ]
    )
    return {
        "kinds": kinds,
        "groups": np.array([session(r) for r in rows]),
        "base": evidence["base"],
        "best": best,
        "margin": margin,
        "outside_gap": outside_gap,
        "agree": agree,
        "candidate_retained": correct_candidate,
    }


def defer(inputs, policy):
    """Return which existing unfamiliar alerts to mark ambiguous for review."""
    if policy is None:
        return np.zeros(len(inputs["base"]), dtype=bool)
    local, margin, outside, agreement = policy
    return (
        (inputs["base"] == "unknown")
        & (inputs["best"] >= local)
        & (inputs["margin"] >= margin)
        & (inputs["outside_gap"] <= outside)
        & (inputs["agree"] if agreement else True)
    )


def counts(inputs, suppressed):
    flagged = inputs["base"] == "unknown"
    result = {}
    for kind in sorted(set(inputs["kinds"])):
        take = inputs["kinds"] == kind
        active = take & flagged
        result[kind] = {
            "windows": int(take.sum()),
            "groups": len(set(inputs["groups"][take])),
            "default": int(active.sum()),
            "guarded": int((active & ~suppressed).sum()),
            "deferred": int((active & suppressed).sum()),
        }
        if kind == "mixed":
            review = active & inputs["candidate_retained"]
            result[kind]["correct_known_candidate_before"] = int(review.sum())
            result[kind]["correct_known_candidate_still_flagged"] = int(
                (review & ~suppressed).sum()
            )
    return result


def choose(rows, inputs):
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Alert selection requires validation rows")
    policies = product(
        (0.10, 0.20, 0.35, 0.5, 0.7), (0.05, 0.10, 0.20), (-2.0, -1.0, 0.0), (True, False)
    )
    trials = []
    outcomes = []
    for rule in [None, *policies]:
        result = counts(inputs, defer(inputs, rule))
        outcomes.append({"rule": rule, "counts": result})
        # Limit losses to 5% of existing alerts separately for mixed and pure calls.
        if any(
            result[kind]["deferred"] * 20 > result[kind]["default"] for kind in ("mixed", "unknown")
        ):
            continue
        if (
            result["mixed"]["correct_known_candidate_before"]
            != result["mixed"]["correct_known_candidate_still_flagged"]
        ):
            continue
        trials.append((rule, result))
    selected = max(
        trials,
        key=lambda t: (
            t[1]["known"]["deferred"],
            -t[1]["mixed"]["deferred"] - t[1]["unknown"]["deferred"],
            t[1].get("noise", {}).get("deferred", 0),
        ),
    )
    return selected, [r for r in outcomes if r["rule"] is not None], len(trials)


def evaluate(rows, classes, evidence, rule):
    inputs = prepare(rows, classes, evidence)
    suppressed = defer(inputs, rule)
    stats = counts(inputs, suppressed)
    flags = inputs["base"] == "unknown"
    for kind in stats:
        indices = inputs["kinds"] == kind
        groups = inputs["groups"][indices]
        if len(set(groups)) >= 2:
            stats[kind]["alert_rate_change_95pct"] = interval(
                -suppressed[indices].astype(float), groups
            )
    return stats, flags, flags & ~suppressed


def profiles(rows, flags, after):
    """Count contiguous alert runs and their duration without merging recording boundaries."""
    by_kind = defaultdict(lambda: defaultdict(list))
    for row, baseline, guarded in zip(rows, flags, after, strict=True):
        by_kind[row["kind"]][row["path"]].append((row["offset"], bool(baseline), bool(guarded)))
    output = {}
    for kind, recordings in by_kind.items():
        total = sum(map(len, recordings.values()))
        hours = total * 4 / 3600
        output[kind] = {"files": len(recordings), "hours": hours}
        for label, column in (("default", 1), ("guarded", 2)):
            windows = events = long_events = 0
            for recording in recordings.values():
                previous = None
                run = 0
                for row in sorted(recording):
                    if previous is not None and row[0] != previous + 4:
                        raise ValueError("Unexpected gap in background scan")
                    previous = row[0]
                    if row[column]:
                        run += 1
                        windows += 1
                    elif run:
                        events += 1
                        long_events += run >= 3
                        run = 0
                if run:
                    events += 1
                    long_events += run >= 3
            output[kind][label] = {
                "alert_windows": windows,
                "alert_events": events,
                "events_per_hour": events / hours,
                "events_at_least_12_seconds": long_events,
            }
    return output


def wabad_cohort(classes):
    """Read the existing Vietnamese diagnostic without adjusting the selected rule."""
    inventory = json.loads((WABAD / "inventory.json").read_text())
    rows, clips = [], []
    for name, r in sorted(inventory.items()):
        audio = minute(name)
        for labeled in timed_references([b for b in r["boxes"] if valid(b)], set(classes)):
            kind = labeled["kind"]
            if kind == "excluded":
                continue
            labels = labeled["local"] + labeled["other"]
            offset = labeled["start"]
            rows.append(
                {
                    "path": name,
                    "offset": offset,
                    "source": "WABAD",
                    "group_id": r["session"],
                    "labels": labels,
                    "kind": "unknown" if kind in {"mixed", "unfamiliar"} else kind,
                }
            )
            clips.append(audio[offset * RATE : (offset + 4) * RATE])
    return rows, clips


def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    rows, classes = load_inputs()
    roles = session_splits(rows)
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = BirdnetEncoder(device, classes, BIRDNET_ALIASES, separate_human=True)
    validation = [rows[i] for i in np.flatnonzero(roles == "validation")]
    (rule, validation_stats), trials, feasible = choose(
        validation, prepare(validation, classes, encode_rows(validation, encoder, bundle))
    )
    print("Validation rule", rule, "feasible", feasible, validation_stats, flush=True)
    report = {
        "policy": rule,
        "feasible": feasible,
        "validation": validation_stats,
        "non_default_trials": trials,
    }
    for key, held in (
        ("original_test", [rows[i] for i in np.flatnonzero(roles == "test")]),
        ("verified_unfamiliar", verified_rows(classes, ())),
    ):
        report[key] = evaluate(held, classes, encode_rows(held, encoder, bundle), rule)[0]
        print(key, report[key], flush=True)
    del held
    timed, audio = wabad_cohort(classes)
    report["wabad_dong_nai"] = evaluate(timed, classes, encode_clips(audio, encoder, bundle), rule)[
        0
    ]
    print("WABAD Dong Nai", report["wabad_dong_nai"], flush=True)
    del audio
    backgrounds = list(background_rows())
    results = encode_rows(backgrounds, encoder, bundle)
    inputs = prepare(
        [dict(row, group_id=row["group"], labels=[]) for row in backgrounds], classes, results
    )
    flags = results["base"] == "unknown"
    report["demand"] = profiles(backgrounds, flags, flags & ~defer(inputs, rule))
    print("DEMAND", report["demand"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "alerts.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
