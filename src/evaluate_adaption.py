"""Evaluate explanation formatting and evidence consistency on held-out cases."""

import argparse
import json
from datetime import UTC, datetime
from time import perf_counter

from .adaption_audit import checks
from .adaption_explain import explain, grounded_text
from .config import MODELS
from .evaluate import test_evidence
from .fusion import fuse


def sample_cases():
    cases = []
    seen = set()
    for modality in ("audio", "image"):
        entries = test_evidence(modality)
        for outcome in ("known", "unknown", "noise", "ambiguous"):
            for row, evidence in entries:
                if evidence.classification == outcome and row["group_id"] not in seen:
                    seen.add(row["group_id"])
                    cases.append(
                        (
                            row,
                            fuse(
                                [evidence],
                                row.get("latitude"),
                                row.get("longitude"),
                                row.get("timestamp"),
                            ),
                        )
                    )
                    break
    return cases


def score_delivery(example, prediction):
    # Score only the delivered explanation. A rejected response falls back to local rules.
    example["delivered_checks"] = (
        checks(
            {"classification": example["classification"], "explanation": example["explanation"]},
            prediction.classification,
            [c.species for c in prediction.candidates],
            len(prediction.modalities) == 1,
            prediction.classification in ("unknown", "ambiguous"),
        )
        if example["accepted"]
        else None
    )
    if example["delivered_checks"]:
        del example["delivered_checks"]["json_valid"]


def delivery_counts(examples):
    accepted = [e["delivered_checks"] for e in examples if e["delivered_checks"]]
    return {k: sum(d[k] for d in accepted) for k in accepted[0]} if accepted else {}


def evaluate(adapted=False, local=False):
    path = MODELS / "adaption_evaluation.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    cases = sample_cases()
    examples = []
    for row, prediction in cases:
        info = {}
        start = perf_counter()
        if local:
            observed = fuse(
                prediction.modalities,
                row.get("latitude"),
                row.get("longitude"),
                row.get("timestamp"),
            )
            info["raw"] = observed.model_dump_json()
        else:
            observed = explain(
                prediction.model_copy(deep=True), use_adapted=adapted, diagnostics=info
            )
        seconds = perf_counter() - start
        accepted = local or (
            info.get("accepted", False) and (not adapted or info["adapted_examples"] > 0)
        )
        fields = checks(
            info.get("raw"),
            prediction.classification,
            [c.species for c in prediction.candidates],
            len(prediction.modalities) == 1,
            prediction.classification in ("unknown", "ambiguous"),
        )
        examples.append(
            {
                "sample_id": row["id"],
                "modality": row["modality"],
                "classification": prediction.classification,
                "accepted": accepted,
                "latency_seconds": seconds,
                "checks": fields,
                "failure": info.get("failure"),
                "example_count": info.get("adapted_examples", 0),
                "source": observed.explanation_source,
                "explanation": observed.explanation,
            }
        )
        score_delivery(examples[-1], prediction)
        print(
            row["modality"],
            prediction.classification,
            observed.explanation_source,
            flush=True,
        )
    key = "local_rules" if local else "adapted_examples" if adapted else "hosted_baseline"
    report[key] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "cases": len(cases),
        "accepted_explanation_counts": delivery_counts(examples),
        "counts": {k: sum(e["checks"][k] for e in examples) for k in examples[0]["checks"]},
        "mean_latency_seconds": sum(e["latency_seconds"] for e in examples) / len(examples),
        "valid_grounded_responses": sum(item["accepted"] for item in examples),
        "success_rate": sum(item["accepted"] for item in examples) / max(1, len(cases)),
        "examples": examples,
        "scope": "Held-out local recognition evidence; classification-preserving structured explanation acceptance.",
    }
    if local:
        path.write_text(json.dumps(report, indent=2))
        return
    if "hosted_baseline" in report and "adapted_examples" in report:
        report["score"] = (
            f"Structured explanation acceptance: {report['hosted_baseline']['success_rate']:.0%} baseline, {report['adapted_examples']['success_rate']:.0%} with adapted examples."
        )
    else:
        report["score"] = (
            f"Hosted explanation acceptance: {report[key]['success_rate']:.0%} across {len(cases)} held-out cases."
        )
    path.write_text(json.dumps(report, indent=2))
    print(report["score"], flush=True)


def replay():
    """Recheck archived accepted texts without calling the hosted service."""
    archived = json.loads((MODELS / "adaption_evaluation.json").read_text())
    cases = {row["id"]: prediction for row, prediction in sample_cases()}
    results = {}
    for arm in ("hosted_baseline", "adapted_examples"):
        before, after = [], []
        for example in archived[arm]["examples"]:
            prediction = cases[example["sample_id"]]
            if (
                prediction.classification != example["classification"]
                or prediction.modalities[0].modality != example["modality"]
            ):
                raise ValueError("Evidence changed since hosted evaluation")
            if not example["accepted"]:
                continue
            score_delivery(example, prediction)
            before.append(example.copy())
            try:
                example["explanation"] = grounded_text(prediction, example["explanation"])
            except ValueError:
                continue
            score_delivery(example, prediction)
            after.append(example)
        results[arm] = {
            "cases": len(archived[arm]["examples"]),
            "original_accepted": len(before),
            "retained": len(after),
            "before": delivery_counts(before),
            "after": delivery_counts(after),
        }
    report = {
        "scope": "Offline lexical checks on previously accepted texts with local evidence added. No new hosted generations.",
        "results": results,
    }
    (MODELS / "adaption_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true", help="Recheck accepted hosted text offline")
    modes.add_argument("--adapted", action="store_true")
    modes.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if args.replay:
        from .batch import offline

        with offline():
            replay()
    else:
        evaluate(args.adapted, args.local)
