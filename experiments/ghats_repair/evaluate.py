"""Run a frozen, label-preserving diagnostic and report the original scores separately."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.collect_paired_audio import GHATS
from src.audio_rank import OUT as BANK
from src.audio_rank import load_references, reference_votes
from src.audit_audio_pairs import paired_rows, sha256
from src.audit_timing import CUTOFF
from src.batch import offline
from src.birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from src.call_views import encoder_digest
from src.check_audio_sessions import windows
from src.config import MODELS
from src.evaluate_acoustic import interval
from src.evaluate_monotonic import encode_rows
from src.train_calls import load_inputs

from .collect import OUT
from .recognition import FROZEN, Policy, methods, reference_review
from .repair import checked_inventory, original_check, overlay


def masks(rows, classes, scores, decisions):
    if scores.shape != (len(rows), len(classes)) or decisions.shape != (len(rows),):
        raise ValueError("Inconsistent evaluation shape")
    kinds = np.array([r["kind"] for r in rows])
    known, unknown = kinds == "known", kinds == "unknown"
    hits = np.array(
        [classes[i] in r["labels"] for r, i in zip(rows, scores.argmax(1), strict=True)]
    )
    top = hits & known
    displayed = (scores.max(1) >= 0.025) & (decisions != "noise")
    accepted = decisions == "known"
    return {
        "known": known,
        "unknown": unknown,
        "noise": kinds == "noise",
        "top1": top,
        "visible_top1": top & displayed,
        "accepted": accepted,
        "correct": top & displayed & accepted,
        "wrong": accepted & ~(top & displayed),
        "flagged": unknown & (decisions == "unknown"),
        "false_known": unknown & accepted,
        "noise_accepted": (kinds == "noise") & accepted,
        "noise_rejected": (kinds == "noise") & (decisions == "noise"),
        "known_as_unknown": known & (decisions == "unknown"),
    }


def counts(m):
    result = {name: int(mask.sum()) for name, mask in m.items()}
    denom = result["known"] + result["accepted"]
    result["identification_f1"] = 2 * result["correct"] / denom if denom else None
    return result


def select(rows, classes, ev, bank):
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Policy selection requires validation rows only")
    votes = reference_votes(ev["embedding"], *bank)
    reference = counts(masks(rows, classes, ev["scores"], ev["base"]))
    candidates = []
    for gain, vote, rescue in product(
        (0.0, 0.5, 1.0, 2.0, 4.0), (0, 0.005, 0.02, 0.1), (0.3, 0.5, 0.7)
    ):
        policy = Policy(gain, vote, rescue)
        results = counts(masks(rows, classes, *reference_review(ev, votes, policy)))
        if any(results[k] < reference[k] for k in ("correct", "top1", "flagged")):
            continue
        if any(results[k] > reference[k] for k in ("wrong", "false_known", "noise_accepted")):
            continue
        candidates.append((results["top1"], results["identification_f1"], -gain, policy, results))
    if not candidates:
        raise ValueError("No validation candidate passes safeguards")
    _, _, _, selected, result = max(candidates)
    return {
        "baseline": reference,
        "feasible": len(candidates),
        "selected": selected._asdict(),
        "results": result,
    }


def compare(rows, classes, variants):
    results = {}
    reference = variants["western"]["default"]
    grouped = np.array([Path(r["path"]).name.split("_")[3] for r in rows])
    for source, predictions in variants.items():
        results[source] = {}
        for method, (scores, decisions) in predictions.items():
            m = masks(rows, classes, scores, decisions)
            summary = counts(m)
            summary["by_decision"] = dict(Counter(decisions.tolist()))
            summary["delta"] = {}
            for label, other in [
                ("audio_only", variants["western"][method]),
                ("model_only", predictions["default"]),
                ("joint", reference),
            ]:
                base = masks(rows, classes, *other)
                delta = {}
                for k, population in [
                    ("top1", "known"),
                    ("correct", "known"),
                    ("flagged", "unknown"),
                    ("false_known", "unknown"),
                ]:
                    ix = m[population]
                    if len(np.unique(grouped[ix])) >= 2:
                        delta[k] = interval((m[k].astype(int) - base[k])[ix], grouped[ix])
                summary["delta"][label] = delta
            results[source][method] = summary
    return results


def evaluate():
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    rows, classes = load_inputs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = BirdnetEncoder(device, classes, BIRDNET_ALIASES, separate_human=True)
    expected = json.loads((MODELS / "audio_review/paired_audio.json").read_text())
    if (
        bundle["classes"] != classes
        or not encoder.matched.all()
        or encoder_digest(encoder) != expected["encoder_sha256"]
        or sha256(MODELS / "birdnet_transfer.joblib") != expected["model_sha256"]["default"]
    ):
        raise ValueError("Changed classifier, encoder or taxonomy")
    bank = load_references(classes, encoder.model_path)
    validation = [r for r in rows if r["split"] == "validation"]
    choice = select(validation, classes, encode_rows(validation, encoder, bundle), bank)
    print("Validation", choice, flush=True)
    if choice["selected"] != FROZEN._asdict():
        raise ValueError("Validation policy differs from frozen values")
    gate = bundle["calibration"]["noise_threshold"]
    info = json.loads((OUT / "alignment.json").read_text())
    if (
        info["cutoff"] != CUTOFF
        or info["inventory_sha256"] != sha256(OUT / "inventory.json")
        or info["annotations_sha256"] != sha256(GHATS / "annotation.csv")
    ):
        raise ValueError("Audio inventory or timing evidence changed")
    check = checked_inventory()
    prior_rows, prior, ranks = original_check()
    result = {
        "validation": choice,
        "reference_sha256": sha256(BANK / "references.npz"),
        "encoder_sha256": encoder_digest(encoder),
        "alignment_sha256": sha256(OUT / "alignment.json"),
        "device": device.type,
        "classes": classes,
        "display_floor": 0.025,
        "scope": "Raw ranks, displayed candidates and accepted identifications are separate. New pairs are a source diagnostic. No labels were changed.",
    }
    for cohort, sample, pairs, timing in [
        ("original", prior_rows, prior, ranks),
        (
            "fresh_pairs",
            windows(list(check), classes),
            check,
            {r["western"]: r for r in info["files"]},
        ),
    ]:
        changed, changes = overlay(sample, pairs, timing)
        if cohort == "original" and changes != json.loads(
            (OUT / "original_overlay.json").read_text()
        ):
            raise ValueError("Proposed corrections changed")
        # Score each source just once. Reuse the exact output on unaffected rows.
        original = methods(encode_rows(sample, encoder, bundle), bank, gate)
        ix = np.array([r["path"] in changes for r in sample])
        paired = [
            i for i, r in enumerate(sample) if Path(r["path"]).name in {p.name for p in pairs}
        ]
        alternate = paired_rows([sample[i] for i in paired], pairs)
        new = methods(encode_rows(alternate, encoder, bundle), bank, gate)
        all_alternate = {}
        repaired = {}
        for key, (p, d) in original.items():
            alt_p, alt_d = p.copy(), d.copy()
            alt_p[paired], alt_d[paired] = new[key]
            all_alternate[key] = (alt_p, alt_d)
            repaired[key] = (np.where(ix[:, None], alt_p, p), np.where(ix, alt_d, d))
        variants = {"western": original, "overlay": repaired}
        if cohort == "fresh_pairs":
            variants["all_alternates"] = all_alternate
            comparison = compare(sample, classes, variants)
        else:
            comparison = {
                s: {k: counts(masks(sample, classes, *val)) for k, val in v.items()}
                for s, v in variants.items()
            }
        result[cohort] = {
            "windows": len(sample),
            "files_replaced": len(changes),
            "windows_replaced": int(ix.sum()),
            "known_replaced": sum(row["kind"] == "known" for i, row in enumerate(sample) if ix[i]),
            "scores": comparison,
        }
        print(
            cohort,
            {
                s: {
                    k: (v["top1"], v["correct"], v["wrong"], v["flagged"])
                    for k, v in methods_.items()
                }
                for s, methods_ in comparison.items()
            },
            flush=True,
        )
        with (OUT / f"{cohort}_windows.jsonl").open("w") as stream:
            for i, row in enumerate(sample):
                record = {
                    "id": row["id"],
                    "kind": row["kind"],
                    "labels": row["labels"],
                    "offset": row["offset"],
                    "original": row["path"],
                    "proposed": changed[i]["path"],
                    "results": {
                        s: {
                            k: [classes[p[i].argmax()], float(p[i].max()), str(d[i])]
                            for k, (p, d) in values.items()
                        }
                        for s, values in variants.items()
                    },
                }
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    (OUT / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    with offline(), threadpool_limits(limits=1):
        evaluate()
