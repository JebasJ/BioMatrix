"""Compare frozen audio policies on timed recordings from two new WABAD sites."""

import hashlib
import json
from collections import Counter, defaultdict

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.ghats_repair.recognition import methods
from src.audio_rank import load_references
from src.batch import offline
from src.birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from src.config import MODELS
from src.evaluate_monotonic import encode_clips
from src.features import decode_audio

from .alerts import OUT, RATE

FIELD = OUT / "wabad"


def annotated_windows(boxes, limit, vocabulary):
    """Use event midpoints for short annotations and veto purity with other overlapping calls."""
    valid = []
    last = limit
    for start, end, low, high, label in boxes:
        if 0 <= start < end <= last + 0.03 and 0 <= low < high:
            valid.append((start, end, label))
    if not valid:
        raise ValueError("No annotations match the recording duration")
    midpoints = defaultdict(set)
    for start, end, label in valid:
        if end - start <= 4:
            midpoints[int((start + end) / 8) * 4].add(label)
    for start, labels in sorted(midpoints.items()):
        if start + 4 > limit:
            continue
        simultaneous = {label for a, b, label in valid if a < start + 4 and b > start}
        local = labels & vocabulary
        outside = labels - vocabulary
        if local and outside:
            kind = "mixed"
        elif local and simultaneous <= vocabulary:
            kind = "known"
        elif outside and not simultaneous.intersection(vocabulary):
            kind = "unfamiliar"
        else:
            continue
        yield start, kind, sorted(local), sorted(outside)


def summarize(rows):
    result = {}
    for kind in sorted({r["kind"] for r in rows}):
        eligible = [r for r in rows if r["kind"] == kind]
        result[kind] = {
            "windows": len(eligible),
            "recordings": len({r["recording"] for r in eligible}),
            "methods": {},
        }
        for method in eligible[0]["methods"]:
            predictions = [r["methods"][method] for r in eligible]
            result[kind]["methods"][method] = {
                "decisions": dict(Counter(r["decision"] for r in predictions)),
                "raw_first_hits": sum(r["first_hit"] for r in predictions),
                "correct_named_accepts": sum(r["named"] and r["first_hit"] for r in predictions),
                "wrong_named_accepts": sum(r["named"] and not r["first_hit"] for r in predictions),
                "unknown_with_known_candidate": sum(r["mixed_review"] for r in predictions),
            }
    return result


def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    classes = bundle["classes"]
    encoder = BirdnetEncoder(
        "cuda" if torch.cuda.is_available() else "cpu",
        classes,
        BIRDNET_ALIASES,
        separate_human=True,
    )
    bank = load_references(classes, encoder.model_path)
    inventory = json.loads((FIELD / "inventory.json").read_text())
    seen = set()
    results = defaultdict(list)
    for name, record in sorted(inventory.items()):
        path = FIELD / name
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != record["sha256"] or sha in seen:
            raise ValueError(f"Duplicate or changed WAV file {name}")
        seen.add(sha)
        wave = decode_audio(path, sample_rate_target=RATE, local_only=True)
        rows = list(annotated_windows(record["boxes"], len(wave) / RATE, set(classes)))
        if not rows:
            raise ValueError(f"No scoreable windows for {name}")
        evidence = encode_clips(
            [wave[start * RATE : (start + 4) * RATE] for start, _, _, _ in rows], encoder, bundle
        )
        all_predictions = methods(evidence, bank, bundle["calibration"]["noise_threshold"])
        for i, (offset, kind, local, outside) in enumerate(rows):
            predictions = {}
            for method, (scores, decisions) in all_predictions.items():
                top = np.argsort(-scores[i], kind="stable")[:4]
                top_name = classes[top[0]]
                decision = str(decisions[i])
                predictions[method] = {
                    "decision": decision,
                    "top": top_name,
                    "first_hit": top_name in local,
                    "named": bool(decision == "known" and scores[i][top[0]] >= 0.025),
                    "mixed_review": decision == "unknown"
                    and kind == "mixed"
                    and any(classes[j] in local for j in top),
                }
            results[record["site"]].append(
                {
                    "recording": name,
                    "offset": offset,
                    "kind": kind,
                    "local": local,
                    "other": outside,
                    "methods": predictions,
                }
            )
    summary = {site: summarize(rows) for site, rows in results.items()}
    print(summary, flush=True)
    (OUT / "field.json").write_text(
        json.dumps({"summary": summary, "cases": results}, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
