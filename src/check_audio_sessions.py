"""One-shot comparison of frozen production and screened BirdNET on reserved sessions."""

import hashlib
import json
from collections import defaultdict

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.collect_audio_check import OUT as AUDIO
from scripts.collect_audio_check import PLAN, ROOT, choose, session_key

from .acoustic import legacy_inputs, score_windows, window_batches
from .audio_integrity import scan
from .audit_timing import CUTOFF, annotation_boxes, inspect_file
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .config import MODELS
from .evaluate_acoustic import compare, interval
from .prepare import canonical, read_rows, strong_windows
from .train_calls import session

OUT = MODELS / "birdnet_screened"


def checked_files():
    plan = json.loads(PLAN.read_text())
    old = sorted(ROOT.glob("*/WGH_*.flac"))
    names = {r["Filename"] for r in read_rows("Western_Ghats/annotation.csv")}
    if plan["existing"] != sorted(p.name for p in old) or plan["files"] != choose(
        names, plan["existing"]
    ):
        raise ValueError("Frozen sessions do not match current inventory")
    hashes = json.loads((AUDIO / "sha256.json").read_text())
    paths = [AUDIO / name for name in plan["files"]]
    for p in paths:
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[p.name]:
            raise ValueError("Changed audio in held session")
    repeats = [pair for pair in scan(old + paths) if set(pair["files"]) & set(plan["files"])]
    excluded = {name for pair in repeats for name in pair["files"]}
    seen_sites = {session_key(p.name)[0] for p in old}
    return [p for p in paths if p.name not in excluded], repeats, seen_sites


def windows(paths, classes):
    names = {
        row["Species eBird Code"]: canonical(row["Scientific Name"])
        for row in read_rows("Western_Ghats/species.csv")
    }
    labels = defaultdict(list)
    selected = {p.name for p in paths}
    for row in read_rows("Western_Ghats/annotation.csv"):
        if row["Filename"] not in selected:
            continue
        start, end = float(row["Start Time (s)"]), float(row["End Time (s)"])
        if end > start:
            species = names.get(row["Species eBird Code"], "Unidentified biological observation")
            labels[row["Filename"]].append((start, end, species))
    rows = []
    for path in paths:
        for clip in strong_windows(path, labels[path.name], "check:" + path.name, "Western Ghats"):
            clip.split = "test"
            if not set(clip.labels) <= set(classes):
                clip.kind = "unknown"
            rows.append(clip.model_dump())
    return rows


def main():
    torch.set_num_threads(4)
    baseline = joblib.load(MODELS / "birdnet_transfer.joblib")
    screened = joblib.load(OUT / "birdnet_transfer.joblib")
    classes = screened["classes"]
    if (
        baseline["classes"] != classes
        or baseline.get("aliases")
        or screened["aliases"] != BIRDNET_ALIASES
    ):
        raise ValueError("Unexpected audio vocabulary")
    paths, repeats, seen_sites = checked_files()
    rows = windows(paths, classes)
    encoder = BirdnetEncoder(
        torch.device("cuda" if torch.cuda.is_available() else "cpu"), classes, screened["aliases"]
    )
    batches, order = [], []
    for indices, clips in window_batches(rows):
        order.extend(indices)
        batches.append(encoder.encode(clips, 32000, return_context=True))
    if sorted(order) != list(range(len(rows))):
        raise ValueError("Unaligned evaluation clips")
    prior, features, context = [np.concatenate(xs)[np.argsort(order)] for xs in zip(*batches)]
    orig, outside = legacy_inputs(prior, context, encoder.exact_matched)
    first = score_windows(baseline, orig, features, outside, encoder.exact_matched)
    second = score_windows(screened, prior, features, context, encoder.matched)
    report = compare(rows, first, second, classes, OUT)
    report.pop("hybrid")
    report["screened_full"] = report.pop("candidate")
    report["excluded_pairs"] = repeats
    report["models_sha256"] = {
        key: hashlib.sha256((folder / "birdnet_transfer.joblib").read_bytes()).hexdigest()
        for key, folder in (("baseline", MODELS), ("screened_full", OUT))
    }
    report["recordings"] = [p.name for p in paths]
    report["new_site_recordings"] = [
        p.name for p in paths if session_key(p.name)[0] not in seen_sites
    ]
    sources = np.array([row["source_id"] for row in rows])
    report["rows_by_file"] = {p.name: int((sources == p.name).sum()) for p in paths}
    kinds = np.array([r["kind"] for r in rows])
    groups = np.array([session(r) for r in rows])
    boxes = annotation_boxes()
    timings = {p.name: inspect_file(p, boxes[p.name], encoder.device) for p in paths}
    report["timing"] = {"cutoff": CUTOFF, "files": timings}
    strong = np.array(
        [(timings[r["source_id"]]["alignment_percentile"] or 0) >= CUTOFF for r in rows]
    )
    known = kinds == "known"
    unknown = kinds == "unknown"
    for name, prediction in (("baseline", first), ("screened_full", second)):
        status = np.asarray(prediction[3])
        correct = known & np.array(
            [classes[j] in r["labels"] for r, j in zip(rows, prediction[0].argmax(1), strict=True)]
        )

        def counts(mask, correct=correct, status=status):
            return {
                "known": int((mask & known).sum()),
                "hits": int((mask & correct).sum()),
                "correct_accepted": int((mask & correct & (status == "known")).sum()),
                "unknown": int((mask & unknown).sum()),
                "unknown_correct": int((mask & unknown & (status == "unknown")).sum()),
                "false_known": int((mask & unknown & (status == "known")).sum()),
            }

        report[name]["timing"] = {"strong": counts(strong), "other": counts(~strong)}
        report[name]["by_recording"] = {
            source: counts(sources == source) for source in report["recordings"]
        }
        report[name]["correct_by_decision"] = {
            k: int((correct & (status == k)).sum())
            for k in ("known", "unknown", "ambiguous", "noise")
        }
        report[name]["false_known"] = int((status[unknown] == "known").sum())
        report[name]["unknown_correct"] = int((status[unknown] == "unknown").sum())
    report["unknown_recall_delta_95pct"] = interval(
        (np.asarray(second[3])[unknown] == "unknown").astype(int)
        - (np.asarray(first[3])[unknown] == "unknown").astype(int),
        groups[unknown],
    )
    (OUT / "session_check.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("sessions", report["sessions"], "known", report["known"], "unknown", report["unknown"])
    for key in ("baseline", "screened_full"):
        stats = report[key]
        print(
            f"{key}: top-1 {stats['top1']:.1%}, correct accepts {stats['correct_accepted']}, "
            f"unknown recall {stats['unknown_recall']:.1%}, false known {stats['false_known']}"
        )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
