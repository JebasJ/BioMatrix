"""Compare real offline JSONL outputs on the unchanged audio test catalog."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .audio_rank import OUT, digest
from .config import MODELS, PROCESSED, ROOT
from .evaluate_acoustic import interval
from .train_calls import session


def check_review(a, b):
    """Only a known/ambiguous transition is permitted on a single catalog clip."""
    if any(len(x["modalities"]) != 1 or len(x["modalities"][0]["segments"]) != 1 for x in (a, b)):
        raise ValueError("Expected single-window catalog items")
    for left, right in (
        (a, b),
        (a["modalities"][0]["segments"][0], b["modalities"][0]["segments"][0]),
    ):
        pair = {left["classification"], right["classification"]}
        if len(pair) > 1 and pair != {"known", "ambiguous"}:
            raise ValueError("Review changed an unknown or noise decision")
        if [c["species"] for c in left["candidates"]] != [
            c["species"] for c in right["candidates"]
        ]:
            raise ValueError("Review changed a candidate ranking")
        if right["classification"] == "known" and not right["candidates"]:
            raise ValueError("Review accepted an empty identification")


def measure(rows, original, proposed, variant="reference_rank"):
    if not rows or len(rows) != len(original) or len(rows) != len(proposed):
        raise ValueError("Incomplete batch")
    for row, a, b in zip(rows, original, proposed, strict=True):
        if "error" in a or "error" in b or row["id"] != a["id"] or a["id"] != b["id"]:
            raise ValueError("Batch prediction error or ID mismatch")
        if variant == "reference_review":
            check_review(a, b)
            continue
        if a["classification"] != b["classification"]:
            raise ValueError("Changed decision")
        if a["classification"] != "known" and a["candidates"] != b["candidates"]:
            raise ValueError("Changed rejected candidates")
        if a["confidence"] + 1e-6 < b["confidence"]:
            raise ValueError("Confidence increased")
        for left, right in zip(a["modalities"], b["modalities"], strict=True):
            for x, y in zip(left["segments"], right["segments"], strict=True):
                if x["classification"] != y["classification"]:
                    raise ValueError("Changed segment decision")
                if x["classification"] != "known" and x != y:
                    raise ValueError("Changed rejected segment")
                if bool(x["candidates"]) != bool(y["candidates"]):
                    raise ValueError("Changed segment visibility")
    known = np.array([r["kind"] == "known" for r in rows])
    report = {"rows": len(rows), "known_windows": int(known.sum())}
    groups = np.array([session(r) for r in rows])[known]
    for name, results in (("baseline", original), (variant, proposed)):
        hits = np.array(
            [
                any(c["species"] in r["labels"] for c in x["candidates"][:1])
                for r, x in zip(rows, results, strict=True)
            ]
        )
        top3 = sum(
            r["kind"] == "known" and any(c["species"] in r["labels"] for c in x["candidates"][:3])
            for r, x in zip(rows, results, strict=True)
        )
        accept = np.array([x["classification"] == "known" for x in results])
        counts = {
            kind: dict(
                Counter(
                    x["classification"]
                    for r, x in zip(rows, results, strict=True)
                    if r["kind"] == kind
                )
            )
            for kind in ("known", "unknown", "noise")
        }
        hit = hits & known
        if name == "baseline":
            first = hit
        report[name] = {
            "decisions_by_label": counts,
            "top1": int(hit.sum()),
            "top3": top3,
            "accepted_all": int(accept.sum()),
            "accepted_correct": int((hit & accept).sum()),
            "accepted_empty": sum(
                x["classification"] == "known" and not x["candidates"] for x in results
            ),
            "delta_95pct": interval((hit.astype(int) - first)[known], groups),
        }
    return report


def main(variant="reference_rank"):
    rows = [
        r
        for r in map(json.loads, (PROCESSED / "manifest.jsonl").read_text().splitlines())
        if r["split"] == "test" and r["modality"] == "audio"
    ]
    if len(rows) != 1598 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected the full 1,598-row audio test set")
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "test.jsonl"
        source.write_text(
            "".join(json.dumps({"id": r["id"], "sample_id": r["id"]}) + "\n" for r in rows)
        )
        runs = []
        predictions = []
        for i, arm in enumerate(("baseline", variant, variant)):
            dst = Path(tmp) / f"{i}.jsonl"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.batch",
                    "--audio-variant",
                    arm,
                    "--input",
                    str(source),
                    "--output",
                    str(dst),
                ],
                cwd=ROOT,
                check=True,
                text=True,
                stderr=subprocess.PIPE,
            )
            stats = json.loads(result.stderr.splitlines()[-1])
            if stats["errors"]:
                raise ValueError(f"{arm} returned {stats['errors']} errors")
            stats.update(variant=arm, sha256=digest(dst))
            print(stats, flush=True)
            runs.append(stats)
            if i < 2:
                predictions.append(list(map(json.loads, dst.read_text().splitlines())))
        if runs[1]["sha256"] != runs[2]["sha256"]:
            raise ValueError("Non-repeatable batch")
        report = measure(rows, *predictions, variant=variant)
        report.update(runs=runs, input_sha256=digest(source))
        path = (
            OUT / "batch.json"
            if variant == "reference_rank"
            else MODELS / "audio_review/reference_batch.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=("reference_rank", "reference_review"), default="reference_rank"
    )
    main(parser.parse_args().variant)
