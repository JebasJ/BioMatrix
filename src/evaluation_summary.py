"""Summarize final held-out model results by dataset domain."""

import json
from collections import defaultdict

import numpy as np

from .config import MODELS
from .evaluate import test_evidence, top_hit


def main():
    for modality in ("audio", "image"):
        prefix = (
            "birdnet"
            if modality == "audio"
            else json.loads((MODELS / "vision_selection.json").read_text())["prefix"]
        )
        path = MODELS / f"{prefix}_metrics.json"
        report = json.loads(path.read_text())
        groups = defaultdict(list)
        for row, evidence in test_evidence(modality):
            groups[row["source"]].append((row, evidence))
        results = {}
        for source, entries in groups.items():
            known = [
                (row, prediction)
                for row, prediction in entries
                if row["kind"] == "known"
            ]
            unknown = [
                prediction for row, prediction in entries if row["kind"] == "unknown"
            ]
            noise = [
                prediction for row, prediction in entries if row["kind"] == "noise"
            ]
            results[source] = {
                "known_support": len(known),
                "unknown_support": len(unknown),
                "noise_support": len(noise),
                "known_top1": float(
                    np.mean(
                        [
                            top_hit(prediction, row["labels"])
                            for row, prediction in known
                        ]
                    )
                )
                if known
                else None,
                "known_top5_candidate_recall": float(
                    np.mean(
                        [
                            bool(
                                set(row["labels"])
                                & {c.species for c in prediction.candidates}
                            )
                            for row, prediction in known
                        ]
                    )
                )
                if known
                else None,
                "unknown_recall": float(
                    np.mean([p.classification == "unknown" for p in unknown])
                )
                if unknown
                else None,
                "noise_recall": float(
                    np.mean([p.classification == "noise" for p in noise])
                )
                if noise
                else None,
            }
        report["by_source"] = results
        path.write_text(json.dumps(report, indent=2))
        print(modality, json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
