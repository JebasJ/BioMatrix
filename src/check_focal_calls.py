"""Measure full-recording identification on unseen contributors using live inference."""

import json
from collections import Counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.collect_focal_check import OUT as AUDIO
from scripts.collect_focal_check import selection

from .audio_expansion import pcm_digest
from .batch import offline
from .check_audio_sessions import checked_files
from .evaluate_acoustic import interval
from .evaluate_audio_review import OUT, existing_audio_hashes
from .features import decode_audio
from .inference import WildlifeModels


def recordings():
    records = json.loads((AUDIO / "inventory.json").read_text())
    plan = {r["id"]: r for r in selection()}
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Empty or duplicated focal evaluation")
    paths, _, _ = checked_files()
    prior = existing_audio_hashes(paths)
    for record in records:
        key = record["id"]
        if key not in plan or any(record[k] != v for k, v in plan[key].items()):
            raise ValueError("Focal contributor or species changed")
        digest = pcm_digest(AUDIO / key)
        if digest != record["pcm_sha256"] or digest in prior:
            raise ValueError("Repeated or changed focal audio")
        prior.add(digest)
    return records


def summarize(records, predictions, reference):
    truth = np.array([r["species"] for r in records])
    hits = np.array([p["first"] for p in predictions]) == truth
    baseline = np.array([p["first"] for p in reference]) == truth
    accepted = np.array([p["decision"] == "known" for p in predictions])
    top3 = [label in p["top3"] for label, p in zip(truth, predictions, strict=True)]
    return {
        "top1": int(hits.sum()),
        "top3": int(sum(top3)),
        "equal_species_top1": float(np.mean([hits[truth == n].mean() for n in np.unique(truth)])),
        "correct_accepted": int((hits & accepted).sum()),
        "wrong_accepted": int((~hits & accepted).sum()),
        "decisions": dict(Counter(p["decision"] for p in predictions)),
        "delta_top1_95pct": interval(
            hits.astype(int) - baseline.astype(int), np.arange(len(records))
        ),
    }


def compare_recordings(arms):
    torch.set_num_threads(4)
    records = recordings()
    report = {
        "recordings": len(records),
        "species": dict(Counter(r["species"] for r in records)),
        "countries": dict(Counter(r["country"] or "unspecified" for r in records)),
        "over_60_seconds": sum(r["seconds"] > 60 for r in records),
        "predictions": {},
    }
    for arm in arms:
        model = WildlifeModels(audio_variant=arm)
        results = []
        for row in records:
            samples = decode_audio(AUDIO / row["id"], sample_rate_target=32000, local_only=True)
            evidence = model.analyze_audio(samples)
            names = [v.species for v in evidence.candidates[:3]]
            results.append(
                {
                    "id": row["id"],
                    "first": names[0] if names else "",
                    "top3": names,
                    "decision": evidence.classification,
                }
            )
        del model
        report["predictions"][arm] = results
        reference = report["predictions"]["baseline"]
        if arm == "margin_review" and any(
            a["top3"] != b["top3"] for a, b in zip(results, reference, strict=True)
        ):
            raise ValueError("Review policy changed a candidate ranking")
        report[arm] = summarize(records, results, reference)
        print(arm, report[arm], flush=True)
    return report


def main():
    report = compare_recordings(("baseline", "margin_review", "screened_full", "noise_review"))
    OUT.mkdir(exist_ok=True)
    (OUT / "focal.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
