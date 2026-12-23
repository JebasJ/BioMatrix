"""Replay saved predictions and check frozen audio calibration across recording sessions."""

import json
from collections import Counter

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audio_expansion import EXPERIMENT
from .audio_transfer import inputs
from .batch import offline, process
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files, windows
from .confidence import load_mapping
from .config import MODELS, SEED
from .evaluate import sample_pairs, split_evidence
from .evaluate_acoustic import extra_rows
from .evaluate_audio_review import encode, evidence
from .evaluate_confidence import audit
from .fusion import fuse
from .investigation import investigate, lead
from .train_calls import session
from .train_screened import make_audio_evidence


def replay(cases):
    outcomes = Counter()
    changes = Counter()
    for items in cases:
        result, report = investigate(items)
        if (
            result != fuse(items)
            or abs(sum(report["priority_terms"].values()) - result.investigation_priority) > 1e-12
        ):
            raise ValueError("Inconsistent prediction or investigation priority")
        outcomes[result.classification] += 1
        if len(items) == 2:
            for item, alternative in zip(items, report["single_sensor_replays"], strict=True):
                single = fuse([item])
                if (
                    alternative["using"] != item.modality
                    or alternative["classification"] != single.classification
                    or alternative["candidate"] != lead(single)
                ):
                    raise ValueError("Inconsistent single-sensor explanation")
                if single.classification != result.classification:
                    changes[item.modality] += 1
    return {
        "rows": sum(outcomes.values()),
        "outcomes": dict(outcomes),
        "changed_classification_using_only": dict(changes),
    }


def check_masks(entries, rng):
    """Replay five validation examples per saved outcome, one per session."""
    seen = set()
    counts = Counter()
    errors = []
    for kind in ("noise", "ambiguous", "unknown", "known"):
        for i in rng.permutation(len(entries)):
            row, item = entries[i]
            if item.classification != kind or session(row) in seen:
                continue
            seen.add(session(row))
            payload = json.dumps({"id": "check", "sample_id": row["id"]})
            result = process(payload, sensitivity=True)
            sensor = result["investigation"]["sensors"][0]
            check = sensor["sensitivity"]
            if "skipped" in check:
                if not check["skipped"].startswith("Several detections"):
                    raise ValueError(check["skipped"])
                counts["skipped_multiple_regions"] += 1
            else:
                expected = len(check["intervals"]) if item.modality == "audio" else 16
                if len(check["drops"]) != expected or not np.isfinite(check["drops"]).all():
                    raise ValueError("Missing or invalid mask effect")
                original = result["modalities"][0]
                score = {
                    "novelty": original["novelty_score"],
                    "background": original["noise_score"],
                }.get(check["target"], sensor["score"])
                errors.append(abs(check["unmasked"] - score))
                counts["masks"] += expected
            counts[kind] += 1
            if counts[kind] == 5:
                break
        if counts[kind] != 5:
            raise ValueError("Incomplete validation cohort")
    return {**counts, "observations": len(seen), "max_unmasked_abs_diff": max(errors)}


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    audio = split_evidence("audio")
    image = split_evidence("image")
    same, different = sample_pairs(audio, image)
    report = {
        "single": replay([e] for _, e in audio + image),
        "same": replay([a[1], i[1]] for _, a, i in same),
        "different": replay([a[1], i[1]] for _, a, i in different),
    }
    mapping = load_mapping("audio")
    if mapping is None:
        raise ValueError("Run src.evaluate_confidence with the default model first")
    validation = split_evidence("audio", "validation")
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    classes = bundle["classes"]

    def check(samples):
        entries = make_audio_evidence(samples.rows, classes, *evidence(samples, bundle))
        return audit(validation, entries, mapping)

    report["additional"] = check(
        inputs(extra_rows(classes), classes, EXPERIMENT / "additional.npz")
    )
    paths, _, _ = checked_files()
    encoder = BirdnetEncoder(
        torch.device("cuda" if torch.cuda.is_available() else "cpu"), classes, BIRDNET_ALIASES
    )
    report["reserved"] = check(encode(windows(paths, classes), classes, encoder))
    rng = np.random.default_rng(SEED)
    report["sensitivity"] = {
        "audio": check_masks(validation, rng),
        "image": check_masks(split_evidence("image", "validation"), rng),
    }
    payload = json.dumps(report, indent=2, allow_nan=False)
    (MODELS / "investigation_check.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
