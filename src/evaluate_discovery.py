"""Offline comparison of whole windows and local peaks for recurrent unfamiliar calls."""

import json
from collections import Counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import collect_discovery_check as collection

from .acoustic import window_batches
from .audio_expansion import pcm_digest
from .audio_review import wildlife_evidence
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .call_views import short_views
from .check_audio_sessions import checked_files
from .config import MODELS, PROCESSED
from .discover_calls import (
    METHOD,
    representative,
    response_features,
    responses,
    review_calls,
    whole_features,
)
from .discovery import capped_unknowns
from .evaluate_audio_review import existing_audio_hashes
from .features import decode_audio
from .inference import WildlifeModels
from .open_set import unit_vectors
from .recurrence import compare, select_settings
from .train_calls import session_splits

OUT = MODELS / "discovery_experiment"


def descriptors(encoder, clips, control=None, *, mask=()):
    """One descriptor per observation in each arm, without access to reference labels."""
    parts = []
    for start in range(0, len(clips), 8):
        batch = clips[start : start + 8]
        views = short_views(batch)
        n = len(batch)
        whole, whole_response = whole_features(encoder, batch)
        scores, vectors = responses(encoder, views.reshape(3 * n, -1))
        local = scores[:, np.asarray(encoder.indices)[encoder.matched]]
        _, gap = wildlife_evidence(local, encoder.context_scores(scores))
        offsets = gap.reshape(n, 3).argmax(axis=1)
        selected = 3 * np.arange(n) + offsets
        parts.append(
            (
                whole,
                whole_response,
                vectors[selected],
                scores[selected][:, encoder.outside_indices],
                offsets,
            )
        )
    whole, profile, peak, peak_profile, offsets = [np.concatenate(x) for x in zip(*parts)]
    if control is not None:
        if whole.shape != control.shape or np.any(
            (unit_vectors(whole) * unit_vectors(control)).sum(1) < 0.999
        ):
            raise ValueError("Recomputed windows differ from the saved baseline")
        whole = control
    features = {
        "whole": unit_vectors(whole),
        "peak": unit_vectors(peak),
        "whole_profile": response_features(whole, profile),
        "peak_profile": response_features(peak, peak_profile),
    }
    if mask:
        # Diagnostic only. Remove the same columns for every file, after choosing windows.
        keep = ~np.isin(encoder.outside_species, list(mask))
        features["masked"] = response_features(whole, profile[:, keep])
    return features, offsets


def local_split(encoder, metadata, split):
    with np.load(MODELS / f"birdnet_{split}.npz") as data:
        rows = [metadata[i] for i in data["indices"]]
        if any(r["split"] != split for r in rows):
            raise ValueError("Unexpected split in saved predictions")
        selected = capped_unknowns(rows, data["outcomes"], data["novelty"])
        control = data["embeddings"][selected]
    rows = [rows[i] for i in selected]
    clips = np.empty((len(rows), 128000), dtype=np.float32)
    for indices, batch in window_batches(rows):
        clips[indices] = np.stack(batch)
    return rows, *descriptors(encoder, clips, control)


def recordings(classes):
    records = json.loads((collection.OUT / "inventory.json").read_text())
    plan = json.loads((collection.OUT / "plan.json").read_text())
    if collection.selection() != plan:
        raise ValueError("Unfamiliar recording plan changed")
    collection.verify_subset(plan, records)
    paths, _, _ = checked_files()
    previous = existing_audio_hashes(paths)
    previous.update(collection.exclusions()[2])
    previous.update(
        pcm_digest(collection.VERIFIED / key)
        for key in json.loads((collection.VERIFIED / "inventory.json").read_text())
    )
    if collection.retain(records, records, previous) != records:
        raise ValueError("Repeated or ineligible recording")
    for r in records:
        if r["species"] in classes or pcm_digest(collection.OUT / r["id"]) != r["pcm_sha256"]:
            raise ValueError("Local species or changed external recording")
    return records


def external(encoder, model, classes):
    if model.birdnet is None or model.audio_classes != classes:
        raise ValueError("Expected the production BirdNET model")
    records = recordings(classes)
    rows, clips = [], []
    for r in records:
        samples = decode_audio(collection.OUT / r["id"], sample_rate_target=32000, local_only=True)
        evidence = model.analyze_audio(samples)
        start, clip = representative(encoder, samples, evidence.segments)
        rows.append(
            {
                "source": "GBIF",
                "id": r["id"],
                "group_id": r["id"],
                "offset": start,
                "split": "external",
                "labels": [r["species"]],
                "kind": "unknown",
                "decision": evidence.classification,
            }
        )
        clips.append(clip)
    summary = {
        "recordings": len(rows),
        "contributors": len({r["recordist"].strip().casefold() for r in records}),
        "species": dict(Counter(r["species"] for r in records)),
        "countries": dict(Counter(r["country"] or "unspecified" for r in records)),
        "decisions": dict(Counter(r["decision"] for r in rows)),
        "files": [{"id": r["id"], "start_s": r["offset"], "decision": r["decision"]} for r in rows],
    }
    names = sorted(set(encoder.outside_species).intersection(summary["species"]))
    summary["masked_birdnet_names"] = names
    return summary, rows, *descriptors(encoder, np.stack(clips), mask=names)


def main():
    torch.set_num_threads(4)
    model = WildlifeModels()
    classes = json.loads((MODELS / "birdnet_metrics.json").read_text())["classes"]
    encoder = BirdnetEncoder(model.device, classes, BIRDNET_ALIASES, separate_human=True)
    metadata = [
        json.loads(line) for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    session_splits(metadata)
    validation = local_split(encoder, metadata, "validation")
    settings = select_settings(*validation[:2], classes)
    if settings["selected"] != METHOD:
        raise ValueError("Validation choice differs from the frozen review method")
    print("Locked on validation", settings, flush=True)
    report = {
        "settings": settings,
        "scope": "Cross-session unfamiliar label pairs. External labels apply to full recordings and may occur in BirdNET pretraining.",
    }
    review = {}

    def evaluate(key, rows, features, offsets):
        report[key], review[key] = compare(rows, features, offsets, classes, settings)
        if review[key] != review_calls(rows, features["whole_profile"]):
            raise ValueError("Review output differs from the selected method")
        print(key, report[key]["observations"], "observations", flush=True)
        for method in ("whole_density", settings["selected"]):
            print(method, report[key]["methods"][method], flush=True)

    evaluate("validation", *validation)
    evaluate("test", *local_split(encoder, metadata, "test"))
    report["external"], rows, features, offsets = external(encoder, model, classes)
    print("External decisions", report["external"]["decisions"], flush=True)
    evaluate("external_all", rows, features, offsets)
    flagged = np.array([r["decision"] == "unknown" for r in rows])
    if flagged.sum() >= 5:
        evaluate(
            "external_flagged",
            [r for r in rows if r["decision"] == "unknown"],
            {k: v[flagged] for k, v in features.items()},
            offsets[flagged],
        )
    OUT.mkdir(exist_ok=True)
    for file, data in (("comparison", report), ("recurrences", review)):
        (OUT / f"{file}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
