"""Offline review of recurring unfamiliar calls across audio recordings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .batch import offline, sources
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .config import SEED
from .discovery import density_clusters
from .features import decode_audio
from .inference import WildlifeModels
from .open_set import unit_vectors
from .train_calls import session

METHOD = "whole_profile_density"


def responses(encoder, clips):
    with torch.inference_mode():
        scores, embeds = encoder.model(torch.from_numpy(clips).to(encoder.device))
    return scores.cpu().numpy(), embeds.cpu().numpy()


def whole_features(encoder, batch):
    n = len(batch)
    scores, vectors = responses(encoder, np.concatenate([batch[:, :96000], batch[:, -96000:]]))
    embeddings = (vectors[:n] + vectors[n:]) / 2
    outside = np.maximum(scores[:n], scores[n:])[:, encoder.outside_indices]
    return embeddings, outside


def representative(encoder, samples, segments):
    """Prefer a flagged window. Resolve ties with the strongest nonlocal animal score."""
    order = {"unknown": 0, "ambiguous": 1, "known": 1, "noise": 2}
    rank = min(order[s.classification] for s in segments)
    starts = [s.start for s in segments if order[s.classification] == rank]
    clips = []
    for start in starts:
        i = round(32000 * start)
        clip = samples[i : i + 128000]
        clips.append(np.pad(clip, (0, 128000 - len(clip))))
    if len(clips) == 1:
        return starts[0], clips[0]
    animal = np.concatenate(
        [
            encoder.encode(clips[i : i + 8], sample_rate=32000, return_context=True)[2][:, 2]
            for i in range(0, len(clips), 8)
        ]
    )
    best = int(animal.argmax())
    return starts[best], clips[best]


def response_features(embeddings, outside):
    """Add a soft BirdNET response profile, attenuating very weak animal evidence."""
    if len(embeddings) != len(outside) or not np.isfinite(outside).all():
        raise ValueError("Misaligned or invalid response profiles")
    scale = np.maximum(np.linalg.norm(outside, axis=1, keepdims=True), 0.1)
    return unit_vectors(np.column_stack((unit_vectors(embeddings), outside / scale)))


def nearest_matches(similarity, rows, offsets, cross):
    """Surface reciprocal nearest neighbors even when both points are unclustered."""
    if not len(rows):
        return []
    best = np.where(cross, similarity, -np.inf).argmax(axis=1)
    matches = []
    for i, j in enumerate(best):
        if i < j and cross[i, j] and best[j] == i:
            matches.append(
                {
                    "ids": [rows[i]["id"], rows[j]["id"]],
                    "starts_s": [float(rows[k]["offset"] + offsets[k]) for k in (i, j)],
                    "cosine": float(similarity[i, j]),
                }
            )
    return sorted(matches, key=lambda p: -p["cosine"])


def review_groups(labels, similarity, rows, offsets, cross):
    """Keep the strongest independent pair and all member timestamps for review."""
    results = []
    for k in sorted(set(labels) - {-1}):
        members = np.flatnonzero(labels == k)
        i, j = np.triu_indices(len(members), 1)
        left, right = members[i], members[j]
        valid = cross[left, right]
        if not valid.any():
            continue
        left, right = left[valid], right[valid]
        scores = similarity[left, right]
        best = scores.argmax()
        results.append(
            {
                "sessions": len({session(rows[i]) for i in members}),
                "strongest_pair": [rows[left[best]]["id"], rows[right[best]]["id"]],
                "cosine": float(scores[best]),
                "members": [
                    {"id": rows[i]["id"], "start_s": float(rows[i]["offset"] + offsets[i])}
                    for i in members
                ],
            }
        )
    return sorted(results, key=lambda g: (-g["sessions"], -g["cosine"]))


def review_calls(rows, values):
    """Use only recording IDs, session groups, timestamps and acoustic evidence."""
    if len(rows) != len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid acoustic evidence")
    labels = density_clusters(values) if len(rows) >= 5 else np.full(len(rows), -1)
    groups = np.array([session(r) for r in rows])
    cross = groups[:, None] != groups[None, :]
    times = np.zeros(len(rows))
    similarity = np.clip(values @ values.T, -1, 1)
    return {
        "method": METHOD,
        "window_s": 4,
        "groups": review_groups(labels, similarity, rows, times, cross),
        "reciprocal_neighbors": nearest_matches(similarity, rows, times, cross),
    }


def analyze_records(lines, model, encoder):
    """Review only recordings flagged unfamiliar by the frozen audio classifier."""
    seen, clips_seen = set(), {}
    decisions, rows, features, pending = [], [], [], []

    def flush():
        if pending:
            features.append(response_features(*whole_features(encoder, np.stack(pending))))
            pending.clear()

    for line in lines:
        result = {"id": None}
        decisions.append(result)
        try:
            row = json.loads(line)
            if isinstance(row, dict) and type(row.get("id")) in (str, int):
                result["id"] = row["id"]
            paths, item = sources(row)
            if row["id"] in seen:
                raise ValueError("Repeated id")
            seen.add(row["id"])
            if "audio" not in paths:
                raise ValueError("Audio required")
            sample = item if item and item.modality == "audio" else None
            start = sample.offset if sample else 0
            duration = (sample.duration or 4) if sample else 180
            group = row.get("session_id")
            if group is not None and (not isinstance(group, str) or not group.strip()):
                raise ValueError("Invalid session_id")
            if sample:
                group = session(sample.model_dump())
            samples = decode_audio(
                paths["audio"],
                sample_rate_target=32000,
                start_seconds=start,
                max_seconds=start + duration,
                local_only=True,
            )
            if not len(samples) or not np.isfinite(samples).all():
                raise ValueError("Empty or nonfinite audio")
        except (ValueError, TypeError, OSError, RuntimeError, KeyError) as exc:
            result["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
            continue
        evidence = model.analyze_audio(samples)
        result["classification"] = evidence.classification
        if evidence.classification != "unknown":
            continue
        offset, clip = representative(encoder, samples, evidence.segments)
        result["start_s"] = start + offset
        digest = hashlib.sha256(clip.tobytes()).digest()
        if digest in clips_seen:
            result["duplicate_of"] = clips_seen[digest]
            continue
        clips_seen[digest] = row["id"]
        rows.append(
            {
                "source": "batch",
                "id": row["id"],
                "offset": start + offset,
                "group_id": group.strip() if group else f"file:{digest.hex()}",
            }
        )
        pending.append(clip)
        if len(pending) == 8:
            flush()
    flush()
    values = np.concatenate(features) if features else np.empty((0, 0))
    review = review_calls(rows, values)
    return {
        "scope": "Audio only, up to 180 seconds per file. Similar calls require review before identification.",
        "observations": decisions,
        "unique_unfamiliar": len(rows),
        **review,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and args.output.samefile(args.input):
        parser.error("Choose a separate output file")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model = WildlifeModels()
    if model.birdnet is None:
        raise ValueError("Discovery requires the production BirdNET model")
    encoder = BirdnetEncoder(
        model.device, model.audio_classes, BIRDNET_ALIASES, separate_human=True
    )
    with args.input.open("rb") as lines:
        report = analyze_records(lines, model, encoder)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        len(report["observations"]),
        "inputs,",
        report["unique_unfamiliar"],
        "unique unfamiliar,",
        len(report["groups"]),
        "groups,",
        len(report["reciprocal_neighbors"]),
        "reciprocal pairs",
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
