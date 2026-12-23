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
from .call_scan import perch_vectors, recurring_windows, scan_features, unique_recordings
from .call_search import find_matches, index_recording
from .config import SEED
from .discovery import density_clusters
from .features import decode_audio
from .inference import get_models
from .open_set import unit_vectors
from .shared_neighbors import shared_clusters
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


def review_calls(rows, values, *, shared=False):
    """Use only recording IDs, session groups, timestamps and acoustic evidence."""
    if len(rows) != len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid acoustic evidence")
    groups = np.array([session(r) for r in rows])
    if shared:
        labels = shared_clusters(values, groups)
    else:
        labels = density_clusters(values) if len(rows) >= 5 else np.full(len(rows), -1)
    cross = groups[:, None] != groups[None, :]
    times = np.zeros(len(rows))
    similarity = np.clip(values @ values.T, -1, 1)
    return {
        "method": "shared_neighbors" if shared else METHOD,
        "window_s": 4,
        "groups": review_groups(labels, similarity, rows, times, cross),
        "reciprocal_neighbors": nearest_matches(similarity, rows, times, cross),
    }


def audio_records(lines, decisions):
    """Decode valid audio once and keep errors in input order for both review modes."""
    seen = set()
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
        yield result, samples, group.strip() if group else None, paths["audio"].resolve(), start


def search_records(lines, encoder, query_id, window=0):
    """Search all valid recordings, including known, ambiguous and noise predictions."""
    decisions = []
    tracks = [
        index_recording(encoder, samples, id=r["id"], group=group, path=path, offset=start)
        for r, samples, group, path, start in audio_records(lines, decisions)
    ]
    queries = [track for track in tracks if str(track.id) == query_id]
    if (
        len(queries) != 1
        or sum(str(d["id"]) == query_id for d in decisions if d["id"] is not None) != 1
    ):
        raise ValueError("Expected one valid audio row for --query-id")
    query = queries[0]
    return {
        "scope": "Review only. Similarity is not a species probability. Up to 180 seconds per file.",
        "method": "whole",
        "window_s": 4,
        "query": {"id": query.id, "start_s": query.offset + window * 4},
        "observations": decisions,
        "matches": find_matches(query, window, tracks),
    }


def scan_records(lines, model, *, shared=False, representation="birdnet", perch=None):
    """Select recurring windows, then return review timestamps without assigning species."""
    decisions = []
    tracks = []
    for r, samples, group, path, start in audio_records(lines, decisions):
        track = index_recording(
            model.birdnet,
            samples,
            id=r["id"],
            group=group,
            path=path,
            offset=start,
            noise_bundle=model.transfer,
        )
        extra = perch_vectors(perch, samples, track) if perch is not None else None
        tracks.append(scan_features(track, extra, representation))
    unique, duplicates = unique_recordings(tracks)
    selected = recurring_windows(unique)
    results = {r["id"]: r for r in decisions if "error" not in r}
    for key, previous in duplicates.items():
        results[key]["duplicate_of"] = previous
    rows, vectors = [], []
    for track in unique:
        record = results[track.id]
        if track.id not in selected:
            record["skipped"] = "No usable window or independent session"
            continue
        i = selected[track.id]
        record["start_s"] = track.offset + 4 * i
        group = f"session:{track.group}" if track.group else f"file:{len(rows)}"
        rows.append(
            {"id": track.id, "source": "batch", "group_id": group, "offset": record["start_s"]}
        )
        vectors.append(track.vectors[i])
    values = np.stack(vectors) if vectors else np.empty((0, 0))
    review = review_calls(rows, values, shared=shared)
    similarity = np.clip(values @ values.T, -1, 1)
    for i, row in enumerate(rows):
        seen = {row["group_id"]}
        matches = []
        for j in np.argsort(-similarity[i], kind="stable"):
            other = rows[j]
            if other["group_id"] in seen:
                continue
            seen.add(other["group_id"])
            matches.append(
                {"id": other["id"], "start_s": other["offset"], "cosine": float(similarity[i, j])}
            )
            if len(matches) == 5:
                break
        results[row["id"]]["matches"] = matches
    return {
        **review,
        **({"representation": representation} if representation != "birdnet" else {}),
        "method": "shared_neighbors_scan" if shared else "noise_filtered_cross_session_scan",
        "scope": "Review only. Up to 180 seconds per file. Shared background can produce similar calls and unreliable clusters.",
        "observations": decisions,
        "selected_recordings": len(rows),
    }


def analyze_records(lines, model, encoder):
    """Review only recordings flagged unfamiliar by the frozen audio classifier."""
    clips_seen = {}
    decisions, rows, features, pending = [], [], [], []

    def flush():
        if pending:
            features.append(response_features(*whole_features(encoder, np.stack(pending))))
            pending.clear()

    for result, samples, group, _, start in audio_records(lines, decisions):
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
        clips_seen[digest] = result["id"]
        rows.append(
            {
                "source": "batch",
                "id": result["id"],
                "offset": start + offset,
                "group_id": group or f"file:{digest.hex()}",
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--scan-field",
        action="store_true",
        help="Find recurring four-second windows in a small batch of field recordings",
    )
    modes.add_argument("--query-id", help="Search all recordings using a call from this row")
    parser.add_argument(
        "--scan-encoder",
        choices=("birdnet", "perch", "combined"),
        help="Field similarity features. All modes use BirdNET for the noise filter.",
    )
    parser.add_argument(
        "--shared-neighbors",
        action="store_true",
        help="Group field windows using shared neighbors from at least four sessions",
    )
    parser.add_argument(
        "--query-window", type=int, help="Zero-based 4 s window in query (default 0)"
    )
    args = parser.parse_args()
    if args.shared_neighbors and not args.scan_field:
        parser.error("--shared-neighbors requires --scan-field")
    if args.scan_encoder and not args.scan_field:
        parser.error("--scan-encoder requires --scan-field")
    if args.query_window is not None and (args.query_id is None or args.query_window < 0):
        parser.error("--query-window requires --query-id and a nonnegative index")
    if args.output.exists() and args.output.samefile(args.input):
        parser.error("Choose a separate output file")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model = get_models()
    if args.query_id is None and model.birdnet is None:
        raise ValueError("Discovery requires the production BirdNET model")
    with args.input.open("rb") as lines:
        if not args.scan_field:
            encoder = BirdnetEncoder(
                model.device, model.audio_classes, BIRDNET_ALIASES, separate_human=True
            )
        if args.scan_field:
            representation = args.scan_encoder or "birdnet"
            perch = None
            if representation != "birdnet":
                from .perch import PerchEncoder

                try:
                    perch = PerchEncoder(model.audio_classes)
                except (ImportError, FileNotFoundError, ValueError) as exc:
                    parser.error(f"Perch scan needs local ONNX Runtime and verified weights. {exc}")
            report = scan_records(
                lines,
                model,
                shared=args.shared_neighbors,
                representation=representation,
                perch=perch,
            )
        elif args.query_id is None:
            report = analyze_records(lines, model, encoder)
        else:
            try:
                report = search_records(lines, encoder, args.query_id, args.query_window or 0)
            except ValueError as exc:
                parser.error(str(exc))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.query_id is not None:
        print(len(report["observations"]), "inputs,", len(report["matches"]), "matches for review")
        return
    print(
        len(report["observations"]),
        "inputs,",
        report["selected_recordings" if args.scan_field else "unique_unfamiliar"],
        "selected recordings," if args.scan_field else "unique unfamiliar,",
        len(report["groups"]),
        "groups,",
        len(report["reciprocal_neighbors"]),
        "reciprocal pairs",
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
