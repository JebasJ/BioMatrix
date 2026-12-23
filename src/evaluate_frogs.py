"""Offline test of frozen acoustic discovery on Indian frogs outside BirdNET's labels."""

import csv
import hashlib
import json
from collections import Counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import collect_frog_check as frogs

from .acoustic import window_batches
from .audio_expansion import pcm_digest
from .batch import AUDIO_VARIANTS, offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .call_search import find_matches, index_recording
from .call_signature import disjoint_pairs, signature_features
from .check_audio_sessions import checked_files
from .config import DATA, MODELS, PROCESSED, ROOT
from .discover_calls import representative
from .discovery import density_clusters
from .evaluate_acoustic import interval
from .evaluate_audio_review import existing_audio_hashes
from .evaluate_discovery import descriptors, local_split
from .features import decode_audio
from .inference import WildlifeModels
from .recurrence import cluster_scores, reference_pairs, retrieval
from .train_calls import session, session_splits

OUT = MODELS / "discovery_experiment" / "frogs.json"


def verify_inventory(plan, inventory, previous):
    """Check all metadata before opening any media or passing it to inference."""
    rows = inventory["focal"]
    planned = {r["id"]: r for r in plan["focal"]}
    if (
        not rows
        or set(frogs.contributors(rows)) != set(frogs.contributors(plan["focal"]))
        or len({r["id"] for r in rows}) != len(rows)
        or any(
            r["id"] not in planned or any(r.get(k) != v for k, v in planned[r["id"]].items())
            for r in rows
        )
        or frogs.retain(rows, previous) != rows
    ):
        raise ValueError("Changed or repeated focal records")
    if set(plan["timed"]) != set(inventory["timed"]) or any(
        inventory["timed"][name].get(k) != v
        for name, record in plan["timed"].items()
        for k, v in record.items()
    ):
        raise ValueError("Timed annotation mismatch")


def recordings():
    plan = frogs.frozen_plan()
    if plan != json.loads((frogs.OUT / "plan.json").read_text()):
        raise ValueError("Changed collection plan")
    inventory = json.loads((frogs.OUT / "inventory.json").read_text())
    paths, _, _ = checked_files()
    previous = existing_audio_hashes(paths)
    previous.update(frogs.exclusions()[2])
    previous.update(
        pcm_digest(frogs.birds.VERIFIED / name)
        for name in json.loads((frogs.birds.VERIFIED / "inventory.json").read_text())
    )
    verify_inventory(plan, inventory, previous)
    for record in [*inventory["focal"], *inventory["timed"].values()]:
        path = frogs.OUT / record["id"]
        digest = pcm_digest(path)
        if record["id"] in inventory["timed"]:
            with path.open("rb") as file:
                matches = hashlib.file_digest(file, "sha256").hexdigest() == record["sha256"]
        else:
            matches = digest == record["pcm_sha256"]
        if digest in previous or not matches:
            raise ValueError("Changed or repeated frog recording")
        previous.add(digest)
    return inventory


def controls(metadata):
    """One file per ESC-50 non-biological category from the original test split."""
    with (DATA / "ESC-50/ESC-50-master/meta/esc50.csv").open(newline="") as f:
        categories = {r["filename"]: r["category"] for r in csv.DictReader(f)}
    seen = set()
    result = []
    for row in sorted(metadata, key=lambda r: r["id"]):
        if row["source"] == "ESC-50" and row["split"] == "test" and row["kind"] == "noise":
            label = categories[row["source_id"]]
            if label not in seen:
                result.append(row)
                seen.add(label)
    return result


def windows(rows):
    clips = np.empty((len(rows), 128000), dtype=np.float32)
    for indices, batch in window_batches(rows):
        clips[indices] = batch
    return clips


def score_pool(rows, features, classes):
    if len({r["id"] for r in rows}) != len(rows) or any(
        len(x) != len(rows) for x in features.values()
    ):
        raise ValueError("Repeated or misaligned inputs")
    groups = np.array([session(r) for r in rows])
    result = {"observations": len(rows), "sessions": len(set(groups)), "methods": {}}
    if not rows:
        return result
    cross, truth = reference_pairs(rows, classes)
    query = truth.any(axis=1)
    result.update(eligible_queries=int(query.sum()), positive_pairs=int(np.triu(truth, 1).sum()))
    ap = {}
    for name, matrix in features.items():
        similarities = np.clip(matrix @ matrix.T, -1, 1)
        first, ap[name] = retrieval(similarities, cross, truth)
        pairs = disjoint_pairs(similarities, groups)
        stats = {
            "first_correct": first,
            "map": float(ap[name].mean()) if query.any() else None,
            "reviewed": len(pairs),
            "correct": sum(bool(truth[i, j]) for i, j in pairs),
            "pairs": [[rows[i]["id"], rows[j]["id"]] for i, j in pairs],
            "noise_pairs": sum("noise" in (rows[i]["kind"], rows[j]["kind"]) for i, j in pairs),
        }
        if len(rows) >= 5:
            stats["density"] = cluster_scores(density_clusters(matrix), rows, classes, cross, truth)
        result["methods"][name] = stats
    if query.any():
        for name, values in ap.items():
            if name != "whole":
                result["methods"][name]["map_delta_95pct"] = interval(
                    values - ap["whole"], groups[query]
                )
    return result


def comparison_vectors(clips, features):
    """Fixed comparisons. The waveform arm gets only the same preselected samples."""
    if len({hashlib.sha256(x.tobytes()).digest() for x in clips}) != len(clips):
        raise ValueError("Duplicate review clip")
    vectors = {k: features[k] for k in ("whole", "whole_profile", "peak")}
    vectors.update(signature_features(clips, vectors["whole"]))
    return vectors


def annotated_decisions(segments, events):
    """Count each event once using its midpoint, even when it spans two windows."""
    if not segments or not events:
        raise ValueError("Expected timed observations")
    counts = Counter()
    for a, b in events:
        if not 0 <= a < b <= segments[-1].end:
            raise ValueError("Invalid event time")
        mid = (a + b) / 2
        i = int(mid // 4)
        if not (i < len(segments) and segments[i].start <= mid < segments[i].end):
            raise ValueError("Unexpected segment boundary")
        counts[i] += 1
    return {
        "annotated_windows": len(counts),
        "window_decisions": dict(Counter(segments[i].classification for i in counts)),
        "event_decisions": dict(
            Counter(segments[i].classification for i in counts for _ in range(counts[i]))
        ),
    }


def evaluate_queries(queries, gallery, rows):
    """Use labels only after ranking. Count missed calls in both denominators."""
    truth = {r["id"]: r["labels"][0] for r in rows if r["kind"] == "unknown"}
    alerts = {r["id"] for r in rows if r["baseline"] == "unknown"}
    results = {}
    for key, pool in (
        ("all", gallery),
        ("alerts", [r for r in gallery if r.id in alerts]),
    ):
        cases = []
        for query, window, species in queries:
            matches = find_matches(query, window, pool)
            ranks = [i for i, m in enumerate(matches, start=1) if truth.get(m["id"]) == species]
            cases.append(
                {
                    "query": query.id,
                    "window": window,
                    "matches": matches,
                    "correct_ranks": ranks,
                }
            )
        results[key] = {
            "gallery": len(pool),
            "queries": len(cases),
            "top1": sum(1 in c["correct_ranks"] for c in cases),
            "top5": sum(bool(c["correct_ranks"]) for c in cases),
            "relevant": sum(len(c["correct_ranks"]) for c in cases),
            "reviewed": sum(len(c["matches"]) for c in cases),
            "cases": cases,
        }
    groups = np.array([q.group for q, _, _ in queries])
    if len(set(groups)) > 1:
        for k in (1, 5):
            hits = [
                np.array(
                    [any(i <= k for i in c["correct_ranks"]) for c in results[m]["cases"]], int
                )
                for m in ("all", "alerts")
            ]
            results[f"top{k}_delta_95pct"] = interval(hits[0] - hits[1], groups)
    return results


def external(inventory, metadata, encoder, models, classes):
    # The comparison encoder has already cached optimized TorchScript graphs.
    # Load a fresh instance for identical execution to the standalone search.
    search_encoder = BirdnetEncoder(encoder.device, classes, BIRDNET_ALIASES, separate_human=True)
    results = {"field": {}}
    field_queries = []
    gallery = []
    for name, r in inventory["timed"].items():
        sound = decode_audio(frogs.OUT / name, sample_rate_target=32000, local_only=True)
        # Limit the decode before resampling, just as the CLI does at its cutoff.
        excerpt = decode_audio(frogs.OUT / name, 180, 32000, local_only=True)
        query = index_recording(search_encoder, excerpt, id=name, group=r["session"])
        midpoints = [(a + b) / 2 for a, b in r["events"]]
        occupied = sorted({int(t // 4) for t in midpoints if t < 180})
        field_queries.extend((query, i, r["species"]) for i in occupied)
        results["field"][name] = {
            "species": r["species"],
            "seconds": len(sound) / 32000,
            "events": len(r["events"]),
            **{
                k: annotated_decisions(m.analyze_audio(sound).segments, r["events"])
                for k, m in models.items()
            },
        }
    rows, clips = [], []
    for r in inventory["focal"]:
        sound = decode_audio(frogs.OUT / r["id"], 180, 32000, local_only=True)
        decisions = {k: m.analyze_audio(sound) for k, m in models.items()}
        offset, clip = representative(encoder, sound, decisions["baseline"].segments)
        rows.append(
            {
                "source": "GBIF",
                "id": r["id"],
                "offset": offset,
                "labels": [r["species"]],
                "kind": "unknown",
                "group_id": r["recordist"].strip().casefold(),
                **{k: decision.classification for k, decision in decisions.items()},
            }
        )
        gallery.append(index_recording(search_encoder, sound, id=r["id"], group=session(rows[-1])))
        clips.append(clip)
    n = len(rows)
    negatives = controls(metadata)
    for row, clip in zip(negatives, windows(negatives), strict=True):
        rows.append({**row, **{k: m.analyze_audio(clip).classification for k, m in models.items()}})
        control = decode_audio(ROOT / row["path"], 4, 32000, local_only=True)
        gallery.append(index_recording(search_encoder, control, id=row["id"], group=session(row)))
        clips.append(clip)
    queries = [(g, 0, r["labels"][0]) for g, r in zip(gallery[:n], rows[:n], strict=True)]
    results["search"] = {
        "first_window": evaluate_queries(queries, gallery, rows),
        "timed_windows": evaluate_queries(field_queries, gallery, rows),
    }
    clips = np.stack(clips)
    features, _ = descriptors(encoder, clips)
    vectors = comparison_vectors(clips, features)

    def pool(indices):
        return score_pool(
            [rows[i] for i in indices], {k: v[indices] for k, v in vectors.items()}, classes
        )

    results["species"] = dict(Counter(r["labels"][0] for r in rows[:n]))
    results["files"] = [{k: r[k] for k in ("id", "offset", "kind", *models)} for r in rows]
    results["focal_all"] = pool(list(range(n)))
    results["with_controls"] = pool(list(range(len(rows))))
    for method in models:
        results[method] = {
            "focal_decisions": dict(Counter(r[method] for r in rows[:n])),
            "control_decisions": dict(Counter(r[method] for r in rows[n:])),
            "flagged": pool([i for i, r in enumerate(rows) if r[method] == "unknown"]),
        }
    return results


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    models = {name: WildlifeModels(audio_variant=name) for name in AUDIO_VARIANTS}
    base = models["baseline"]
    if base.birdnet is None:
        raise ValueError("Requires cached BirdNET")
    classes = base.audio_classes
    encoder = BirdnetEncoder(base.device, classes, BIRDNET_ALIASES, separate_human=True)
    if not set(encoder.outside_species) <= frogs.vocabulary():
        raise ValueError("Unexpected BirdNET vocabulary")
    metadata = [
        json.loads(line) for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    session_splits(metadata)
    report = {
        "scope": (
            "Development evaluation. Focal labels cover recordings. Pair comparisons use "
            "default representative clips and up to five disjoint source pairs. "
            "Search ranks whole-window embeddings from all clips in the first 180 s. "
            "Timed calls from one session are a separate check."
        )
    }
    for split in ("validation", "test"):
        rows, features, _ = local_split(encoder, metadata, split)
        report[split] = score_pool(rows, comparison_vectors(windows(rows), features), classes)
        print(split, report[split]["observations"], flush=True)
    inventory = recordings()
    print("Verified", len(inventory["focal"]), "focal recordings", flush=True)
    report["inventory_sha256"] = hashlib.sha256(
        (frogs.OUT / "inventory.json").read_bytes()
    ).hexdigest()
    report["external"] = external(inventory, metadata, encoder, models, classes)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Focal decisions", report["external"]["baseline"]["focal_decisions"])
    for pool in ("alerts", "all"):
        stats = report["external"]["search"]["first_window"][pool]
        print(pool, "top-1", stats["top1"], "top-5", stats["top5"], "of", stats["queries"])
    for key, v in report["external"]["focal_all"]["methods"].items():
        print(key, "mAP", v["map"], "correct pairs", v["correct"], "/", v["reviewed"])


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
