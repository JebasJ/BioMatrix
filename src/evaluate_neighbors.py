"""Choose a shared-neighbor policy on development calls and replay fixed acoustic cohorts."""

import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audio_expansion import EXPERIMENT
from .audio_transfer import bags, inputs
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .call_scan import recurring_windows, unique_recordings
from .config import MODELS, PROCESSED
from .discovery import capped_unknowns, density_clusters
from .evaluate_call_scan import load as load_scan
from .evaluate_discovery import OUT, external
from .inference import WildlifeModels
from .open_set import unit_vectors
from .recurrence import cluster_scores, pair_scores, reference_pairs
from .shared_neighbors import shared_clusters
from .train_calls import session, session_splits


def original(metadata, split):
    with np.load(MODELS / f"birdnet_{split}.npz") as saved:
        rows = [metadata[i] for i in saved["indices"]]
        if any(r["split"] != split for r in rows):
            raise ValueError("Wrong split in acoustic archive")
        take = capped_unknowns(rows, saved["outcomes"], saved["novelty"])
        return [rows[i] for i in take], unit_vectors(saved["embeddings"][take])


def development(metadata, classes):
    roles = session_splits(metadata)
    records = list(map(json.loads, (EXPERIMENT / "manifest.jsonl").read_text().splitlines()))
    extra = inputs(records, classes, EXPERIMENT / "features.npz")
    focal = extra.subset(
        [i for i, r in enumerate(records) if r["split"] == "train" and r["kind"] == "weak"]
    )
    # Simulate an unfamiliar species by withholding its identity from clustering.
    # One peak per recording, selected by the maximum across all local scores.
    picks = [indices[int(focal.prior[indices].max(1).argmax())] for indices in bags(focal.rows)]
    rows = [dict(r, group_id=r["group"], kind="unknown") for r in focal.subset(picks).rows]
    audio = unit_vectors(focal.x[picks])
    with np.load(MODELS / "birdnet_train.npz") as saved:
        train = [metadata[i] for i in saved["indices"]]
        eligible = roles[saved["indices"]] == "train"
        picks, seen = [], set()
        for i in saved["noise"].argsort(kind="stable"):
            row = train[i]
            if row["kind"] == "noise" and eligible[i] and row["group_id"] not in seen:
                picks.append(i)
                seen.add(row["group_id"])
            if len(picks) == 60:
                break
        if len(picks) != 60:
            raise ValueError("Missing training controls")
        noise = unit_vectors(saved["embeddings"][picks])
    return [
        (rows, audio, []),
        (rows + [train[i] for i in picks], np.vstack([audio, noise]), []),
        (*original(metadata, "validation"), classes),
    ]


def select(cases):
    if len(cases) != 3:
        raise ValueError("Expected training, training with controls and validation")
    cases_for_search = []
    for (rows, x, classes), role in zip(cases, ("train", "train", "validation"), strict=True):
        if not rows or any(r["split"] != role for r in rows):
            raise ValueError("Only training and validation may select settings")
        sessions = [session(r) for r in rows]
        cross, truth = reference_pairs(rows, classes)
        if not truth.any():
            raise ValueError("Missing reference pairs")
        cases_for_search.append((x, sessions, cross, truth))
    trials = []
    for votes, k, w, method, t in product(
        (False, True), (3, 6, 12), (0.25, 0.5), ("complete", "average"), (0.3, 0.4, 0.5, 0.6)
    ):
        policy = {
            "neighbors": k,
            "weight": w,
            "method": method,
            "cutoff": t,
            "session_votes": votes,
        }
        scores = [
            pair_scores(shared_clusters(x, g, **policy), cross, truth)["f1"]
            for x, g, cross, truth in cases_for_search
        ]
        value = float(np.average(scores, weights=[1, 1, 2]))
        trials.append({"policy": policy, "pair_f1": scores, "objective": value})
    return max(trials, key=lambda item: item["objective"]), trials


def compare(rows, values, classes, active=None):
    if not rows or len(rows) != len(values) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated or misaligned observations")
    if active is None:
        active = np.ones(len(rows), bool)
    active = np.asarray(active)
    if active.dtype != bool or active.shape != (len(rows),):
        raise ValueError("Expected one selection flag per observation")
    groups = np.array([session(r) for r in rows])
    vectors = values[active]
    assignments = {
        "density": density_clusters(vectors) if len(vectors) >= 5 else np.full(len(vectors), -1),
        "shared": shared_clusters(vectors, groups[active]),
    }
    # Only here do reference labels enter cohort scoring.
    cross, truth = reference_pairs(rows, classes)
    result = {
        "observations": len(rows),
        "selected": int(active.sum()),
        "sessions": len(set(groups)),
    }
    for key, labels in assignments.items():
        full = np.full(len(rows), -1)
        full[active] = labels
        stats = cluster_scores(full, rows, classes, cross, truth)
        # Majority-label purity gives credit for a cluster of background clips.
        # Omit it for added controls. Preserve the original benchmark's definition.
        if len(classes) == 0 and any(row["kind"] == "noise" and not row["labels"] for row in rows):
            stats.pop("reference_label_purity")
        result[key] = stats
    return result


def scan_case(*names):
    tracks, labels = [], {}
    for name in names:
        records, targets = load_scan(name)
        tracks.extend(records)
        labels.update(targets)
    tracks, duplicates = unique_recordings(tracks)
    if duplicates:
        raise ValueError("Repeated scan recording")
    chosen = recurring_windows(tracks)
    values = np.stack([r.vectors[chosen.get(r.id, 0)] for r in tracks])
    rows = [
        {
            "id": r.id,
            "source": "scan",
            "group_id": r.group,
            "kind": "unknown" if labels[r.id] else "noise",
            "labels": [labels[r.id]] if labels[r.id] else [],
        }
        for r in tracks
    ]
    return compare(rows, values, [], np.array([r.id in chosen for r in tracks]))


def main():
    torch.set_num_threads(4)
    model = WildlifeModels()
    classes = model.audio_classes
    metadata = list(map(json.loads, (PROCESSED / "audio_index.jsonl").read_text().splitlines()))
    dev = development(metadata, classes)
    choice, trials = select(dev)
    if choice["policy"] != {
        "neighbors": 3,
        "weight": 0.5,
        "method": "complete",
        "cutoff": 0.5,
        "session_votes": False,
    }:
        raise ValueError(f"Development choice changed: {choice}")
    report = {
        "selection": choice,
        "trials": trials,
        "scope": "Pair F1 across sessions. Reference labels apply to full recordings in field and focal checks. Controls cannot earn credit.",
    }
    print("Locked on development", choice, flush=True)
    for name, case in zip(("focal_train", "noise_train", "validation"), dev, strict=True):
        report[name] = compare(*case)
    report["test"] = compare(*original(metadata, "test"), classes)
    for name, sets in (
        ("field", ("field",)),
        ("field_controls", ("field", "controls")),
        ("birds", ("birds",)),
    ):
        report[name] = scan_case(*sets)
    encoder = BirdnetEncoder(model.device, classes, BIRDNET_ALIASES, separate_human=True)
    meta, rows, features, _ = external(encoder, model, classes)
    if meta["contributors"] != len(rows):
        raise ValueError("Expected one independent contributor per recording")
    flagged = np.array([r["decision"] == "unknown" for r in rows])
    report["external_flagged"] = compare(
        [r for r in rows if r["decision"] == "unknown"], features["whole"][flagged], classes
    )
    for k, v in report.items():
        if isinstance(v, dict) and "shared" in v:
            print(k, *[v[m]["pairs"]["f1"] for m in ("density", "shared")], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "neighbors_comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
