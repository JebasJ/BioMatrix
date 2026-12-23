"""Check whether suppressing background directions improves cross-session call grouping."""

import json
from collections import Counter
from itertools import combinations_with_replacement, product

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.audio_expansion import EXPERIMENT
from src.batch import offline
from src.call_scan import recurring_windows, unique_recordings
from src.config import DATA, PROCESSED
from src.discovery import density_clusters
from src.evaluate_call_scan import load as load_scan
from src.evaluate_neighbors import development, original
from src.open_set import unit_vectors
from src.recurrence import cluster_scores, pair_scores, reference_pairs
from src.shared_neighbors import shared_clusters
from src.train_calls import load_inputs, session

OUT = DATA / "expansion/experiments/discovery_background/report.json"


def background_basis(values, size):
    """Use uncentered singular vectors of labeled training noise, with no test fitting."""
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite training background embeddings")
    return np.linalg.svd(unit_vectors(values), full_matrices=False)[2][:size]


def suppress(values, basis, rank, strength):
    if rank == 0 or strength == 0:
        return values
    components = basis[:rank]
    return unit_vectors(values - strength * ((values @ components.T) @ components))


def assign(values, groups, method):
    if method == "density":
        return density_clusters(values) if len(values) >= 5 else np.full(len(values), -1)
    if method == "shared":
        return shared_clusters(values, groups)
    raise ValueError(f"Unexpected grouping method {method}")


def projection_grid():
    return [(0, 0.0), *product((1, 2, 4, 8, 16), (0.25, 0.5, 0.75, 1.0))]


def choose(rows, values):
    """Score clean and background-augmented development folds with disjoint sessions."""
    if not rows or len(rows) != len(values) or any(r["split"] != "train" for r in rows):
        raise ValueError("Background suppression selection requires training-only rows")
    groups = np.asarray([session(r) for r in rows])
    background = np.array([r["kind"] == "noise" for r in rows])
    folds = []
    for fit, check in GroupKFold(n_splits=5).split(values, groups=groups):
        basis = background_basis(values[fit][background[fit]], size=16)
        for idx in (check[~background[check]], check):
            subset = [rows[i] for i in idx]
            cross, truth = reference_pairs(subset, [])
            if truth.any():
                folds.append((values[idx], groups[idx], cross, truth, basis))
    if len(folds) != 10:
        raise ValueError("Each development fold needs cross-session focal matches")
    trials = []
    for method, (rank, strength) in product(("density", "shared"), projection_grid()):
        values_f1 = []
        for x, g, cross, truth, basis in folds:
            assignment = assign(suppress(x, basis, rank, strength), g, method)
            values_f1.append(pair_scores(assignment, cross, truth)["f1"])
        trials.append(
            {
                "method": method,
                "rank": rank,
                "strength": strength,
                "f1_clean": float(np.mean(values_f1[::2])),
                "f1_with_controls": float(np.mean(values_f1[1::2])),
                "mean_f1": float(np.mean(values_f1)),
            }
        )
    # Count the unmodified comparisons when choosing whether any projection is useful.
    best = max(trials, key=lambda r: (r["mean_f1"], -r["rank"], -r["strength"]))
    projected = max(
        (r for r in trials if r["rank"]),
        key=lambda r: (r["mean_f1"], -r["rank"], -r["strength"]),
    )
    return best, projected, trials, background_basis(values[background], size=16)


def category(row, vocabulary):
    if row["kind"] == "unknown":
        return "mixed" if vocabulary.intersection(row["labels"]) else "pure"
    if row["kind"] == "noise":
        return "background"
    return "known"


def breakdown(assignment, rows, classes, cross, truth):
    vocabulary = set(classes)
    kinds = np.asarray([category(r, vocabulary) for r in rows])
    proposed = np.triu(
        cross & (assignment[:, None] == assignment[None, :]) & (assignment[:, None] >= 0),
        1,
    )
    truth = np.triu(truth, 1)
    by_pair = {}
    for a, b in combinations_with_replacement(sorted(set(kinds)), 2):
        choose_pair = (kinds[:, None] == a) & (kinds[None, :] == b)
        choose_pair = choose_pair | choose_pair.T
        by_pair[f"{a}/{b}"] = {
            "proposed": int((choose_pair & proposed).sum()),
            "correct": int((choose_pair & proposed & truth).sum()),
            "possible": int((choose_pair & truth).sum()),
        }
    return {
        "windows": dict(Counter(kinds.tolist())),
        "grouped": dict(Counter(kinds[assignment >= 0].tolist())),
        "pairs": by_pair,
        "background_pairs": int(
            (proposed & ((kinds == "background")[:, None] | (kinds == "background")[None, :])).sum()
        ),
        "known_pairs": int(
            (proposed & ((kinds == "known")[:, None] | (kinds == "known")[None, :])).sum()
        ),
    }


def evaluate(rows, values, classes, basis, policy, active=None):
    if len(rows) != len(values) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Observations and embeddings must align")
    if active is None:
        active = np.ones(len(rows), dtype=bool)
    groups = np.asarray([session(r) for r in rows])
    cross, truth = reference_pairs(rows, classes)
    x = values[active]
    projected = suppress(x, basis, policy["rank"], policy["strength"])
    stats = {}
    for name, method, features in [
        ("density", "density", x),
        ("shared", "shared", x),
        ("projected", policy["method"], projected),
    ]:
        labels = np.full(len(rows), -1)
        labels[active] = assign(features, groups[active], method)
        stats[name] = {
            **cluster_scores(labels, rows, classes, cross, truth),
            "breakdown": breakdown(labels, rows, classes, cross, truth),
        }
        if any(r["kind"] == "noise" and not r["labels"] for r in rows):
            # Purity can reward grouping unlabeled background with itself.
            del stats[name]["reference_label_purity"]
    return {"observations": len(rows), "selected": int(active.sum()), "methods": stats}


def scan_cohort(*names):
    tracks, labels = [], {}
    for name in names:
        records, reference = load_scan(name)
        if labels.keys() & reference.keys():
            raise ValueError("Overlapping scan recordings")
        tracks.extend(records)
        labels.update(reference)
    tracks, duplicates = unique_recordings(tracks)
    if duplicates:
        raise ValueError("Repeated scan recording")
    chosen = recurring_windows(tracks)
    rows = [
        {
            "id": track.id,
            "source": "scan",
            "group_id": track.group,
            "kind": "unknown" if labels[track.id] else "noise",
            "labels": [labels[track.id]] if labels[track.id] else [],
        }
        for track in tracks
    ]
    values = np.stack([track.vectors[chosen.get(track.id, 0)] for track in tracks])
    return rows, values, np.array([track.id in chosen for track in tracks])


def main():
    metadata = [
        json.loads(line) for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    _, classes = load_inputs()
    _, (train, x, _), (validation, v, _) = development(metadata, classes)
    best, projected, trials, basis = choose(train, x)
    print("Development winner", best, "best projection", projected, flush=True)
    report = {
        "development": {
            "focal_recordings": sum(r["kind"] != "noise" for r in train),
            "background_recordings": sum(r["kind"] == "noise" for r in train),
            "winner": best,
            "projection_for_diagnostic": projected,
            "trials": trials,
            "training_data": str((EXPERIMENT / "manifest.jsonl").relative_to(DATA)),
        },
        "scope": "Fixed input alerts and clips. Projection fitted using development audio only.",
        "cohorts": {
            "validation": evaluate(validation, v, classes, basis, projected),
            "original": evaluate(*original(metadata, "test"), classes, basis, projected),
        },
    }
    for name, names in [
        ("field", ("field",)),
        ("field_with_controls", ("field", "controls")),
        ("external_birds", ("birds",)),
    ]:
        rows, values, active = scan_cohort(*names)
        report["cohorts"][name] = evaluate(rows, values, [], basis, projected, active)
    for key, cohort in report["cohorts"].items():
        print(key, {m: s["pairs"] for m, s in cohort["methods"].items()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
