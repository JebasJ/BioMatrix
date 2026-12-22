"""Compare unfamiliar calls across independent sessions without assigning names."""

from collections import Counter

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .discover_calls import nearest_matches, review_groups
from .discovery import density_clusters
from .evaluate_acoustic import interval
from .train_calls import session


def reference_pairs(rows, classes):
    """Same unfamiliar label across sessions. Shared known co-calls never count."""
    vocabulary = set(classes)
    groups = np.array([session(r) for r in rows])
    targets = [set(r["labels"]) - vocabulary if r["kind"] == "unknown" else set() for r in rows]
    cross = groups[:, None] != groups[None, :]
    truth = np.array([[bool(a & b) for b in targets] for a in targets], dtype=bool)
    return cross, cross & truth


def pair_scores(labels, cross, truth):
    pairs = np.triu(cross & (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0), 1)
    correct = int((pairs & truth).sum())
    proposed = int(pairs.sum())
    possible = int(np.triu(truth, 1).sum())
    return {
        "correct": correct,
        "proposed": proposed,
        "possible": possible,
        "precision": correct / proposed if proposed else None,
        "recall": correct / possible if possible else None,
        "f1": 2 * correct / (proposed + possible) if possible else None,
    }


def retrieval(similarities, cross, truth):
    """Rank only other sessions. Exclude queries with no relevant item in that pool."""
    queries = np.flatnonzero(truth.any(axis=1))
    hits = 0
    ap = []
    for i in queries:
        others = np.flatnonzero(cross[i])
        order = others[np.argsort(-similarities[i, others], kind="stable")]
        ranks = np.flatnonzero(truth[i, order]) + 1
        hits += int(ranks[0] == 1)
        ap.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
    return hits, np.asarray(ap)


def cluster_scores(labels, rows, classes, cross, truth):
    """Match production purity, which counts all annotations of clustered windows."""
    groups = sorted(set(labels) - {-1})
    correct = total = 0
    for label in groups:
        counts = Counter(
            name
            for i in np.flatnonzero(labels == label)
            for name in (rows[i]["labels"] or [rows[i]["kind"]])
        )
        correct += max(counts.values())
        total += sum(counts.values())
    subgroups = {}
    for mixed in (False, True):
        members = [
            i
            for i, r in enumerate(rows)
            if r["kind"] == "unknown" and bool(set(classes).intersection(r["labels"])) == mixed
        ]
        subgroups["mixed" if mixed else "pure_unknown"] = {
            "observations": len(members),
            "clustered": int((labels[members] >= 0).sum()),
        }
    return {
        "clusters": len(groups),
        "unclustered": int((labels == -1).sum()),
        "unclustered_share": float(np.mean(labels == -1)),
        "reference_label_purity": correct / total if total else None,
        "subgroups": subgroups,
        "pairs": pair_scores(labels, cross, truth),
    }


def similarity_tree(features):
    if not np.isfinite(features).all() or len(features) < 2:
        raise ValueError("Need at least two finite observations")
    similarity = np.clip(features @ features.T, -1, 1)
    distance = 1.0 - similarity[np.triu_indices(len(features), 1)]
    return similarity, linkage(distance, method="average")


def recurring_clusters(tree, cutoff, groups):
    """Require two independent sessions per cluster, even for very similar calls."""
    labels = fcluster(tree, 1.0 - cutoff, criterion="distance")
    for k in np.unique(labels):
        members = labels == k
        if len(set(groups[members])) < 2:
            labels[members] = -1
    return labels


def select_settings(rows, features, classes):
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Only validation observations may select discovery settings")
    groups = np.array([session(r) for r in rows])
    cross, truth = reference_pairs(rows, classes)
    if not truth.any():
        raise ValueError("No recurring validation labels")
    grid = [i / 100 for i in range(20, 100, 5)]
    cutoffs = {}
    scores = {}
    for name, values in features.items():
        _, tree = similarity_tree(values)
        scores[name + "_density"] = pair_scores(density_clusters(values), cross, truth)
        trials = {
            cutoff: pair_scores(recurring_clusters(tree, cutoff, groups), cross, truth)
            for cutoff in grid
        }
        cutoffs[name] = max(grid, key=lambda t: (trials[t]["f1"], trials[t]["precision"] or 0, t))
        scores[name + "_average"] = trials[cutoffs[name]]
    return {
        "validation_grid": grid,
        "cutoffs": cutoffs,
        "selected": max(scores, key=lambda k: (scores[k]["f1"], scores[k]["precision"] or 0)),
    }


def compare(rows, features, offsets, classes, settings):
    if len({r["id"] for r in rows}) != len(rows) or any(
        len(x) != len(rows) for x in [offsets, *features.values()]
    ):
        raise ValueError("Duplicate or misaligned observations")
    groups = np.array([session(r) for r in rows])
    cross, truth = reference_pairs(rows, classes)
    targets = [set(row["labels"]) - set(classes) for row in rows]
    repeated = Counter(
        label
        for i, j in zip(*np.where(np.triu(truth, 1)))
        for label in sorted(targets[i] & targets[j])
    )
    report = {
        "observations": len(rows),
        "sessions": len(set(groups)),
        "reference_pairs_by_label": dict(repeated),
        "retrieval": {},
        "methods": {},
    }
    review = {}
    query_groups = groups[truth.any(axis=1)]
    per_query = {}
    for name, values in features.items():
        similarity, tree = similarity_tree(values)
        hits, ap = retrieval(similarity, cross, truth)
        per_query[name] = ap
        report["retrieval"][name] = {
            "eligible_queries": len(ap),
            "query_sessions": len(set(query_groups)),
            "first_correct": hits,
            "mean_average_precision": float(ap.mean()) if len(ap) else None,
        }
        trials = {"density": density_clusters(values)}
        # External-only sensitivity checks have no validation-fitted distance cutoff.
        if name in settings["cutoffs"]:
            trials["average"] = recurring_clusters(tree, settings["cutoffs"][name], groups)
        for method, labels in trials.items():
            key = name + "_" + method
            report["methods"][key] = cluster_scores(labels, rows, classes, cross, truth)
            if key == settings["selected"]:
                short = name.startswith("peak")
                times = offsets if short else np.zeros(len(rows))
                review = {
                    "method": key,
                    "window_s": 2 if short else 4,
                    "groups": review_groups(labels, similarity, rows, times, cross),
                    "reciprocal_neighbors": nearest_matches(similarity, rows, times, cross),
                }
    for name, ap in per_query.items():
        if name != "whole" and len(query_groups):
            report["retrieval"][name]["map_delta_vs_whole_95pct"] = interval(
                ap - per_query["whole"], query_groups
            )
    positions = {row["id"]: i for i, row in enumerate(rows)}
    matches = review["reciprocal_neighbors"]
    hits = [bool(truth[positions[a], positions[b]]) for a, b in (x["ids"] for x in matches)]
    report["reciprocal_neighbors"] = {
        "proposed": len(hits),
        "correct": sum(hits),
        "correct_first_ten": sum(hits[:10]),
    }
    return report, review
