"""Cluster predicted unfamiliar samples using learned representations."""

import json
from collections import Counter

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

from .config import MODELS, PROCESSED, SEED
from .open_set import unit_vectors


def review_candidates(scores, classes):
    """Keep hypotheses for inspection only, independent of acceptance and labels."""
    return [
        {"species": classes[j], "score": float(scores[j])}
        for j in np.argsort(-np.asarray(scores), kind="stable")[:4]
    ]


def capped_unknowns(rows, outcomes, novelty):
    """Keep the five most novel unfamiliar observations per source, in stable order."""
    if not (len(rows) == len(outcomes) == len(novelty)):
        raise ValueError("Misaligned discovery metadata")
    selected = np.flatnonzero(np.asarray(outcomes) == "unknown")
    seen = Counter()
    keep = []
    for i in sorted(selected, key=lambda j: -novelty[j]):
        group = rows[i]["group_id"]
        if seen[group] < 5:
            seen[group] += 1
            keep.append(i)
    return np.asarray(keep, dtype=int)


def density_clusters(embeddings):
    """Production density settings for unit-normalized embeddings."""
    return HDBSCAN(
        min_cluster_size=max(4, min(10, len(embeddings) // 12)),
        min_samples=3,
        metric="euclidean",
    ).fit_predict(embeddings)


def subgroup_metrics(rows, classes, outcomes, points):
    """Score after clustering. Exclude known co-calls from unfamiliar label purity."""
    result = {}
    vocabulary = set(classes)
    for mixed in (True, False):
        subset = [
            i
            for i, row in enumerate(rows)
            if row["kind"] == "unknown" and bool(vocabulary.intersection(row["labels"])) == mixed
        ]
        selected = [points[rows[i]["id"]] for i in subset if rows[i]["id"] in points]
        clusters = Counter(p["cluster"] for p in selected if p["cluster"] is not None)
        counts = [
            Counter(
                n
                for p in selected
                if p["cluster"] == cluster
                for n in p["reference_labels"]
                if n not in vocabulary
            )
            for cluster in clusters
        ]
        total = sum(sum(c.values()) for c in counts)
        result["mixed" if mixed else "pure_unknown"] = {
            "windows": len(subset),
            "flagged": sum(str(outcomes[i]) == "unknown" for i in subset),
            "accepted_known": sum(str(outcomes[i]) == "known" for i in subset),
            "observations": len(selected),
            "clusters": len(clusters),
            "unclustered_share": 1 - sum(clusters.values()) / len(selected) if selected else None,
            "unfamiliar_label_purity": sum(max(c.values(), default=0) for c in counts) / total
            if total
            else None,
        }
    return result


def main():
    all_clusters = []
    all_points = []
    metrics = []
    queue = []
    reviews = {}
    for modality in ("audio", "image"):
        model_prefix = (
            "birdnet"
            if modality == "audio" and (MODELS / "birdnet_test.npz").exists()
            else "audio"
            if modality == "audio"
            else json.loads((MODELS / "vision_selection.json").read_text())["prefix"]
            if (MODELS / "vision_selection.json").exists()
            else "vision"
        )
        index_file = "audio_index.jsonl" if modality == "audio" else f"{model_prefix}_index.jsonl"
        metadata = [json.loads(line) for line in (PROCESSED / index_file).read_text().splitlines()]
        data = np.load(MODELS / f"{model_prefix}_test.npz")
        rows = [metadata[int(j)] for j in data["indices"]]
        # Explicit unknown outcome; ambiguous and environmental observations are evaluated separately.
        selected = np.flatnonzero(data["outcomes"] == "unknown")
        if modality == "audio":
            classes = json.loads((MODELS / f"{model_prefix}_metrics.json").read_text())["classes"]
            reviews = {
                rows[i]["id"]: review_candidates(data["probabilities"][i], classes)
                for i in selected
            }
        selected = capped_unknowns(rows, data["outcomes"], data["novelty"])
        if len(selected) < 5:
            continue
        embeddings = unit_vectors(data["embeddings"][selected])
        coords = PCA(n_components=2, random_state=SEED).fit_transform(embeddings)
        labels = density_clusters(embeddings)
        points = []
        for position, index in enumerate(selected):
            row = metadata[int(data["indices"][index])]
            points.append(
                {
                    "id": row["id"],
                    "modality": modality,
                    "cluster": f"{modality}-{int(labels[position])}"
                    if labels[position] >= 0
                    else None,
                    "x": float(coords[position, 0]),
                    "y": float(coords[position, 1]),
                    "novelty": float(data["novelty"][index]),
                    "source": row["source"],
                    "review_candidates": reviews.get(row["id"], []),
                    "reference_kind": row["kind"],
                    "reference_labels": row["labels"],
                }
            )
        all_points.extend(points)
        correct, total = 0, 0
        for label in sorted(set(labels) - {-1}):
            members = [point for point, cluster in zip(points, labels) if cluster == label]
            references = Counter(
                name
                for point in members
                for name in (point["reference_labels"] or [point["reference_kind"]])
            )
            reference_purity = references.most_common(1)[0][1] / sum(references.values())
            correct += references.most_common(1)[0][1]
            total += sum(references.values())
            representative = max(members, key=lambda point: point["novelty"])
            cluster_id = f"{modality}-{label}"
            novelty = float(np.mean([point["novelty"] for point in members]))
            recurrence = len(
                {
                    metadata[int(data["indices"][selected[i]])]["group_id"]
                    for i, c in enumerate(labels)
                    if c == label
                }
            )
            priority = min(1, 0.55 * novelty + 0.35 * min(recurrence / 5, 1) + 0.1)
            cluster = {
                "id": cluster_id,
                "modality": modality,
                "size": len(members),
                "source_groups": recurrence,
                "novelty": novelty,
                "priority": priority,
                "representative_id": representative["id"],
                "members": [point["id"] for point in members],
                "reference_purity": reference_purity,
            }
            all_clusters.append(cluster)
            queue.append(
                {
                    "id": representative["id"],
                    "cluster": cluster_id,
                    "modality": modality,
                    "priority": priority,
                    "novelty": novelty,
                    "reason": f"{len(members)} unfamiliar observations across {recurrence} source groups",
                }
            )
        unclustered = [point for point in points if point["cluster"] is None]
        for point in sorted(unclustered, key=lambda point: -point["novelty"])[:6]:
            queue.append(
                {
                    "id": point["id"],
                    "modality": modality,
                    "cluster": None,
                    "priority": 0.6 * point["novelty"],
                    "novelty": point["novelty"],
                    "reason": "Isolated unfamiliar observation",
                }
            )
        metrics.append(
            {
                "modality": modality,
                "observations": len(points),
                "clusters": len(set(labels) - {-1}),
                "unclustered": len(unclustered),
                "unclustered_share": len(unclustered) / len(points),
                "reference_label_purity": float(correct / total) if total else None,
                "scope": "Predicted unknown samples, grouped without reference labels; purity uses held-out annotations.",
            }
        )
        if modality == "audio":
            stats = subgroup_metrics(rows, classes, data["outcomes"], {p["id"]: p for p in points})
            metrics[-1]["subgroups"] = stats
            metrics[-1]["review_windows"] = len(reviews)
            metrics[-1]["mixed_flagged_top4_hits"] = sum(
                bool(set(row["labels"]).intersection(c["species"] for c in reviews[row["id"]]))
                for row in rows
                if row["kind"] == "unknown" and row["id"] in reviews
            )
    report = {
        "audio_review": reviews,
        "clusters": all_clusters,
        "points": all_points,
        "metrics": metrics,
        "queue": sorted(queue, key=lambda item: -item["priority"]),
    }
    (MODELS / "discovery.json").write_text(json.dumps(report, indent=2))
    print("Discovery:", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
