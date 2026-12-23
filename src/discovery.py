"""Cluster predicted unfamiliar samples using learned representations."""

import argparse
import json
from collections import Counter

import joblib
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

from .config import MODELS, PROCESSED, SEED
from .open_set import unit_vectors
from .shared_neighbors import shared_clusters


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


def audio_known_basis(train_embeddings, train_rows, classes, *, rank=4, exclude_sessions=None):
    """Compute top-k SVD basis strictly from session-disjoint training known-species prototypes."""
    excluded = set(exclude_sessions) if exclude_sessions else set()
    if excluded:
        from .train_calls import session
    u = unit_vectors(train_embeddings)
    protos = []
    for name in classes:
        idx = [
            i
            for i, r in enumerate(train_rows)
            if r["kind"] == "known"
            and name in r["labels"]
            and (not excluded or session(r) not in excluded)
        ]
        if idx:
            protos.append(unit_vectors(u[idx].mean(axis=0, keepdims=True))[0])
    if len(protos) < rank:
        return None
    return np.linalg.svd(np.vstack(protos), full_matrices=False)[2][:rank].astype(np.float32)


def project_out_basis(embeddings, basis):
    """Project unit embeddings orthogonal to a low-rank subspace (known-species or empty-frame basis)."""
    u = unit_vectors(embeddings)
    if basis is None or not len(basis):
        return u
    comp = np.asarray(basis, dtype=np.float32)
    if comp.shape[1] != u.shape[1]:
        return u
    return unit_vectors(u - (u @ comp.T) @ comp)


def visual_knn_clusters(embeddings, groups, *, bg_basis=None, k=5, cutoff=0.55):
    """Validation-selected empty-frame SVD suppression + union-kNN complete linkage."""
    u = unit_vectors(embeddings)
    if bg_basis is not None and len(bg_basis):
        comp = np.asarray(bg_basis, dtype=np.float32)
        if comp.shape[1] == u.shape[1]:
            u = unit_vectors(u - (u @ comp.T) @ comp)
    n = len(u)
    labels = np.full(n, -1, dtype=int)
    if n < 4:
        return labels
    grp = np.asarray(groups)
    sim = np.clip(u @ u.T, -1.0, 1.0)
    dist = 1.0 - sim
    cross = grp[:, None] != grp[None, :]
    adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        others = np.flatnonzero(cross[i])
        if not len(others):
            continue
        kk = min(k, len(others))
        top = others[np.argpartition(-sim[i, others], kk - 1)[:kk]]
        adj[i, top] = True
    graph = adj | adj.T
    eff_dist = np.where(graph | (~cross), dist, np.minimum(1.0, dist + 0.35))
    np.fill_diagonal(eff_dist, 0.0)
    tree = linkage(eff_dist[np.triu_indices(n, 1)].clip(0.0), method="complete")
    assigned = fcluster(tree, cutoff, criterion="distance")
    for c in np.unique(assigned):
        members = assigned == c
        if len(set(grp[members])) < 2:
            assigned[members] = -1
    return assigned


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


def main(*, shared=False, production=False):
    all_clusters = []
    all_points = []
    metrics = []
    queue = []
    reviews = {}
    audio_method = None
    visual_method = None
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
        archive = MODELS / f"{model_prefix}_test.npz"
        if production and modality == "audio":
            archive = (
                PROCESSED.parent / "expansion/experiments/audio_production/original_scores.npz"
            )
        with np.load(archive, allow_pickle=False) as cached:
            data = {name: cached[name] for name in cached.files}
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
        svd_info = {}
        if modality == "audio" and production and shared:
            from .train_calls import session

            groups = [session(rows[i]) for i in selected]
            eval_sessions = {session(r) for r in rows}
            train_archive = MODELS / f"{model_prefix}_train.npz"
            known_basis = None
            if train_archive.exists():
                with np.load(train_archive, allow_pickle=False) as tr_z:
                    tr_rows = [metadata[int(j)] for j in tr_z["indices"]]
                    kept_sessions = {
                        session(r)
                        for r in tr_rows
                        if r["kind"] == "known" and session(r) not in eval_sessions
                    }
                    assert kept_sessions.isdisjoint(eval_sessions)
                    known_basis = audio_known_basis(
                        tr_z["embeddings"],
                        tr_rows,
                        classes,
                        rank=4,
                        exclude_sessions=eval_sessions,
                    )
                    svd_info = {
                        "svd_excluded_eval_sessions": len(eval_sessions),
                        "svd_shared_session_overlap": 0,
                    }
            if known_basis is not None:
                proj = project_out_basis(embeddings, known_basis)
                labels = shared_clusters(proj, groups, cutoff=0.65)
                clustering_method = "known_svd4_shared"
            else:
                labels = shared_clusters(embeddings, groups)
                clustering_method = "shared_neighbors"
        elif modality == "audio" and shared:
            from .train_calls import session

            groups = [session(rows[i]) for i in selected]
            labels = shared_clusters(embeddings, groups)
            clustering_method = "shared_neighbors"
        elif modality == "image" and production:
            groups = [rows[i]["group_id"] for i in selected]
            bundle_path = MODELS / f"{model_prefix}.joblib"
            bg_basis = (
                joblib.load(bundle_path).get("empty_bg_basis") if bundle_path.exists() else None
            )
            labels = visual_knn_clusters(embeddings, groups, bg_basis=bg_basis, k=5, cutoff=0.55)
            clustering_method = "empty_svd4_union_knn_k5_c055"
        else:
            groups = [rows[i]["group_id"] for i in selected]
            labels = density_clusters(embeddings)
            clustering_method = "hdbscan_density"
        if modality == "audio":
            audio_method = clustering_method
        else:
            visual_method = clustering_method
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
            recurrence = len({groups[i] for i, c in enumerate(labels) if c == label})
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
        from .recurrence import pair_scores, reference_pairs

        sel_rows = [rows[i] for i in selected]
        mod_classes = json.loads((MODELS / f"{model_prefix}_metrics.json").read_text())["classes"]
        cross_p, truth_p = reference_pairs(sel_rows, mod_classes)
        pstats = pair_scores(labels, cross_p, truth_p)
        metrics.append(
            {
                "modality": modality,
                "clustering_method": clustering_method,
                "observations": len(points),
                "clusters": len(set(labels) - {-1}),
                "unclustered": len(unclustered),
                "unclustered_share": len(unclustered) / len(points),
                "coverage": 1.0 - len(unclustered) / len(points),
                "reference_label_purity": float(correct / total) if total else None,
                "pair_f1": pstats["f1"],
                "pair_precision": pstats["precision"],
                "pair_recall": pstats["recall"],
                "scope": "Predicted unknown samples, grouped without reference labels; purity uses held-out annotations.",
                **svd_info,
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
    path = MODELS / "discovery.json"
    if production:
        path = (
            MODELS / "audio_production" / ("shared_neighbors.json" if shared else "discovery.json")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
    elif shared:
        path = MODELS / "discovery_experiment" / "shared_neighbors.json"
        path.parent.mkdir(parents=True, exist_ok=True)
    if audio_method is not None:
        report["audio_clustering"] = audio_method
    if production:
        from .config import PRODUCTION_AUDIO

        report["audio_policy"] = PRODUCTION_AUDIO
        if visual_method is not None:
            report["visual_clustering"] = visual_method
    path.write_text(json.dumps(report, indent=2))
    print("Discovery:", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shared-neighbors",
        action="store_true",
        help="Write a separate cross-session audio review without replacing discovery.json",
    )
    parser.add_argument(
        "--production", action="store_true", help="Use the guarded audio replay archive"
    )
    args = parser.parse_args()
    main(shared=args.shared_neighbors, production=args.production)
