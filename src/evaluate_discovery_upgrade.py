"""Systematic zero-leakage evaluation of acoustic discovery upgrades."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN
from threadpoolctl import threadpool_limits

from .audio_expansion import EXPERIMENT
from .audio_transfer import bags, inputs
from .batch import offline
from .call_scan import recurring_windows, unique_recordings
from .config import DATA, MODELS, PROCESSED
from .discovery import capped_unknowns, density_clusters
from .evaluate_call_scan import background as scan_background
from .evaluate_call_scan import external as scan_external
from .evaluate_call_scan import field as scan_field
from .evaluate_call_scan import load as load_scan
from .open_set import unit_vectors
from .recurrence import cluster_scores, reference_pairs
from .shared_neighbors import shared_clusters
from .train_calls import load_inputs, session, session_splits

OUT = DATA / "expansion/experiments/discovery_upgrade/acoustic_report.json"
PERCH_SCAN_CACHE = DATA / "expansion/experiments/discovery_upgrade/scan_perch_selected.npz"


def fit_whitener(train_x: np.ndarray, *, max_dim: int = 256, reg: float = 0.15) -> dict[str, Any]:
    """Fit regularized PCA whitening strictly on training embeddings."""
    x = unit_vectors(train_x)
    mean = x.mean(axis=0, keepdims=True)
    centered = x - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(max_dim, len(s))
    var = (s[:k] ** 2) / max(1, len(x) - 1)
    scale = 1.0 / np.sqrt(var + reg)
    return {
        "mean": mean.astype(np.float32),
        "components": vt[:k].astype(np.float32),
        "scale": scale.astype(np.float32),
    }


def apply_whitener(x: np.ndarray, whitener: dict[str, Any]) -> np.ndarray:
    centered = unit_vectors(x) - whitener["mean"]
    proj = (centered @ whitener["components"].T) * whitener["scale"]
    return unit_vectors(proj)


def fit_bg_basis(noise_x: np.ndarray, size: int = 16) -> np.ndarray:
    return np.linalg.svd(unit_vectors(noise_x), full_matrices=False)[2][:size]


def apply_bg_suppress(x: np.ndarray, basis: np.ndarray, rank: int, strength: float) -> np.ndarray:
    u = unit_vectors(x)
    if rank <= 0 or strength <= 0:
        return u
    comp = basis[:rank]
    return unit_vectors(u - strength * ((u @ comp.T) @ comp))


def hdbscan_cross_session(
    embeddings: np.ndarray,
    groups: np.ndarray,
    *,
    min_cluster_size: int = 3,
    min_samples: int = 2,
    method: str = "eom",
) -> np.ndarray:
    n = len(embeddings)
    if n < max(4, min_cluster_size):
        return np.full(n, -1, dtype=int)
    labels = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=method,
    ).fit_predict(unit_vectors(embeddings))
    for k in np.unique(labels):
        if k < 0:
            continue
        members = labels == k
        if len(set(groups[members])) < 2:
            labels[members] = -1
    return labels


def cosine_knn_clusters(
    embeddings: np.ndarray,
    groups: np.ndarray,
    *,
    k: int = 5,
    cutoff: float = 0.45,
    method: str = "complete",
    mutual: bool = True,
) -> np.ndarray:
    """Cluster via cosine similarity reinforced by cross-session kNN graph."""
    n = len(embeddings)
    labels = np.full(n, -1, dtype=int)
    if n < 4:
        return labels
    u = unit_vectors(embeddings)
    sim = np.clip(u @ u.T, -1.0, 1.0)
    dist = 1.0 - sim
    cross = groups[:, None] != groups[None, :]
    # Build top-k cross-session neighbor adjacency
    adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        others = np.flatnonzero(cross[i])
        if not len(others):
            continue
        kk = min(k, len(others))
        top = others[np.argpartition(-sim[i, others], kk - 1)[:kk]]
        adj[i, top] = True
    graph = (adj & adj.T) if mutual else (adj | adj.T)
    # Penalize pairs not connected by mutual/union kNN while keeping cosine distance
    eff_dist = np.where(graph | (~cross), dist, np.minimum(1.0, dist + 0.35))
    np.fill_diagonal(eff_dist, 0.0)
    condensed = eff_dist[np.triu_indices(n, 1)].clip(0.0)
    tree = linkage(condensed, method=method)
    assigned = fcluster(tree, cutoff, criterion="distance")
    for c in np.unique(assigned):
        members = assigned == c
        if len(set(groups[members])) < 2:
            assigned[members] = -1
    return assigned


def run_clusterer(embeddings: np.ndarray, groups: np.ndarray, algo: dict[str, Any]) -> np.ndarray:
    kind = algo["kind"]
    if kind == "hdbscan_default":
        return (
            density_clusters(unit_vectors(embeddings))
            if len(embeddings) >= 5
            else np.full(len(embeddings), -1, dtype=int)
        )
    if kind == "hdbscan_tuned":
        return hdbscan_cross_session(
            embeddings,
            groups,
            min_cluster_size=algo["min_cluster_size"],
            min_samples=algo["min_samples"],
            method=algo["method"],
        )
    if kind == "shared_neighbors":
        return shared_clusters(
            embeddings,
            groups,
            neighbors=algo["neighbors"],
            weight=algo["weight"],
            method=algo["method"],
            cutoff=algo["cutoff"],
            session_votes=algo.get("session_votes", False),
        )
    if kind == "cosine_knn":
        return cosine_knn_clusters(
            embeddings,
            groups,
            k=algo["k"],
            cutoff=algo["cutoff"],
            method=algo["method"],
            mutual=algo["mutual"],
        )
    raise ValueError(f"Unknown clusterer kind: {kind}")


def score_cohort(
    labels: np.ndarray,
    rows: list[dict[str, Any]],
    classes: list[str],
    *,
    active: np.ndarray | None = None,
    has_unlabeled_controls: bool = False,
) -> dict[str, Any]:
    """Always report purity, pair F1, precision, recall, clusters, AND coverage together."""
    if active is None:
        active = np.ones(len(rows), dtype=bool)
    full = np.full(len(rows), -1, dtype=int)
    full[active] = labels
    cross, truth = reference_pairs(rows, classes)
    stats = cluster_scores(full, rows, classes, cross, truth)
    active_labels = labels
    n_active = len(active_labels)
    clustered_active = int((active_labels >= 0).sum())
    coverage = float(clustered_active / n_active) if n_active else 0.0
    unclustered_share = 1.0 - coverage

    out: dict[str, Any] = {
        "observations": len(rows),
        "active": int(n_active),
        "clusters": int(stats["clusters"]),
        "clustered": clustered_active,
        "unclustered": int(n_active - clustered_active),
        "coverage": round(coverage, 4),
        "unclustered_share": round(unclustered_share, 4),
        "purity": None
        if has_unlabeled_controls or stats["reference_label_purity"] is None
        else round(float(stats["reference_label_purity"]), 4),
        "pair_precision": None
        if stats["pairs"]["precision"] is None
        else round(float(stats["pairs"]["precision"]), 4),
        "pair_recall": None
        if stats["pairs"]["recall"] is None
        else round(float(stats["pairs"]["recall"]), 4),
        "pair_f1": None if stats["pairs"]["f1"] is None else round(float(stats["pairs"]["f1"]), 4),
        "pairs_correct": int(stats["pairs"]["correct"]),
        "pairs_proposed": int(stats["pairs"]["proposed"]),
        "pairs_possible": int(stats["pairs"]["possible"]),
    }

    # Add subgroup pure_unknown / mixed purity & coverage when known vocabulary is present
    if classes:
        vocab = set(classes)
        for mixed in (True, False):
            sub_idx = [
                i
                for i, r in enumerate(rows)
                if r["kind"] == "unknown" and bool(vocab.intersection(r["labels"])) == mixed
            ]
            sub_labels = [full[i] for i in sub_idx]
            sub_cl = Counter(c for c in sub_labels if c >= 0)
            counts = [
                Counter(
                    n for i in sub_idx if full[i] == c for n in rows[i]["labels"] if n not in vocab
                )
                for c in sub_cl
            ]
            tot = sum(sum(c.values()) for c in counts)
            key = "mixed" if mixed else "pure_unknown"
            out[f"{key}_obs"] = len(sub_idx)
            out[f"{key}_coverage"] = (
                round(sum(sub_cl.values()) / len(sub_idx), 4) if sub_idx else None
            )
            out[f"{key}_purity"] = (
                round(sum(max(c.values(), default=0) for c in counts) / tot, 4) if tot else None
            )
    return out


def _load_perch_scan_selected(classes: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Compute or load cached Perch 2.0 vectors ONLY for BirdNET-selected call_scan windows."""
    if PERCH_SCAN_CACHE.exists():
        z = np.load(PERCH_SCAN_CACHE, allow_pickle=False)
        out = {}
        for name in ("field", "controls", "birds"):
            ids = list(z[f"{name}_ids"])
            vecs = z[f"{name}_vecs"]
            out[name] = {str(k): vecs[i] for i, k in enumerate(ids)}
        return out

    from .perch import PerchEncoder

    meta_rows, _ = load_inputs()
    encoder = PerchEncoder(classes)
    payload: dict[str, Any] = {}
    out: dict[str, dict[str, np.ndarray]] = {}

    for name, gen in (
        ("field", scan_field()),
        ("controls", scan_background(meta_rows)),
        ("birds", scan_external()),
    ):
        tracks, _ = load_scan(name)
        tracks, _ = unique_recordings(tracks)
        chosen = recurring_windows(tracks)
        # Also include field_controls selection so every needed window is covered!
        track_by_id = {t.id: t for t in tracks}
        needed_windows = {t.id: chosen.get(t.id, 0) for t in tracks}
        ids_list = []
        clips_list = []
        for key, group, label, wave in gen:
            if key not in track_by_id:
                continue
            w_idx = needed_windows[key]
            start = w_idx * 4 * 32000
            clip = wave[start : start + 128000]
            clip = np.pad(clip, (0, max(0, 128000 - len(clip)))).astype(np.float32)
            ids_list.append(key)
            clips_list.append(clip)
        vecs_parts = []
        for i in range(0, len(clips_list), 16):
            batch = clips_list[i : i + 16]
            emb = np.asarray(encoder.encode(batch)[1], dtype=np.float32)
            vecs_parts.append(unit_vectors(emb))
        vecs = np.concatenate(vecs_parts, axis=0)
        payload[f"{name}_ids"] = np.array(ids_list)
        payload[f"{name}_vecs"] = vecs
        out[name] = {ids_list[i]: vecs[i] for i in range(len(ids_list))}
        print(f"Encoded Perch selected windows for {name}: {len(ids_list)}", flush=True)

    PERCH_SCAN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PERCH_SCAN_CACHE, **payload)
    return out


def main():
    metadata = [
        json.loads(line) for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    _, classes = load_inputs()

    # Load cached Perch 2.0 embeddings for original & expansion manifests
    p_orig = np.load(DATA / "expansion/experiments/perch/original.npz", allow_pickle=False)
    p_orig_map = {str(k): i for i, k in enumerate(p_orig["ids"])}
    p_orig_emb = p_orig["embeddings"]

    p_exp = np.load(DATA / "expansion/experiments/perch/expansion.npz", allow_pickle=False)
    p_exp_map = {str(k): i for i, k in enumerate(p_exp["ids"])}
    p_exp_emb = p_exp["embeddings"]

    def get_perch_orig(rows: list[dict[str, Any]]) -> np.ndarray:
        idx = [p_orig_map[r["id"]] for r in rows]
        return unit_vectors(p_orig_emb[idx])

    # 1. Build DISJOINT dev / validation datasets (ZERO test leakage!)
    roles = session_splits(metadata)
    records = [json.loads(l) for l in (EXPERIMENT / "manifest.jsonl").read_text().splitlines()]
    extra = inputs(records, classes, EXPERIMENT / "features.npz")
    focal = extra.subset(
        [i for i, r in enumerate(records) if r["split"] == "train" and r["kind"] == "weak"]
    )
    picks = [indices[int(focal.prior[indices].max(1).argmax())] for indices in bags(focal.rows)]
    focal_rows = [dict(r, group_id=r["group"], kind="unknown") for r in focal.subset(picks).rows]
    focal_bn = unit_vectors(focal.x[picks])
    focal_pr = unit_vectors(p_exp_emb[[p_exp_map[r["id"]] for r in focal_rows]])

    with np.load(MODELS / "birdnet_train.npz") as saved:
        train_rows = [metadata[int(i)] for i in saved["indices"]]
        eligible = roles[saved["indices"]] == "train"
        noise_picks, seen = [], set()
        for i in saved["noise"].argsort(kind="stable"):
            row = train_rows[i]
            if row["kind"] == "noise" and eligible[i] and row["group_id"] not in seen:
                noise_picks.append(i)
                seen.add(row["group_id"])
            if len(noise_picks) == 60:
                break
        noise_rows = [train_rows[i] for i in noise_picks]
        noise_bn = unit_vectors(saved["embeddings"][noise_picks])
        noise_pr = get_perch_orig(noise_rows)

        # Also collect broader disjoint training embeddings for fitting PCA whitening
        train_all_bn = unit_vectors(saved["embeddings"][eligible])
        train_all_pr = get_perch_orig([train_rows[i] for i in np.flatnonzero(eligible)])

    with np.load(MODELS / "birdnet_validation.npz") as saved:
        val_all = [metadata[int(i)] for i in saved["indices"]]
        take_v = capped_unknowns(val_all, saved["outcomes"], saved["novelty"])
        val_rows = [val_all[i] for i in take_v]
        val_bn = unit_vectors(saved["embeddings"][take_v])
        val_pr = get_perch_orig(val_rows)

    # Fit unsupervised transforms STRICTLY on training data!
    whiten_pool_bn = np.vstack([train_all_bn, focal_bn])
    whiten_pool_pr = np.vstack([train_all_pr, focal_pr])
    whiten_pool_hyb = unit_vectors(np.hstack([whiten_pool_bn, whiten_pool_pr]))

    whiteners = {
        "birdnet": fit_whitener(whiten_pool_bn, max_dim=256, reg=0.15),
        "perch": fit_whitener(whiten_pool_pr, max_dim=256, reg=0.15),
        "hybrid": fit_whitener(whiten_pool_hyb, max_dim=256, reg=0.15),
    }
    bg_bases = {
        "birdnet": fit_bg_basis(noise_bn, 16),
        "perch": fit_bg_basis(noise_pr, 16),
        "hybrid": fit_bg_basis(unit_vectors(np.hstack([noise_bn, noise_pr])), 16),
    }

    def build_reps(bn: np.ndarray, pr: np.ndarray) -> dict[str, np.ndarray]:
        u_bn = unit_vectors(bn)
        u_pr = unit_vectors(pr)
        u_hyb = unit_vectors(np.hstack([u_bn, u_pr]))
        return {
            "birdnet": u_bn,
            "perch": u_pr,
            "hybrid": u_hyb,
            "birdnet_whiten": apply_whitener(u_bn, whiteners["birdnet"]),
            "perch_whiten": apply_whitener(u_pr, whiteners["perch"]),
            "hybrid_whiten": apply_whitener(u_hyb, whiteners["hybrid"]),
            "birdnet_bg8": apply_bg_suppress(u_bn, bg_bases["birdnet"], 8, 0.75),
            "perch_bg8": apply_bg_suppress(u_pr, bg_bases["perch"], 8, 0.75),
            "hybrid_bg8": apply_bg_suppress(u_hyb, bg_bases["hybrid"], 8, 0.75),
            "birdnet_bg16": apply_bg_suppress(u_bn, bg_bases["birdnet"], 16, 1.0),
            "perch_bg16": apply_bg_suppress(u_pr, bg_bases["perch"], 16, 1.0),
            "hybrid_bg16": apply_bg_suppress(u_hyb, bg_bases["hybrid"], 16, 1.0),
        }

    # Build dev/validation tuples
    dev_sets = [
        ("focal_train", focal_rows, build_reps(focal_bn, focal_pr), [], False),
        (
            "noise_train",
            focal_rows + noise_rows,
            build_reps(np.vstack([focal_bn, noise_bn]), np.vstack([focal_pr, noise_pr])),
            [],
            True,
        ),
        ("validation", val_rows, build_reps(val_bn, val_pr), classes, False),
    ]

    # Candidate clustering algorithms (all zero-leakage)
    algos: list[tuple[str, dict[str, Any]]] = [
        ("hdbscan_default", {"kind": "hdbscan_default"}),
        (
            "hdbscan_m3_s2_eom",
            {"kind": "hdbscan_tuned", "min_cluster_size": 3, "min_samples": 2, "method": "eom"},
        ),
        (
            "hdbscan_m3_s2_leaf",
            {"kind": "hdbscan_tuned", "min_cluster_size": 3, "min_samples": 2, "method": "leaf"},
        ),
        (
            "hdbscan_m4_s2_leaf",
            {"kind": "hdbscan_tuned", "min_cluster_size": 4, "min_samples": 2, "method": "leaf"},
        ),
        (
            "shared_default",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.5,
            },
        ),
        (
            "shared_k3_c045",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.45,
            },
        ),
        (
            "shared_k3_c055",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.55,
            },
        ),
        (
            "shared_k4_c050",
            {
                "kind": "shared_neighbors",
                "neighbors": 4,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.50,
            },
        ),
        (
            "shared_k3_w025_c045",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.25,
                "method": "complete",
                "cutoff": 0.45,
            },
        ),
        (
            "knn_mutual_k5_c045",
            {"kind": "cosine_knn", "k": 5, "cutoff": 0.45, "method": "complete", "mutual": True},
        ),
        (
            "knn_mutual_k5_c055",
            {"kind": "cosine_knn", "k": 5, "cutoff": 0.55, "method": "complete", "mutual": True},
        ),
        (
            "knn_mutual_k8_c050",
            {"kind": "cosine_knn", "k": 8, "cutoff": 0.50, "method": "complete", "mutual": True},
        ),
        (
            "knn_union_k5_c045",
            {"kind": "cosine_knn", "k": 5, "cutoff": 0.45, "method": "complete", "mutual": False},
        ),
    ]

    # Select strictly on dev/validation!
    dev_trials = []
    for rep_name in dev_sets[0][2]:
        for algo_name, algo_cfg in algos:
            per_dev = {}
            for dname, drows, dreps, dcls, dctrl in dev_sets:
                groups = np.asarray([session(r) for r in drows])
                labels = run_clusterer(dreps[rep_name], groups, algo_cfg)
                per_dev[dname] = score_cohort(labels, drows, dcls, has_unlabeled_controls=dctrl)
            f1_focal = per_dev["focal_train"]["pair_f1"] or 0.0
            f1_noise = per_dev["noise_train"]["pair_f1"] or 0.0
            f1_val = per_dev["validation"]["pair_f1"] or 0.0
            val_cov = per_dev["validation"]["coverage"]
            # Weighted dev+val objective (matching evaluate_neighbors 1:1:2), penalizing collapsed coverage (< 0.40)
            obj = (f1_focal + f1_noise + 2.0 * f1_val) / 4.0
            eligible_cov = val_cov >= 0.40
            dev_trials.append(
                {
                    "rep": rep_name,
                    "algo": algo_name,
                    "algo_cfg": algo_cfg,
                    "objective": round(obj, 4),
                    "eligible_cov": eligible_cov,
                    "dev_scores": per_dev,
                }
            )

    eligible_trials = [t for t in dev_trials if t["eligible_cov"]]
    best_overall = max(eligible_trials, key=lambda t: t["objective"])
    best_birdnet_only = max(
        [t for t in eligible_trials if t["rep"].startswith("birdnet")],
        key=lambda t: t["objective"],
    )
    best_perch_only = max(
        [t for t in eligible_trials if t["rep"].startswith("perch")],
        key=lambda t: t["objective"],
    )
    best_hybrid = max(
        [t for t in eligible_trials if t["rep"].startswith("hybrid")],
        key=lambda t: t["objective"],
    )

    print("=== DEV/VAL SELECTION WINNERS ===")
    for tag, t in (
        ("best_overall", best_overall),
        ("best_birdnet_only", best_birdnet_only),
        ("best_perch_only", best_perch_only),
        ("best_hybrid", best_hybrid),
    ):
        v = t["dev_scores"]["validation"]
        print(
            f"  {tag:18s}: {t['rep']:15s} + {t['algo']:20s} | obj={t['objective']:.4f} | "
            f"focal_F1={t['dev_scores']['focal_train']['pair_f1']} noise_F1={t['dev_scores']['noise_train']['pair_f1']} "
            f"val_F1={v['pair_f1']} val_pur={v['purity']} val_cov={v['coverage']} val_cl={v['clusters']}"
        )

    # 2. Build HELD-OUT EVALUATION COHORTS (ZERO leakage!)
    eval_cohorts: dict[
        str, tuple[list[dict[str, Any]], dict[str, np.ndarray], list[str], np.ndarray | None, bool]
    ] = {}

    # 2a. Production clean_hybrid test alerts (95 alerts)
    with np.load(
        DATA / "expansion/experiments/audio_production/original_scores.npz", allow_pickle=False
    ) as prod:
        p_all = [metadata[int(i)] for i in prod["indices"]]
        take_p = capped_unknowns(p_all, prod["outcomes"], prod["novelty"])
        p_rows = [p_all[i] for i in take_p]
        p_bn = unit_vectors(prod["embeddings"][take_p])
        p_pr = get_perch_orig(p_rows)
        eval_cohorts["clean_hybrid_test"] = (p_rows, build_reps(p_bn, p_pr), classes, None, False)

    # 2b. Legacy birdnet_test alerts (94 alerts)
    with np.load(MODELS / "birdnet_test.npz", allow_pickle=False) as leg:
        l_all = [metadata[int(i)] for i in leg["indices"]]
        take_l = capped_unknowns(l_all, leg["outcomes"], leg["novelty"])
        l_rows = [l_all[i] for i in take_l]
        l_bn = unit_vectors(leg["embeddings"][take_l])
        l_pr = get_perch_orig(l_rows)
        eval_cohorts["legacy_birdnet_test"] = (l_rows, build_reps(l_bn, l_pr), classes, None, False)

    # 2c. External call_scan cohorts (field frogs, field frogs + controls, external birds)
    perch_scan = _load_perch_scan_selected(classes)
    for cname, parts, has_ctrl in (
        ("field_frogs", ("field",), False),
        ("field_frogs_controls", ("field", "controls"), True),
        ("external_birds", ("birds",), False),
    ):
        tracks, labels_map, pr_map = [], {}, {}
        for part in parts:
            t_list, l_map = load_scan(part)
            tracks.extend(t_list)
            labels_map.update(l_map)
            pr_map.update(perch_scan[part])
        tracks, _ = unique_recordings(tracks)
        chosen = recurring_windows(tracks)
        active = np.array([t.id in chosen for t in tracks], dtype=bool)
        rows_c = [
            {
                "id": t.id,
                "source": "scan",
                "group_id": t.group,
                "kind": "unknown" if labels_map[t.id] else "noise",
                "labels": [labels_map[t.id]] if labels_map[t.id] else [],
            }
            for t in tracks
        ]
        bn_c = np.stack([t.vectors[chosen.get(t.id, 0)] for t in tracks])
        pr_c = np.stack([pr_map[t.id] for t in tracks])
        eval_cohorts[cname] = (rows_c, build_reps(bn_c, pr_c), [], active, has_ctrl)

    # Evaluate baselines + dev-selected winners cleanly on ALL held-out cohorts
    shortlist = [
        ("baseline_birdnet_hdbscan", "birdnet", {"kind": "hdbscan_default"}),
        (
            "baseline_birdnet_shared",
            "birdnet",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.5,
            },
        ),
        ("perch_hdbscan", "perch", {"kind": "hdbscan_default"}),
        (
            "perch_shared",
            "perch",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.5,
            },
        ),
        ("hybrid_hdbscan", "hybrid", {"kind": "hdbscan_default"}),
        (
            "hybrid_shared",
            "hybrid",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.5,
            },
        ),
        ("dev_best_birdnet", best_birdnet_only["rep"], best_birdnet_only["algo_cfg"]),
        ("dev_best_perch", best_perch_only["rep"], best_perch_only["algo_cfg"]),
        ("dev_best_hybrid", best_hybrid["rep"], best_hybrid["algo_cfg"]),
        ("dev_best_overall", best_overall["rep"], best_overall["algo_cfg"]),
    ]

    results: dict[str, Any] = {}
    for cname, (rows_c, reps_c, cls_c, active_c, has_ctrl) in eval_cohorts.items():
        results[cname] = {}
        groups_all = np.asarray([session(r) for r in rows_c])
        act = active_c if active_c is not None else np.ones(len(rows_c), dtype=bool)
        for label_name, rep_name, algo_cfg in shortlist:
            x_act = reps_c[rep_name][act]
            assigned = run_clusterer(x_act, groups_all[act], algo_cfg)
            results[cname][label_name] = {
                "rep": rep_name,
                "algo": algo_cfg,
                **score_cohort(
                    assigned,
                    rows_c,
                    cls_c,
                    active=act,
                    has_unlabeled_controls=has_ctrl,
                ),
            }

    print("\n=== HELD-OUT ACOUSTIC DISCOVERY RESULTS ===")
    for cname, methods in results.items():
        print(f"\n--- {cname} ---")
        for mname, s in methods.items():
            pu = (
                f"pure_pur={s.get('pure_unknown_purity')} pure_cov={s.get('pure_unknown_coverage')}"
                if "pure_unknown_purity" in s
                else ""
            )
            print(
                f"  {mname:25s} ({s['rep']:14s}): F1={s['pair_f1']!s:6s} "
                f"P={s['pair_precision']!s:6s} R={s['pair_recall']!s:6s} "
                f"pur={s['purity']!s:6s} cl={s['clusters']:2d} cov={s['coverage']:.3f} "
                f"unc={s['unclustered_share']:.3f} {pu}"
            )

    report = {
        "scope": (
            "Acoustic discovery representation & clustering comparison. All transforms "
            "(PCA whitening, background SVD) and clustering policies selected strictly on "
            "disjoint training/validation folds (focal_train, noise_train, validation) and "
            "evaluated frozen on held-out test and independent field cohorts."
        ),
        "dev_selection": {
            "best_overall": best_overall,
            "best_birdnet_only": best_birdnet_only,
            "best_perch_only": best_perch_only,
            "best_hybrid": best_hybrid,
            "top_10_trials": sorted(eligible_trials, key=lambda t: -t["objective"])[:10],
        },
        "heldout_results": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print("\nWrote:", OUT, flush=True)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
