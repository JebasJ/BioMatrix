"""Systematic zero-leakage evaluation of visual discovery upgrades on fixed alerts."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from .batch import offline
from .config import DATA, MODELS, PROCESSED
from .discovery import capped_unknowns
from .evaluate_discovery_upgrade import (
    apply_bg_suppress,
    apply_whitener,
    fit_bg_basis,
    fit_whitener,
    run_clusterer,
    score_cohort,
)
from .open_set import unit_vectors

VISION_DIR = DATA / "expansion/experiments/vision_upgrade"
OUT = DATA / "expansion/experiments/discovery_upgrade/visual_report.json"


def _selected_indices(
    rows: list[dict[str, Any]], split: str
) -> tuple[list[dict[str, Any]], np.ndarray]:
    with np.load(MODELS / f"dino_{split}.npz", allow_pickle=False) as cache:
        subset_idx = cache["indices"]
        subset_rows = [rows[int(i)] for i in subset_idx]
        if any(r["split"] != split for r in subset_rows):
            raise ValueError(f"Unexpected split in dino_{split}.npz")
        take = capped_unknowns(subset_rows, cache["outcomes"], cache["novelty"])
        global_idx = subset_idx[take]
    return [rows[int(i)] for i in global_idx], global_idx


def _empty_train_site_indices(rows: list[dict[str, Any]]) -> np.ndarray:
    """One empty WCS frame per disjoint training camera site (matches discovery_background)."""
    by_site: dict[str, int] = {}
    for i, r in sorted(enumerate(rows), key=lambda pair: pair[1]["id"]):
        if r["split"] == "train" and r["kind"] == "noise" and r["source"] == "WCS Camera Traps":
            by_site.setdefault(r["group_id"], i)
    held_sites = {r["group_id"] for r in rows if r["split"] != "train"}
    if not by_site or held_sites.intersection(by_site):
        raise ValueError("Training empty sites must be disjoint from held-out splits")
    return np.array(list(by_site.values()), dtype=int)


def _empty_pair_count(labels: np.ndarray, rows: list[dict[str, Any]]) -> int:
    groups = np.asarray([r["group_id"] for r in rows])
    cross = groups[:, None] != groups[None, :]
    proposed = np.triu(cross & (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0), 1)
    is_noise = np.array([r["kind"] == "noise" for r in rows], dtype=bool)
    return int((proposed & (is_noise[:, None] | is_noise[None, :])).sum())


def main():
    rows = [json.loads(l) for l in (PROCESSED / "dino_index.jsonl").read_text().splitlines()]
    classes = json.loads((MODELS / "dino_metrics.json").read_text())["classes"]
    ids_expected = [r["id"] for r in rows]

    z_small = np.load(VISION_DIR / "emb_dinov2_small.npz", allow_pickle=False)
    z_large = np.load(VISION_DIR / "emb_dinov2_large_reg4.npz", allow_pickle=False)
    z_bc2 = np.load(VISION_DIR / "emb_bioclip2.npz", allow_pickle=False)
    for tag, z in (("small", z_small), ("large", z_large), ("bc2", z_bc2)):
        if list(z["ids"]) != ids_expected:
            raise ValueError(f"ID misalignment in {tag}")

    val_rows, val_idx = _selected_indices(rows, "validation")
    test_rows, test_idx = _selected_indices(rows, "test")
    train_idx = np.array([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=int)
    empty_site_idx = _empty_train_site_indices(rows)

    print(
        f"Visual discovery alerts: val={len(val_rows)}, test={len(test_rows)}, "
        f"train_empty_sites={len(empty_site_idx)}",
        flush=True,
    )

    # Raw representations across all 1877 rows
    raw_reps = {
        "dinov2_small_full": unit_vectors(z_small["full"]),
        "dinov2_small_frcnn": unit_vectors(z_small["frcnn_crop"]),
        "dinov2_small_md": unit_vectors(z_small["md_crop"]),
        "dinov2_large_full": unit_vectors(z_large["full"]),
        "dinov2_large_md": unit_vectors(z_large["md_crop"]),
        "dinov2_large_fused": unit_vectors(
            np.hstack([unit_vectors(z_large["full"]), unit_vectors(z_large["md_crop"])])
        ),
        "bioclip2_full": unit_vectors(z_bc2["full"]),
        "bioclip2_md": unit_vectors(z_bc2["md_crop"]),
        "bioclip2_fused": unit_vectors(
            np.hstack([unit_vectors(z_bc2["full"]), unit_vectors(z_bc2["md_crop"])])
        ),
        "hybrid_md": unit_vectors(
            np.hstack([unit_vectors(z_bc2["md_crop"]), unit_vectors(z_large["md_crop"])])
        ),
        "hybrid_fused": unit_vectors(
            np.hstack(
                [
                    unit_vectors(z_bc2["md_crop"]),
                    unit_vectors(z_large["md_crop"]),
                    unit_vectors(z_bc2["full"]),
                ]
            )
        ),
    }

    # Add empty-frame SVD suppression (rank 4, fitted ONLY on disjoint training empty sites)
    # and regularized PCA whitening (fitted ONLY on training images) for key backbones
    all_reps: dict[str, np.ndarray] = dict(raw_reps)
    for base_name in (
        "dinov2_small_full",
        "dinov2_small_md",
        "dinov2_large_md",
        "bioclip2_full",
        "bioclip2_md",
        "bioclip2_fused",
        "hybrid_md",
        "hybrid_fused",
    ):
        x = raw_reps[base_name]
        basis = fit_bg_basis(x[empty_site_idx], size=8)
        all_reps[f"{base_name}_bg4"] = apply_bg_suppress(x, basis, 4, 1.0)
        wh = fit_whitener(x[train_idx], max_dim=256, reg=0.15)
        all_reps[f"{base_name}_whiten"] = apply_whitener(x, wh)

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
            "shared_k2_c045",
            {
                "kind": "shared_neighbors",
                "neighbors": 2,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.45,
            },
        ),
        (
            "shared_k2_c050",
            {
                "kind": "shared_neighbors",
                "neighbors": 2,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.50,
            },
        ),
        (
            "shared_k2_c055",
            {
                "kind": "shared_neighbors",
                "neighbors": 2,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.55,
            },
        ),
        (
            "shared_default",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.50,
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
            "shared_k3_c060",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.60,
            },
        ),
        (
            "shared_k3_avg_c050",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "average",
                "cutoff": 0.50,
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
            "knn_union_k5_c045",
            {"kind": "cosine_knn", "k": 5, "cutoff": 0.45, "method": "complete", "mutual": False},
        ),
        (
            "knn_union_k5_c055",
            {"kind": "cosine_knn", "k": 5, "cutoff": 0.55, "method": "complete", "mutual": False},
        ),
    ]

    val_groups = np.asarray([r["group_id"] for r in val_rows])
    test_groups = np.asarray([r["group_id"] for r in test_rows])

    val_trials = []
    for rep_name, x_all in all_reps.items():
        x_val = x_all[val_idx]
        for algo_name, algo_cfg in algos:
            labels_val = run_clusterer(x_val, val_groups, algo_cfg)
            sc = score_cohort(labels_val, val_rows, classes)
            sc["empty_pairs"] = _empty_pair_count(labels_val, val_rows)
            val_trials.append(
                {
                    "rep": rep_name,
                    "algo": algo_name,
                    "algo_cfg": algo_cfg,
                    "val": sc,
                    # Prevent gaming purity by collapsing coverage!
                    "eligible": sc["coverage"] >= 0.40 and (sc["pair_f1"] or 0.0) > 0,
                }
            )

    eligible = [t for t in val_trials if t["eligible"]]
    # Select strictly on validation pair_f1 (breaking ties by purity, then coverage)
    best_overall = max(
        eligible,
        key=lambda t: (t["val"]["pair_f1"] or 0.0, t["val"]["purity"] or 0.0, t["val"]["coverage"]),
    )
    best_by_family = {}
    for fam, prefix in (
        ("dinov2_small", "dinov2_small"),
        ("dinov2_large", "dinov2_large"),
        ("bioclip2", "bioclip2"),
        ("hybrid", "hybrid"),
    ):
        cand = [t for t in eligible if t["rep"].startswith(prefix)]
        if cand:
            best_by_family[fam] = max(
                cand,
                key=lambda t: (
                    t["val"]["pair_f1"] or 0.0,
                    t["val"]["purity"] or 0.0,
                    t["val"]["coverage"],
                ),
            )

    print("=== VALIDATION SELECTION WINNERS (VISUAL DISCOVERY) ===")
    for tag, t in [("best_overall", best_overall), *best_by_family.items()]:
        v = t["val"]
        print(
            f"  {tag:14s}: {t['rep']:22s} + {t['algo']:18s} | "
            f"val_F1={v['pair_f1']} val_pur={v['purity']} cl={v['clusters']} "
            f"cov={v['coverage']:.3f} empty_pairs={v['empty_pairs']}"
        )

    # Evaluate frozen baselines + validation-selected winners on held-out TEST (81 alerts)
    shortlist = [
        ("baseline_dino_s_full_hdbscan", "dinov2_small_full", {"kind": "hdbscan_default"}),
        (
            "dino_s_full_shared",
            "dinov2_small_full",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.50,
            },
        ),
        ("dino_s_md_hdbscan", "dinov2_small_md", {"kind": "hdbscan_default"}),
        ("dino_l_md_hdbscan", "dinov2_large_md", {"kind": "hdbscan_default"}),
        (
            "dino_l_md_shared",
            "dinov2_large_md",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.50,
            },
        ),
        ("bioclip2_full_hdbscan", "bioclip2_full", {"kind": "hdbscan_default"}),
        ("bioclip2_md_hdbscan", "bioclip2_md", {"kind": "hdbscan_default"}),
        (
            "bioclip2_md_shared",
            "bioclip2_md",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.50,
            },
        ),
        ("hybrid_md_hdbscan", "hybrid_md", {"kind": "hdbscan_default"}),
        (
            "hybrid_md_shared",
            "hybrid_md",
            {
                "kind": "shared_neighbors",
                "neighbors": 3,
                "weight": 0.5,
                "method": "complete",
                "cutoff": 0.50,
            },
        ),
        (
            "val_best_dino_s",
            best_by_family["dinov2_small"]["rep"],
            best_by_family["dinov2_small"]["algo_cfg"],
        ),
        (
            "val_best_dino_l",
            best_by_family["dinov2_large"]["rep"],
            best_by_family["dinov2_large"]["algo_cfg"],
        ),
        (
            "val_best_bioclip2",
            best_by_family["bioclip2"]["rep"],
            best_by_family["bioclip2"]["algo_cfg"],
        ),
        ("val_best_hybrid", best_by_family["hybrid"]["rep"], best_by_family["hybrid"]["algo_cfg"]),
        ("val_best_overall", best_overall["rep"], best_overall["algo_cfg"]),
    ]

    test_results = {}
    val_results = {}
    for label_name, rep_name, algo_cfg in shortlist:
        lv = run_clusterer(all_reps[rep_name][val_idx], val_groups, algo_cfg)
        sv = score_cohort(lv, val_rows, classes)
        sv["empty_pairs"] = _empty_pair_count(lv, val_rows)
        val_results[label_name] = {"rep": rep_name, "algo": algo_cfg, **sv}

        lt = run_clusterer(all_reps[rep_name][test_idx], test_groups, algo_cfg)
        st = score_cohort(lt, test_rows, classes)
        st["empty_pairs"] = _empty_pair_count(lt, test_rows)
        test_results[label_name] = {"rep": rep_name, "algo": algo_cfg, **st}

    print("\n=== HELD-OUT VISUAL DISCOVERY RESULTS (TEST, 81 ALERTS) ===")
    for mname, s in test_results.items():
        print(
            f"  {mname:28s} ({s['rep']:22s}): F1={s['pair_f1']!s:6s} "
            f"P={s['pair_precision']!s:6s} R={s['pair_recall']!s:6s} "
            f"pur={s['purity']!s:6s} cl={s['clusters']:2d} cov={s['coverage']:.3f} "
            f"unc={s['unclustered_share']:.3f} empty_p={s['empty_pairs']}"
        )

    report = {
        "scope": (
            "Visual discovery comparison on fixed validation & held-out test (81) unfamiliar alerts. "
            "All unsupervised transforms (empty-frame SVD, PCA whitening) fitted on training only; "
            "all clustering settings selected strictly on validation (coverage >= 0.40) and evaluated frozen on test."
        ),
        "val_selection": {
            "best_overall": best_overall,
            "best_by_family": best_by_family,
            "top_10_val": sorted(
                eligible,
                key=lambda t: (t["val"]["pair_f1"] or 0.0, t["val"]["purity"] or 0.0),
                reverse=True,
            )[:10],
        },
        "validation_results": val_results,
        "test_results": test_results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print("\nWrote:", OUT, flush=True)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
