"""Evaluate multi-view overlap candidate scoring and known-SVD4 acoustic discovery across all cohorts."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import collect_discovery_check as disc_check
from scripts import collect_wabad as wabad

from .audio_rank import load_references
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .clean_pipeline import (
    CLEAN_HYBRID_BN,
    augment_overlap_candidates,
    clean_hybrid_decisions,
)
from .config import DATA, MODELS, PROCESSED, ROOT, SEED
from .discovery import audio_known_basis, capped_unknowns
from .evaluate import clip as eval_clip
from .evaluate import split_evidence, unique_groups
from .evaluate_clean_pipeline import ALIGN_DIR, encode_bn, load_row_clips
from .features import decode_audio
from .field_audio import minute, timed_references, valid
from .open_set import unit_vectors
from .perch import PerchEncoder
from .recurrence import pair_scores, reference_pairs
from .shared_neighbors import shared_clusters
from .train_calls import load_inputs, session

OVERLAP_DIR = DATA / "expansion/datasets/overlap_audio"
OUT_DIR = DATA / "expansion/experiments/audio_overlap_upgrade"


def encode_multiview_bn(
    clips: list[np.ndarray], bn_enc: BirdnetEncoder
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (p2, p5_prod, p5_unrestricted_diag) mapped BirdNET probabilities.

    - p2: 2-view 3s baseline prior.
    - p5_prod: exact production lead- and margin-capped augment_overlap_candidates(p2, sub3).
    - p5_unrestricted_diag: unrestricted 5-view max (diagnostic-only, NOT used in production).
    """
    arr = np.stack([np.asarray(c, dtype=np.float32) for c in clips])
    n, w = len(arr), 96000
    if arr.shape[1] < 128000:
        arr = np.pad(arr, ((0, 0), (0, 128000 - arr.shape[1])))
    fade = np.ones(64000, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1600, dtype=np.float32) / 1600.0))
    fade[:1600] = ramp
    fade[-1600:] = ramp[::-1]
    z = np.zeros((n, 16000), dtype=np.float32)
    views = [
        arr[:, :w],
        arr[:, -w:],
        np.concatenate([z, arr[:, :64000] * fade, z], axis=1),
        np.concatenate([z, arr[:, 32000:96000] * fade, z], axis=1),
        np.concatenate([z, arr[:, 64000:128000] * fade, z], axis=1),
    ]
    idx = np.asarray(bn_enc.indices)
    sc_v = []
    with torch.jit.optimized_execution(False), torch.inference_mode():
        for v in views:
            chunks = []
            for j in range(0, n, 32):
                sc, _ = bn_enc.model(torch.from_numpy(v[j : j + 32]).to(bn_enc.device))
                chunks.append(sc.cpu().numpy())
            sc_v.append(np.concatenate(chunks))
    p2 = np.zeros((n, len(bn_enc.indices)), dtype=np.float32)
    p2[:, bn_enc.matched] = np.maximum(sc_v[0], sc_v[1])[:, idx[bn_enc.matched]]
    sub3 = np.zeros((n, len(bn_enc.indices)), dtype=np.float32)
    sub3[:, bn_enc.matched] = np.maximum.reduce(sc_v[2:])[:, idx[bn_enc.matched]]
    p5_prod = augment_overlap_candidates(p2, sub3)
    p5_unrestricted_diag = np.maximum(p2, sub3).astype(np.float32)
    return p2, p5_prod, p5_unrestricted_diag


def _overlap_metrics(
    probs: np.ndarray,
    targets: list[set[str]],
    classes: list[str],
    *,
    min_thr: float = 0.025,
    topk: int = 5,
) -> dict[str, Any]:
    recs, all_found, top1, fps = [], [], [], []
    for rp, tset in zip(probs, targets, strict=True):
        order = np.argsort(-rp, kind="stable")[:topk]
        cands = {classes[j] for j in order if float(rp[j]) >= min_thr}
        hits = len(tset & cands)
        recs.append(hits / max(1, len(tset)))
        all_found.append(int(hits == len(tset)))
        top1.append(int(classes[order[0]] in tset))
        fps.append(len(cands - tset))
    return {
        "n": len(targets),
        "top1": round(float(np.mean(top1)), 4),
        "candidate_recall": round(float(np.mean(recs)), 4),
        "all_species_found": round(float(np.mean(all_found)), 4),
        "avg_false_candidates": round(float(np.mean(fps)), 3),
    }


def _paired_ci_overlap(
    p_base: np.ndarray,
    p_new: np.ndarray,
    targets: list[set[str]],
    classes: list[str],
    cluster_ids: list[str] | list[tuple[str, str]],
    *,
    source_recordings: list[str] | None = None,
    min_thr: float = 0.025,
    topk: int = 5,
) -> dict[str, Any]:
    """Recording-clustered (or site-day / dyadic source-recording clustered) paired 95% CI."""

    def per_item(probs):
        rec, both = [], []
        for rp, tset in zip(probs, targets, strict=True):
            order = np.argsort(-rp, kind="stable")[:topk]
            cands = {classes[j] for j in order if float(rp[j]) >= min_thr}
            h = len(tset & cands)
            rec.append(h / max(1, len(tset)))
            both.append(float(h == len(tset)))
        return np.array(rec, dtype=np.float64), np.array(both, dtype=np.float64)

    rb, bb = per_item(p_base)
    rn, bn = per_item(p_new)
    dr, db = rn - rb, bn - bb
    rng = np.random.default_rng(SEED + 55)
    b_dr, b_db = [], []
    is_dyadic = bool(cluster_ids and isinstance(cluster_ids[0], tuple))
    extra_meta: dict[str, Any] = {}
    if is_dyadic:
        recs = sorted({g for pair in cluster_ids for g in pair})
        rec_to_i = {g: i for i, g in enumerate(recs)}
        g1 = np.array([rec_to_i[p[0]] for p in cluster_ids], dtype=int)
        g2 = np.array([rec_to_i[p[1]] for p in cluster_ids], dtype=int)
        n_recs = len(recs)
        for _ in range(1000):
            counts = np.bincount(rng.integers(0, n_recs, size=n_recs), minlength=n_recs).astype(
                np.float64
            )
            w = counts[g1] * counts[g2]
            total = w.sum()
            if total <= 0:
                continue
            b_dr.append(float(np.dot(w, dr) / total))
            b_db.append(float(np.dot(w, db) / total))
        method = "dyadic_recording_cluster"
        n_source_recs = n_recs
    else:
        clusters = sorted(set(cluster_ids))
        by_cl = {
            g: np.array([i for i, c in enumerate(cluster_ids) if c == g], dtype=int)
            for g in clusters
        }
        n_clusters = len(clusters)
        for _ in range(1000):
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([by_cl[clusters[c]] for c in chosen])
            b_dr.append(float(dr[idx].mean()))
            b_db.append(float(db[idx].mean()))
        if source_recordings is not None:
            n_source_recs = len(set(source_recordings))
            method = "site_day_group_cluster"
            extra_meta["unique_site_day_groups"] = n_clusters
            extra_meta["bootstrap_groups"] = n_clusters
        else:
            n_source_recs = n_clusters
            method = "recording_cluster"
    return {
        "bootstrap_method": method,
        **extra_meta,
        "unique_source_recordings": n_source_recs,
        "candidate_recall_delta": round(float(dr.mean()), 4),
        "candidate_recall_ci95": [
            round(float(np.quantile(b_dr, 0.025)), 4),
            round(float(np.quantile(b_dr, 0.975)), 4),
        ],
        "all_found_delta": round(float(db.mean()), 4),
        "all_found_ci95": [
            round(float(np.quantile(b_db, 0.025)), 4),
            round(float(np.quantile(b_db, 0.975)), 4),
        ],
    }


def _make_clean_synthetic_overlaps(
    rows: list[dict[str, Any]],
    clips: list[np.ndarray],
    n_pairs: int,
    gain: float,
    seed: int,
) -> tuple[list[np.ndarray], list[set[str]], list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    # One clean clip per distinct recording group so all pairs are cross-recording!
    by_g: dict[str, int] = {}
    for i, r in enumerate(rows):
        if r["kind"] == "known" and len(r["labels"]) == 1:
            g = r.get("group") or r.get("group_id") or r["path"]
            by_g.setdefault(g, i)
    idxs = list(by_g.values())
    mix_clips, mix_targets, mix_groups = [], [], []
    seen_pairs = set()
    tries = 0
    while len(mix_clips) < n_pairs and tries < n_pairs * 20:
        tries += 1
        i, j = int(rng.choice(idxs)), int(rng.choice(idxs))
        if i == j or (min(i, j), max(i, j)) in seen_pairs:
            continue
        li, lj = set(rows[i]["labels"]), set(rows[j]["labels"])
        if li == lj:
            continue
        seen_pairs.add((min(i, j), max(i, j)))
        gi = str(rows[i].get("group") or rows[i].get("group_id") or rows[i]["path"])
        gj = str(rows[j].get("group") or rows[j].get("group_id") or rows[j]["path"])
        s1, s2 = clips[i], clips[j]
        ratio = np.sqrt(np.mean(s1**2) + 1e-9) / np.sqrt(np.mean(s2**2) + 1e-9)
        mix = s1 + gain * ratio * s2
        mix = (mix / max(1.0, float(np.abs(mix).max()))).astype(np.float32)
        mix_clips.append(mix)
        mix_targets.append(li | lj)
        mix_groups.append((gi, gj))
    return mix_clips, mix_targets, mix_groups


def _discovery_score(
    embeddings: np.ndarray,
    rows: list[dict[str, Any]],
    groups: list[str],
    classes: list[str],
    *,
    known_basis: np.ndarray | None = None,
    cutoff: float = 0.50,
) -> dict[str, Any]:
    u = unit_vectors(embeddings)
    if known_basis is not None and len(known_basis):
        u = unit_vectors(u - (u @ known_basis.T) @ known_basis)
    labels = shared_clusters(u, groups, neighbors=3, weight=0.5, cutoff=cutoff)
    norm_rows = [{**r, "source": r.get("source", r.get("dataset", "external"))} for r in rows]
    cross_p, truth_p = reference_pairs(norm_rows, classes)
    ps = pair_scores(labels, cross_p, truth_p)
    corr = tot = 0
    for cl in sorted(set(labels) - {-1}):
        cnt = Counter(
            n
            for pos in np.flatnonzero(labels == cl)
            for n in (rows[pos]["labels"] or [rows[pos]["kind"]])
        )
        corr += cnt.most_common(1)[0][1]
        tot += sum(cnt.values())
    cov = float((labels >= 0).mean()) if len(labels) else 0.0
    pur = corr / tot if tot else 0.0
    return {
        "observations": len(rows),
        "clusters": len(set(labels) - {-1}),
        "coverage": round(cov, 4),
        "unclustered_share": round(1.0 - cov, 4),
        "reference_label_purity": round(pur, 4),
        "pair_f1": round(float(ps["f1"]), 4),
        "pair_precision": round(float(ps["precision"]), 4),
        "pair_recall": round(float(ps["recall"]), 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    _, classes = load_inputs()
    orig_rows = [json.loads(l) for l in (PROCESSED / "audio_index.jsonl").read_text().splitlines()]
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    noise_t = bundle["calibration"]["noise_threshold"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bn_enc = BirdnetEncoder(device, classes, BIRDNET_ALIASES, separate_human=True)
    bank = load_references(classes, bn_enc.model_path)

    report: dict[str, Any] = {
        "overlap_benchmarks": {},
        "discovery_benchmarks": {},
        "new_overlap_datasets": {},
    }

    # =========================================================================
    # PART A: OVERLAP CANDIDATE BENCHMARKS (ZERO OPEN-SET GATE REGRESSION)
    # =========================================================================
    # 1. Held-out 41-file Clean Aligned: real multi-label known (93), real mixed (79), and synthetic 2-call mixes!
    pa_rows = [json.loads(l) for l in (ALIGN_DIR / "paired_aligned.jsonl").read_text().splitlines()]
    exp_rows = [
        json.loads(l)
        for l in (DATA / "expansion/experiments/audio_transfer/manifest.jsonl")
        .read_text()
        .splitlines()
    ]
    ti_rows = [r for r in exp_rows if r["split"] == "holdout" and r["source"] == "strong"]

    pa_multi_k = [r for r in pa_rows if r["kind"] == "known" and len(r["labels"]) >= 2]
    pa_clips_mk = load_row_clips(pa_multi_k)
    p2_mk, p5_mk_prod, p5_mk_diag = encode_multiview_bn(pa_clips_mk, bn_enc)
    mk_targets = [set(r["labels"]) for r in pa_multi_k]
    mk_groups = [str(r.get("group") or r.get("group_id") or r["path"]) for r in pa_multi_k]
    mk_recordings = [str(r["path"]) for r in pa_multi_k]
    report["overlap_benchmarks"]["paired_aligned_real_multi_known"] = {
        "bn_2view": _overlap_metrics(p2_mk, mk_targets, classes),
        "bn_5view_prod": _overlap_metrics(p5_mk_prod, mk_targets, classes),
        "paired_ci_prod": _paired_ci_overlap(
            p2_mk, p5_mk_prod, mk_targets, classes, mk_groups, source_recordings=mk_recordings
        ),
        "unrestricted_5view_diagnostic": _overlap_metrics(p5_mk_diag, mk_targets, classes),
    }

    # Clean held-out synthetic 2-call overlaps strictly from untouched paired_aligned + Timed India!
    clean_te_rows = [
        r for r in (pa_rows + ti_rows) if r["kind"] == "known" and len(r["labels"]) == 1
    ]
    clean_te_clips = load_row_clips(clean_te_rows)
    for gname, gain, seed in (("0.7x", 0.7, 2026), ("0.5x", 0.5, 2027)):
        mc, mt, mg = _make_clean_synthetic_overlaps(clean_te_rows, clean_te_clips, 120, gain, seed)
        p2_m, p5_m_prod, p5_m_diag = encode_multiview_bn(mc, bn_enc)
        report["overlap_benchmarks"][f"clean_heldout_synth_2call_{gname}"] = {
            "bn_2view": _overlap_metrics(p2_m, mt, classes),
            "bn_5view_prod": _overlap_metrics(p5_m_prod, mt, classes),
            "paired_ci_prod": _paired_ci_overlap(p2_m, p5_m_prod, mt, classes, mg),
            "unrestricted_5view_diagnostic": _overlap_metrics(p5_m_diag, mt, classes),
        }

    # Raw untouched 14-pair robustness_evaluation (kept 100% honest alongside clean benchmarks!)
    rng_r = np.random.default_rng(SEED)
    audio_ev = split_evidence("audio")
    a_raw = unique_groups([e for e in audio_ev if e[0]["kind"] == "known"], 25, rng_r)
    raw_mc, raw_mt, raw_mg = [], [], []
    for idx, (row, _) in enumerate(a_raw):
        other = a_raw[(idx + 1) % len(a_raw)][0]
        if set(row["labels"]) == set(other["labels"]):
            continue
        s1, s2 = eval_clip(row), eval_clip(other)
        ratio = np.sqrt(np.mean(s1**2) + 1e-9) / np.sqrt(np.mean(s2**2) + 1e-9)
        ov = s1 + 0.7 * ratio * s2
        ov = (ov / max(1.0, float(np.abs(ov).max()))).astype(np.float32)
        raw_mc.append(ov)
        raw_mt.append(set(row["labels"]) | set(other["labels"]))
        raw_mg.append((str(row["group_id"]), str(other["group_id"])))
    p2_raw, p5_raw_prod, p5_raw_diag = encode_multiview_bn(raw_mc, bn_enc)
    report["overlap_benchmarks"]["raw_original_14pair_robustness"] = {
        "bn_2view": _overlap_metrics(p2_raw, raw_mt, classes),
        "bn_5view_prod": _overlap_metrics(p5_raw_prod, raw_mt, classes),
        "paired_ci_prod": _paired_ci_overlap(p2_raw, p5_raw_prod, raw_mt, classes, raw_mg),
        "unrestricted_5view_diagnostic": _overlap_metrics(p5_raw_diag, raw_mt, classes),
    }

    # Real mixed calls in WABAD Dong Nai (310 mixed windows: check top-4 candidate retention!)
    timed = json.loads((wabad.OUT / "inventory.json").read_text())
    w_clips, w_local, w_groups = [], [], []
    cset = set(classes)
    for name, r in sorted(timed.items()):
        wave = minute(name)
        for ref in timed_references([b for b in r["boxes"] if valid(b)], cset):
            if ref["kind"] == "mixed":
                s = ref["start"] * 32000
                c = wave[s : s + 128000]
                w_clips.append(np.pad(c, (0, max(0, 128000 - len(c)))))
                w_local.append(set(ref["local"]))
                w_groups.append(name)
    p2_w, p5_w_prod, p5_w_diag = encode_multiview_bn(w_clips, bn_enc)
    report["overlap_benchmarks"]["wabad_dong_real_mixed_310"] = {
        "bn_2view": _overlap_metrics(p2_w, w_local, classes),
        "bn_5view_prod": _overlap_metrics(p5_w_prod, w_local, classes),
        "paired_ci_prod": _paired_ci_overlap(p2_w, p5_w_prod, w_local, classes, w_groups),
        "unrestricted_5view_diagnostic": _overlap_metrics(p5_w_diag, w_local, classes),
    }

    # NEW strictly disjoint real overlap datasets: AnuraSet frogs & WABAD EFFOR Indonesia!
    if (OVERLAP_DIR / "manifest.jsonl").exists():
        ov_rows = [json.loads(l) for l in (OVERLAP_DIR / "manifest.jsonl").read_text().splitlines()]
        anura_rows = [r for r in ov_rows if r["dataset"] == "anuraset_overlap"]
        effor_rows = [r for r in ov_rows if r["dataset"] == "wabad_effor_overlap"]

        if anura_rows:
            a_clips = []
            for r in anura_rows:
                wav = decode_audio(
                    ROOT / r["local_path"],
                    max_seconds=4.0,
                    sample_rate_target=32000,
                    local_only=True,
                )
                a_clips.append(np.pad(wav[:128000], (0, max(0, 128000 - len(wav[:128000])))))
            a_ev = encode_bn(a_clips, bn_enc, bundle, bank)
            a_dec = np.where(
                a_ev["silent"],
                "noise",
                clean_hybrid_decisions(
                    a_ev["prior"],
                    a_ev["prior"],
                    a_ev["context"],
                    a_ev["base_out"],
                    a_ev["base_noise"],
                    noise_t,
                    CLEAN_HYBRID_BN,
                ),
            )
            ov_m = np.array([r["is_overlap"] for r in anura_rows])
            report["new_overlap_datasets"]["anuraset_neotropical_frogs"] = {
                "total": len(anura_rows),
                "overlap_clips": int(ov_m.sum()),
                "single_clips": int((~ov_m).sum()),
                "clean_hybrid_outcomes": dict(Counter(a_dec.tolist())),
                "unknown_recall_all": round(float((a_dec == "unknown").mean()), 4),
                "unknown_recall_overlap_only": round(float((a_dec[ov_m] == "unknown").mean()), 4),
                "false_known_accepts": int((a_dec == "known").sum()),
            }
            # Also evaluate AnuraSet unfamiliar frog discovery (BirdNET raw vs BirdNET known_svd4 vs Perch 2.0)!
            with np.load(MODELS / "birdnet_train.npz", allow_pickle=False) as tr_z:
                tr_rows = [orig_rows[int(i)] for i in tr_z["indices"]]
                tr_bn_emb = tr_z["embeddings"]
            known_svd4_ext = audio_known_basis(tr_bn_emb, tr_rows, classes, rank=4)

            pe_enc = PerchEncoder(classes, "cpu")
            pe_embs = []
            for j in range(0, len(a_clips), 16):
                _, em, _ = pe_enc.encode(a_clips[j : j + 16])
                pe_embs.append(em)
            a_pe = np.concatenate(pe_embs)
            a_groups = [r["group_id"] for r in anura_rows]
            # Score discovery on single-species recurring frogs AND full AnuraSet (including overlapping frog choruses!)
            a_single_idx = np.flatnonzero(~ov_m)
            report["discovery_benchmarks"]["anuraset_all_frogs_with_overlaps"] = {
                "bn_raw_shared_050": _discovery_score(
                    a_ev["embedding"], anura_rows, a_groups, classes, cutoff=0.50
                ),
                "bn_known_svd4_shared_065": _discovery_score(
                    a_ev["embedding"],
                    anura_rows,
                    a_groups,
                    classes,
                    known_basis=known_svd4_ext,
                    cutoff=0.65,
                ),
                "perch_shared_065": _discovery_score(
                    a_pe, anura_rows, a_groups, classes, cutoff=0.65
                ),
                "fused_bn_svd4_perch_065": _discovery_score(
                    np.hstack(
                        [
                            unit_vectors(
                                unit_vectors(a_ev["embedding"])
                                - (unit_vectors(a_ev["embedding"]) @ known_svd4_ext.T)
                                @ known_svd4_ext
                            ),
                            unit_vectors(a_pe),
                        ]
                    ),
                    anura_rows,
                    a_groups,
                    classes,
                    cutoff=0.65,
                ),
            }
            if len(a_single_idx) >= 10:
                s_rows = [anura_rows[i] for i in a_single_idx]
                s_grp = [r["group_id"] for r in s_rows]
                report["discovery_benchmarks"]["anuraset_single_frogs"] = {
                    "bn_raw_shared_050": _discovery_score(
                        a_ev["embedding"][a_single_idx], s_rows, s_grp, classes, cutoff=0.50
                    ),
                    "bn_known_svd4_shared_065": _discovery_score(
                        a_ev["embedding"][a_single_idx],
                        s_rows,
                        s_grp,
                        classes,
                        known_basis=known_svd4_ext,
                        cutoff=0.65,
                    ),
                    "perch_shared_065": _discovery_score(
                        a_pe[a_single_idx], s_rows, s_grp, classes, cutoff=0.65
                    ),
                }

        if effor_rows:
            e_clips = []
            by_file: dict[str, np.ndarray] = {}
            for r in effor_rows:
                p = r["local_path"]
                if p not in by_file:
                    by_file[p] = decode_audio(
                        ROOT / p, max_seconds=310.0, sample_rate_target=32000, local_only=True
                    )
                st = int(r["offset"] * 32000)
                c = by_file[p][st : st + 128000]
                e_clips.append(np.pad(c, (0, max(0, 128000 - len(c)))))
            e_ev = encode_bn(e_clips, bn_enc, bundle, bank)
            e_dec = np.where(
                e_ev["silent"],
                "noise",
                clean_hybrid_decisions(
                    e_ev["prior"],
                    e_ev["prior"],
                    e_ev["context"],
                    e_ev["base_out"],
                    e_ev["base_noise"],
                    noise_t,
                    CLEAN_HYBRID_BN,
                ),
            )
            e_mix_i = [i for i, r in enumerate(effor_rows) if r["kind"] == "mixed"]
            e_unk_i = [i for i, r in enumerate(effor_rows) if r["kind"] == "unknown"]
            p2_e, p5_e_prod, p5_e_diag = (
                encode_multiview_bn([e_clips[i] for i in e_mix_i], bn_enc)
                if e_mix_i
                else (None, None, None)
            )
            e_mix_targets = [set(effor_rows[i]["local_labels"]) for i in e_mix_i]
            e_mix_groups = [str(effor_rows[i]["group_id"]) for i in e_mix_i]
            report["new_overlap_datasets"]["wabad_effor_indonesia"] = {
                "total_overlap_4s": len(effor_rows),
                "mixed_n": len(e_mix_i),
                "unfamiliar_n": len(e_unk_i),
                "unfamiliar_outcomes": dict(Counter(e_dec[e_unk_i].tolist())) if e_unk_i else {},
                "unfamiliar_recall": round(float((e_dec[e_unk_i] == "unknown").mean()), 4)
                if e_unk_i
                else None,
                "unfamiliar_false_known": int((e_dec[e_unk_i] == "known").sum()) if e_unk_i else 0,
                "mixed_outcomes": dict(Counter(e_dec[e_mix_i].tolist())) if e_mix_i else {},
                "mixed_local_cand_bn2": _overlap_metrics(p2_e, e_mix_targets, classes)
                if e_mix_i
                else None,
                "mixed_local_cand_bn5_prod": _overlap_metrics(p5_e_prod, e_mix_targets, classes)
                if e_mix_i
                else None,
                "mixed_local_paired_ci_prod": _paired_ci_overlap(
                    p2_e, p5_e_prod, e_mix_targets, classes, e_mix_groups
                )
                if e_mix_i
                else None,
                "mixed_local_unrestricted_5view_diagnostic": _overlap_metrics(
                    p5_e_diag, e_mix_targets, classes
                )
                if e_mix_i
                else None,
            }

    # =========================================================================
    # PART B: ACOUSTIC DISCOVERY (SESSION-DISJOINT known_svd4_shared)
    # =========================================================================
    with np.load(MODELS / "birdnet_train.npz", allow_pickle=False) as tr_z:
        tr_rows = [orig_rows[int(i)] for i in tr_z["indices"]]
        tr_bn_emb = tr_z["embeddings"]

    # 0. Validation alerts (72 capped unknowns) — strictly excluding validation site-day sessions!
    with np.load(MODELS / "birdnet_validation.npz", allow_pickle=False) as vz:
        v_rows = [orig_rows[int(i)] for i in vz["indices"]]
        v_sel = capped_unknowns(v_rows, vz["outcomes"], vz["novelty"])
        v_sel_rows = [v_rows[i] for i in v_sel]
        v_sel_emb = vz["embeddings"][v_sel]
        v_sel_sess = [session(r) for r in v_sel_rows]
    v_eval_sessions = {session(r) for r in v_rows}
    known_svd4_val = audio_known_basis(
        tr_bn_emb, tr_rows, classes, rank=4, exclude_sessions=v_eval_sessions
    )
    report["discovery_benchmarks"]["validation_72"] = {
        "svd_excluded_eval_sessions": len(v_eval_sessions),
        "svd_shared_session_overlap": 0,
        "shared_neighbors_050": _discovery_score(
            v_sel_emb, v_sel_rows, v_sel_sess, classes, cutoff=0.50
        ),
        "known_svd4_shared_065": _discovery_score(
            v_sel_emb,
            v_sel_rows,
            v_sel_sess,
            classes,
            known_basis=known_svd4_val,
            cutoff=0.65,
        ),
    }

    # 1. Production clean_hybrid alerts (95 capped unknowns) — strictly excluding test site-day sessions!
    with np.load(
        DATA / "expansion/experiments/audio_production/original_scores.npz", allow_pickle=False
    ) as pz:
        p_rows = [orig_rows[int(i)] for i in pz["indices"]]
        p_sel = capped_unknowns(p_rows, pz["outcomes"], pz["novelty"])
        p_sel_rows = [p_rows[i] for i in p_sel]
        p_sel_emb = pz["embeddings"][p_sel]
        p_sel_sess = [session(r) for r in p_sel_rows]
    p_eval_sessions = {session(r) for r in p_rows}
    known_svd4_prod = audio_known_basis(
        tr_bn_emb, tr_rows, classes, rank=4, exclude_sessions=p_eval_sessions
    )
    report["discovery_benchmarks"]["production_clean_hybrid_95"] = {
        "svd_excluded_eval_sessions": len(p_eval_sessions),
        "svd_shared_session_overlap": 0,
        "shared_neighbors_050": _discovery_score(
            p_sel_emb, p_sel_rows, p_sel_sess, classes, cutoff=0.50
        ),
        "known_svd4_shared_065": _discovery_score(
            p_sel_emb,
            p_sel_rows,
            p_sel_sess,
            classes,
            known_basis=known_svd4_prod,
            cutoff=0.65,
        ),
    }

    # 2. Legacy baseline alerts (94 capped unknowns) — strictly excluding test site-day sessions!
    with np.load(MODELS / "birdnet_test.npz", allow_pickle=False) as bz:
        b_rows = [orig_rows[int(i)] for i in bz["indices"]]
        b_sel = capped_unknowns(b_rows, bz["outcomes"], bz["novelty"])
        b_sel_rows = [b_rows[i] for i in b_sel]
        b_sel_emb = bz["embeddings"][b_sel]
        b_sel_sess = [session(r) for r in b_sel_rows]
    b_eval_sessions = {session(r) for r in b_rows}
    known_svd4_base = audio_known_basis(
        tr_bn_emb, tr_rows, classes, rank=4, exclude_sessions=b_eval_sessions
    )
    report["discovery_benchmarks"]["legacy_baseline_94"] = {
        "svd_excluded_eval_sessions": len(b_eval_sessions),
        "svd_shared_session_overlap": 0,
        "shared_neighbors_050": _discovery_score(
            b_sel_emb, b_sel_rows, b_sel_sess, classes, cutoff=0.50
        ),
        "known_svd4_shared_065": _discovery_score(
            b_sel_emb,
            b_sel_rows,
            b_sel_sess,
            classes,
            known_basis=known_svd4_base,
            cutoff=0.65,
        ),
    }

    # 3. External 19 unfamiliar Indian birds (discovery_check, n=119) — independent GBIF files (0 WG overlap)
    known_svd4_ext = audio_known_basis(tr_bn_emb, tr_rows, classes, rank=4)
    dc_records = json.loads((disc_check.OUT / "inventory.json").read_text())
    dc_rows, dc_clips = [], []
    for r in dc_records:
        sig = decode_audio(
            disc_check.OUT / r["id"], max_seconds=12.0, sample_rate_target=32000, local_only=True
        )
        if len(sig) < 128000:
            clip = np.pad(sig, (0, 128000 - len(sig)))
        else:
            starts = range(0, len(sig) - 128000 + 1, 32000)
            best_s = max(starts, key=lambda s: float(np.mean(sig[s : s + 128000] ** 2)))
            clip = sig[best_s : best_s + 128000]
        dc_clips.append(clip.astype(np.float32))
        dc_rows.append(
            {
                "id": r["id"],
                "group_id": r["id"],
                "kind": "unknown",
                "labels": [r["species"]],
                "source": "GBIF",
            }
        )
    dc_embs = []
    with torch.jit.optimized_execution(False):
        for j in range(0, len(dc_clips), 24):
            _, e = bn_enc.encode(dc_clips[j : j + 24], 32000)
            dc_embs.append(e)
    dc_emb = np.concatenate(dc_embs)
    dc_sess = [r["id"] for r in dc_rows]
    report["discovery_benchmarks"]["external_unfamiliar_birds_119"] = {
        "shared_neighbors_050": _discovery_score(dc_emb, dc_rows, dc_sess, classes, cutoff=0.50),
        "known_svd4_shared_065": _discovery_score(
            dc_emb, dc_rows, dc_sess, classes, known_basis=known_svd4_ext, cutoff=0.65
        ),
    }

    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
