"""Train and calibrate the offline BioCLIP-2 + MegaDetector v1000-larch visual pipeline."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import joblib
import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import DATA, MODELS, PROCESSED, ROOT, SEED
from .features import augment_image, open_image
from .open_set import class_prototypes, classification_metrics, unit_vectors
from .vision_bioclip import (
    BIOCLIP2_VISUAL_WEIGHTS,
    MEGADETECTOR_ONNX,
    MegaDetectorONNX,
    crop_animal,
    eb_class_zscore,
    embed_bioclip2,
    knn_cosine_distance,
    load_bioclip2_visual,
    mahalanobis_min_distance,
    score_bioclip2_bundle,
)

VISION_DIR = DATA / "expansion/experiments/vision_upgrade"
TRAILCAM_DIR = DATA / "expansion/datasets/trailcam_holdout"
TRAILCAM_EXP = DATA / "expansion/experiments/trailcam_upgrade"
ORT_DETS_CACHE = VISION_DIR / "ort_detections.json"
ORT_EMB_CACHE = VISION_DIR / "ort_bioclip2_embeddings.npz"
EB_KNN_WEIGHTS = {
    "knn3_crop": 0.35,
    "knn3_fused": 0.25,
    "energy": 0.25,
    "zs_pred_dist": 0.15,
}
EB_PRIOR_M = 5.0


def build_legacy_cos_energy_zs_bundle(
    clf,
    classes,
    prototypes,
    known_text,
    generic_wildlife_text,
    empty_bg_basis,
    crop_u,
    fused,
    md_conf,
    tr,
    va,
    kinds,
    targets,
    provenance,
) -> dict[str, Any]:
    """Reconstruct the exact deterministic bc773f3 legacy cos_energy_zs bundle for reproducible comparison."""
    fitted = list(clf.classes_)
    c_idx = [fitted.index(name) for name in classes]
    e_idx = fitted.index("__empty__")

    tr_known = tr & (kinds == "known")
    tr_y_idx = targets[tr_known].argmax(axis=1)
    means = np.zeros((len(classes), fused.shape[1]), dtype=np.float64)
    centered = np.zeros((int(tr_known.sum()), fused.shape[1]), dtype=np.float64)
    x_tr_k = fused[tr_known].astype(np.float64)
    for c in range(len(classes)):
        m = tr_y_idx == c
        means[c] = x_tr_k[m].mean(axis=0)
        centered[m] = x_tr_k[m] - means[c]
    lw = LedoitWolf(assume_centered=True).fit(centered)
    maha_means = means.astype(np.float32)
    maha_prec = lw.precision_.astype(np.float32)

    va_all_p = clf.predict_proba(fused[va])
    va_all_l = clf.decision_function(fused[va])
    va_p_empty = va_all_p[:, e_idx].astype(np.float32)
    va_logits = va_all_l[:, c_idx].astype(np.float32)

    is_noise_v = kinds[va] == "noise"
    best_n = (-1.0, -1.0, 0.15, 0.88)
    for alpha in (1.0, 0.7, 0.5, 0.3, 0.15, 0.0):
        sc = alpha * va_p_empty + (1.0 - alpha) * (1.0 - md_conf[va])
        for thr in np.linspace(0.20, 0.96, 39):
            pred = sc >= thr
            if float(pred[~is_noise_v].mean()) > 0.03:
                continue
            f1 = float(f1_score(is_noise_v, pred, zero_division=0))
            rec = float(pred[is_noise_v].mean())
            if (f1, rec) > (best_n[0], best_n[1]):
                best_n = (f1, rec, float(alpha), float(thr))
    alpha_empty, noise_thr = best_n[2], round(best_n[3], 4)
    va_noise_pred = (
        alpha_empty * va_p_empty + (1.0 - alpha_empty) * (1.0 - md_conf[va])
    ) >= noise_thr

    known_v = kinds[va] == "known"
    unknown_v = kinds[va] == "unknown"
    bio_v = kinds[va] != "noise"

    va_cos = np.clip(1.0 - (fused[va] @ prototypes.T).max(axis=1), 0.0, 1.0)
    va_en = -logsumexp(va_logits, axis=1)
    va_mh = mahalanobis_min_distance(fused[va], maha_means, maha_prec)
    va_zs = (
        (crop_u[va] @ generic_wildlife_text.T).max(axis=1) - (crop_u[va] @ known_text.T).max(axis=1)
    ).astype(np.float32)

    zstats = {
        k: [float(arr[known_v].mean()), float(arr[known_v].std()) + 1e-6]
        for k, arr in (
            ("cos_dist", va_cos),
            ("energy_t1", va_en),
            ("mahalanobis", va_mh),
            ("zs_gap", va_zs),
        )
    }
    va_raw = (
        0.35 * ((va_cos - zstats["cos_dist"][0]) / zstats["cos_dist"][1])
        + 0.35 * ((va_en - zstats["energy_t1"][0]) / zstats["energy_t1"][1])
        + 0.15 * ((va_mh - zstats["mahalanobis"][0]) / zstats["mahalanobis"][1])
        + 0.15 * ((va_zs - zstats["zs_gap"][0]) / zstats["zs_gap"][1])
    )
    low = float(np.quantile(va_raw[known_v], 0.20))
    high = max(float(np.quantile(va_raw[unknown_v], 0.85)), low + 1e-4)
    va_nov = np.clip((va_raw - low) / (high - low), 0.0, 1.0)

    margin = 0.06
    best_thr, best_f1 = None, -1.0
    for thr in np.linspace(0.15, 0.90, 76):
        unk_flag = (va_nov >= thr + margin) & (~va_noise_pred)
        if float(unk_flag[known_v].mean()) > 0.14:
            continue
        f1 = float(f1_score(unknown_v[bio_v], unk_flag[bio_v], average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    if best_thr is None:
        best_thr = float(np.quantile(va_nov[known_v], 0.88))

    return {
        "backbone": "bioclip2",
        "classifier": clf,
        "classes": classes,
        "prototypes": prototypes,
        "maha_means": maha_means,
        "maha_prec": maha_prec,
        "known_text": known_text,
        "generic_wildlife_text": generic_wildlife_text,
        "empty_bg_basis": empty_bg_basis,
        "calibration": {
            "novelty_method": "cos_energy_zs",
            "alpha_classifier_empty": alpha_empty,
            "noise_threshold": noise_thr,
            "novelty_low": low,
            "novelty_high": high,
            "novelty_threshold": round(best_thr, 4),
            "ambiguous_margin": margin,
            "zscore_stats": zstats,
            "crop_conf_threshold": 0.20,
            "crop_pad": 0.12,
        },
        "provenance": provenance,
    }


def _verify_zero_leakage(rows: list[dict[str, Any]]) -> None:
    by_group: dict[str, set[str]] = defaultdict(set)
    by_path: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_group[r["group_id"]].add(r["split"])
        by_path[r["path"]].add(r["split"])
    if any(len(v) > 1 for v in by_group.values()) or any(len(v) > 1 for v in by_path.values()):
        raise ValueError("Vision split leakage detected")


def _detect_all_ort(rows: list[dict[str, Any]], workers: int = 4) -> dict[str, Any]:
    """Run exact production MegaDetectorONNX across all manifest images with zero train/live skew."""
    if ORT_DETS_CACHE.exists():
        cached = json.loads(ORT_DETS_CACHE.read_text())
        if len(cached) == len(rows):
            print(f"Loaded cached ORT detections ({len(cached)} images)", flush=True)
            return cached

    t0 = time.perf_counter()
    chunks = [rows[i::workers] for i in range(workers)]

    def worker(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        md = MegaDetectorONNX.__new__(MegaDetectorONNX)
        md.session = ort.InferenceSession(
            str(MEGADETECTOR_ONNX), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        md.input_name = md.session.get_inputs()[0].name
        md.imgsz = 640
        local: dict[str, Any] = {}
        for idx, r in enumerate(sub_rows):
            img = open_image(ROOT / r["path"])
            det = md.detect(img)
            local[r["id"]] = {
                "max_animal_conf": round(float(det["max_animal_conf"]), 5),
                "max_person_conf": round(float(det["max_person_conf"]), 5),
                "max_vehicle_conf": round(float(det["max_vehicle_conf"]), 5),
                "top_animal_box": det["top_animal_box"],
            }
            if (idx + 1) % 150 == 0:
                print(f"  ORT MegaDetector worker progress: {idx + 1}/{len(sub_rows)}", flush=True)
        return local

    out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(worker, chunks):
            out.update(part)

    ORT_DETS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ORT_DETS_CACHE.write_text(json.dumps(out))
    print(
        f"Finished ORT MegaDetector on {len(out)} images in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out


def _extract_all_embeddings(
    rows: list[dict[str, Any]], dets: dict[str, Any], device: torch.device
) -> dict[str, np.ndarray]:
    if ORT_EMB_CACHE.exists():
        z = np.load(ORT_EMB_CACHE, allow_pickle=False)
        if list(z["ids"]) == [r["id"] for r in rows]:
            print("Loaded cached pure-PyTorch BioCLIP-2 embeddings", flush=True)
            return {k: z[k] for k in z.files}

    t0 = time.perf_counter()
    encoder = load_bioclip2_visual(device, BIOCLIP2_VISUAL_WEIGHTS)
    rng = np.random.default_rng(SEED)
    full_list, crop_list, aug_full_list, aug_crop_list, aug_idx = [], [], [], [], []
    for offset in range(0, len(rows), 32):
        chunk = rows[offset : offset + 32]
        imgs = [open_image(ROOT / r["path"]) for r in chunk]
        crops = [crop_animal(im, dets[r["id"]]) for im, r in zip(imgs, chunk, strict=True)]
        full_list.append(embed_bioclip2(encoder, imgs, device))
        crop_list.append(embed_bioclip2(encoder, crops, device))
        tr_items = [
            (offset + j, im, cr)
            for j, (im, cr, r) in enumerate(zip(imgs, crops, chunk, strict=True))
            if r["split"] == "train"
        ]
        if tr_items:
            aug_idx.extend([t[0] for t in tr_items])
            aug_full_list.append(
                embed_bioclip2(encoder, [augment_image(t[1], rng) for t in tr_items], device)
            )
            aug_crop_list.append(
                embed_bioclip2(encoder, [augment_image(t[2], rng) for t in tr_items], device)
            )
        if offset % 320 == 0:
            print(f"  BioCLIP-2 visual: {min(offset + 32, len(rows))}/{len(rows)}", flush=True)

    arrays = {
        "ids": np.array([r["id"] for r in rows]),
        "full": np.concatenate(full_list).astype(np.float32),
        "crop": np.concatenate(crop_list).astype(np.float32),
        "train_aug_indices": np.array(aug_idx, dtype=np.int64),
        "train_aug_full": np.concatenate(aug_full_list).astype(np.float32),
        "train_aug_crop": np.concatenate(aug_crop_list).astype(np.float32),
    }
    np.savez_compressed(ORT_EMB_CACHE, **arrays)
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Saved {ORT_EMB_CACHE.name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return arrays


def _by_source(probs, outcomes, targets, kinds, sources):
    known = kinds == "known"
    unknown = kinds == "unknown"
    noise = kinds == "noise"
    out = {}
    for src in sorted(set(sources.tolist())):
        m = sources == src
        mk, mu, mn = m & known, m & unknown, m & noise
        top5 = np.argsort(-probs[mk], axis=1)[:, :5]
        top5_hit = (
            float(np.mean([targets[mk][i, top5[i]].any() for i in range(mk.sum())]))
            if mk.any()
            else None
        )
        out[src] = {
            "known_support": int(mk.sum()),
            "unknown_support": int(mu.sum()),
            "noise_support": int(mn.sum()),
            "known_top1": float(targets[mk][np.arange(mk.sum()), probs[mk].argmax(1)].mean())
            if mk.any()
            else None,
            "known_top5_candidate_recall": top5_hit,
            "unknown_recall": float((np.asarray(outcomes)[mu] == "unknown").mean())
            if mu.any()
            else None,
            "known_false_unknown_rate": float((np.asarray(outcomes)[mk] == "unknown").mean())
            if mk.any()
            else None,
            "noise_recall": float((np.asarray(outcomes)[mn] == "noise").mean())
            if mn.any()
            else None,
        }
    return out


def _group_bootstrap_vs_dino(probs, novelty, outcomes, targets, kinds, groups, te_mask):
    with np.load(MODELS / "dino_test.npz", allow_pickle=False) as base_z:
        assert np.array_equal(base_z["indices"], np.flatnonzero(te_mask))
        b_probs, b_nov, b_out = base_z["probabilities"], base_z["novelty"], base_z["outcomes"]
    c_out = np.asarray(outcomes)
    uniq = np.unique(groups)
    g2i = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(SEED + 77)

    def vec(p, n, o, idx):
        k = kinds[idx]
        known, unknown, noise, bio = k == "known", k == "unknown", k == "noise", k != "noise"
        active = targets[idx][known].sum(0) > 0
        pred = np.eye(targets.shape[1], dtype=bool)[p[idx][known].argmax(1)]
        top1 = (
            float(targets[idx][known][np.arange(known.sum()), p[idx][known].argmax(1)].mean())
            if known.any()
            else np.nan
        )
        mf1 = (
            float(
                f1_score(
                    targets[idx][known][:, active],
                    pred[:, active],
                    average="macro",
                    zero_division=0,
                )
            )
            if known.any()
            else np.nan
        )
        auroc = (
            float(roc_auc_score(unknown[bio], n[idx][bio]))
            if bio.any() and len(set(unknown[bio])) > 1
            else np.nan
        )
        urec = float((o[idx][unknown] == "unknown").mean()) if unknown.any() else np.nan
        fuk = float((o[idx][known] == "unknown").mean()) if known.any() else np.nan
        nf1 = float(f1_score(noise, o[idx] == "noise", zero_division=0)) if noise.any() else np.nan
        return np.array([top1, mf1, auroc, urec, fuk, nf1], dtype=float)

    all_i = np.arange(len(kinds))
    pb = vec(b_probs, b_nov, b_out, all_i)
    pc = vec(probs, novelty, c_out, all_i)
    deltas = []
    for _ in range(1000):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g2i[g] for g in drawn])
        deltas.append(vec(probs, novelty, c_out, idx) - vec(b_probs, b_nov, b_out, idx))
    arr = np.asarray(deltas)
    names = [
        "known_top1_accuracy",
        "known_macro_f1",
        "unknown_auroc",
        "unknown_recall",
        "known_false_unknown_rate",
        "noise_f1",
    ]
    out = {}
    for j, name in enumerate(names):
        col = arr[:, j]
        col = col[np.isfinite(col)]
        out[name] = {
            "dinov2_small": round(float(pb[j]), 4),
            "bioclip2_fused": round(float(pc[j]), 4),
            "delta": round(float(pc[j] - pb[j]), 4),
            "ci95_low": round(float(np.quantile(col, 0.025)), 4),
            "ci95_high": round(float(np.quantile(col, 0.975)), 4),
        }
    return out


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [json.loads(l) for l in (PROCESSED / "dino_index.jsonl").read_text().splitlines()]
    _verify_zero_leakage(rows)
    classes = json.loads((MODELS / "dino_metrics.json").read_text())["classes"]

    # Precomputed BioCLIP-2 text embeddings (ONLY 40 known training species + 4 generic wildlife prompts)
    z_txt = np.load(VISION_DIR / "emb_bioclip2.npz", allow_pickle=False)
    assert list(z_txt["classes"]) == classes
    known_text = z_txt["known_text"].astype(np.float32)
    generic_wildlife_text = z_txt["generic_text"][2:].astype(np.float32)

    dets = _detect_all_ort(rows, workers=4)
    emb = _extract_all_embeddings(rows, dets, device)

    splits = np.array([r["split"] for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    targets = np.array([[float(c in r["labels"]) for c in classes] for r in rows], dtype=np.float32)
    labels = np.array([r["labels"][0] if r["kind"] == "known" else "__empty__" for r in rows])
    md_conf = np.array([dets[r["id"]]["max_animal_conf"] for r in rows], dtype=np.float32)

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    full_u = unit_vectors(emb["full"])
    crop_u = unit_vectors(emb["crop"])
    fused = unit_vectors(np.hstack([full_u, crop_u]))
    aug_fused = unit_vectors(
        np.hstack([unit_vectors(emb["train_aug_full"]), unit_vectors(emb["train_aug_crop"])])
    )
    aug_labels = labels[emb["train_aug_indices"]]

    # 1. Fit validation-selected L2-normalized LogisticRegression strictly on train + aug
    x_tr = np.vstack([fused[tr], aug_fused])
    y_tr = np.concatenate([labels[tr], aug_labels])
    clf = LogisticRegression(C=5.0, class_weight=None, max_iter=600, random_state=SEED)
    clf.fit(x_tr, y_tr)
    fitted = list(clf.classes_)
    assert all(name in fitted for name in classes) and "__empty__" in fitted
    c_idx = [fitted.index(name) for name in classes]
    e_idx = fitted.index("__empty__")

    # 2. Fit prototypes & 5-fold group-OOF per-class reference distributions strictly on train
    tr_known = tr & (kinds == "known")
    prototypes = class_prototypes(fused[tr_known], targets[tr_known])
    ref_crop = crop_u[tr_known].astype(np.float16)
    ref_fused = fused[tr_known].astype(np.float16)

    tr_idx = np.flatnonzero(tr)
    g2l = {int(g): loc for loc, g in enumerate(tr_idx)}
    aug_local = np.array([g2l[int(g)] for g in emb["train_aug_indices"]], dtype=int)
    tr_labels = labels[tr]
    tr_kinds = kinds[tr]
    tr_groups = groups[tr]
    tr_crop_all = crop_u[tr]
    tr_fused_all = fused[tr]
    tr_k_local = np.flatnonzero(tr_kinds == "known")
    tr_k_y = np.array([classes.index(tr_labels[i]) for i in tr_k_local], dtype=int)
    l2k = {int(i): pos for pos, i in enumerate(tr_k_local)}

    oof_knn3_crop = np.zeros(len(tr_k_local), dtype=np.float64)
    oof_knn3_fused = np.zeros(len(tr_k_local), dtype=np.float64)
    oof_energy = np.zeros(len(tr_k_local), dtype=np.float64)
    zs_pred_tr = 1.0 - np.sum(tr_crop_all[tr_k_local] * known_text[tr_k_y], axis=1)

    gkf = GroupKFold(n_splits=5)
    for fit_i, chk_i in gkf.split(tr_fused_all, groups=tr_groups):
        fit_set = set(fit_i.tolist())
        am = np.array([int(idx) in fit_set for idx in aug_local], dtype=bool)
        clf_f = LogisticRegression(C=5.0, class_weight=None, max_iter=600, random_state=SEED)
        clf_f.fit(
            np.vstack([tr_fused_all[fit_i], aug_fused[am]]),
            np.concatenate([tr_labels[fit_i], tr_labels[aug_local[am]]]),
        )
        f_fitted = list(clf_f.classes_)
        f_cidx = [f_fitted.index(name) for name in classes]
        fit_k = fit_i[tr_kinds[fit_i] == "known"]
        chk_k = [int(i) for i in chk_i if tr_kinds[i] == "known"]
        if not chk_k:
            continue
        chk_arr = np.array(chk_k, dtype=int)
        f_logits = clf_f.decision_function(tr_fused_all[chk_arr])[:, f_cidx]
        f_en = -logsumexp(f_logits, axis=1)
        f_k3c = knn_cosine_distance(tr_crop_all[chk_arr], tr_crop_all[fit_k], k=3)
        f_k3f = knn_cosine_distance(tr_fused_all[chk_arr], tr_fused_all[fit_k], k=3)
        for j, gi in enumerate(chk_k):
            pos = l2k[gi]
            oof_knn3_crop[pos] = f_k3c[j]
            oof_knn3_fused[pos] = f_k3f[j]
            oof_energy[pos] = f_en[j]

    oof_class_stats: dict[str, Any] = {"global": {}, "by_class": {}}
    for sname, vals in (
        ("knn3_crop", oof_knn3_crop),
        ("knn3_fused", oof_knn3_fused),
        ("energy", oof_energy),
        ("zs_pred_dist", zs_pred_tr),
    ):
        g_mu = float(vals.mean())
        g_sd = float(vals.std()) + 1e-6
        oof_class_stats["global"][sname] = [g_mu, g_sd]
        per_c = []
        for c in range(len(classes)):
            m = tr_k_y == c
            n = int(m.sum())
            per_c.append(
                {
                    "n": n,
                    "mean": float(vals[m].mean()) if n else g_mu,
                    "var": float(vals[m].var()) if n else g_sd**2,
                }
            )
        oof_class_stats["by_class"][sname] = per_c

    # 3. Fit empty-frame SVD basis (rank 4) strictly on disjoint training WCS empty camera sites
    by_site: dict[str, int] = {}
    for i, r in sorted(enumerate(rows), key=lambda pair: pair[1]["id"]):
        if r["split"] == "train" and r["kind"] == "noise" and r["source"] == "WCS Camera Traps":
            by_site.setdefault(r["group_id"], i)
    empty_idx = np.array(list(by_site.values()), dtype=int)
    empty_bg_basis = np.linalg.svd(full_u[empty_idx], full_matrices=False)[2][:4].astype(np.float32)

    # 4. Calibrate noise blend & eb_knn_hybrid open-set threshold STRICTLY ON VALIDATION!
    #    Use orig_val + strictly disjoint wcs_extra_val when available (never touching original test or holdouts).
    cal_full = full_u[va]
    cal_crop = crop_u[va]
    cal_md = md_conf[va]
    cal_kinds = kinds[va]
    cal_sources = sources[va]
    cal_split_label = "orig_val_only"

    tc_manifest = TRAILCAM_DIR / "manifest.jsonl"
    tc_emb_path = TRAILCAM_EXP / "bioclip2_embeddings.npz"
    tc_det_path = TRAILCAM_EXP / "ort_detections.json"
    tc_rows: list[dict[str, Any]] = []
    tc_dets: dict[str, Any] = {}
    tc_full_all = tc_crop_all = tc_md_all = None
    if tc_manifest.exists() and tc_emb_path.exists() and tc_det_path.exists():
        tc_rows = [json.loads(line) for line in tc_manifest.read_text().splitlines()]
        tc_dets = json.loads(tc_det_path.read_text())
        with np.load(tc_emb_path, allow_pickle=False) as tc_z:
            if list(tc_z["ids"]) == [r["id"] for r in tc_rows]:
                tc_full_all = unit_vectors(tc_z["full"])
                tc_crop_all = unit_vectors(tc_z["crop"])
                tc_md_all = np.array(
                    [tc_dets[r["id"]]["max_animal_conf"] for r in tc_rows], dtype=np.float32
                )
                ev_m = np.array([r["cohort"] == "wcs_extra_val" for r in tc_rows])
                if ev_m.any():
                    cal_full = np.vstack([cal_full, tc_full_all[ev_m]])
                    cal_crop = np.vstack([cal_crop, tc_crop_all[ev_m]])
                    cal_md = np.concatenate([cal_md, tc_md_all[ev_m]])
                    cal_kinds = np.concatenate(
                        [cal_kinds, np.array([tc_rows[i]["kind"] for i in np.flatnonzero(ev_m)])]
                    )
                    cal_sources = np.concatenate(
                        [cal_sources, np.array(["WCS Camera Traps"] * int(ev_m.sum()))]
                    )
                    cal_split_label = "orig_val_plus_wcs_extra_val"

    cal_fused = unit_vectors(np.hstack([cal_full, cal_crop]))
    cal_all_p = clf.predict_proba(cal_fused)
    cal_all_l = clf.decision_function(cal_fused)
    cal_probs = cal_all_p[:, c_idx].astype(np.float32)
    cal_p_empty = cal_all_p[:, e_idx].astype(np.float32)
    cal_logits = cal_all_l[:, c_idx].astype(np.float32)
    cal_pred_cls = cal_probs.argmax(axis=1)

    is_noise_v = cal_kinds == "noise"
    best_n = (-1.0, -1.0, 0.15, 0.88)
    for alpha in (0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.0):
        sc = alpha * cal_p_empty + (1.0 - alpha) * (1.0 - cal_md)
        for thr in np.linspace(0.30, 0.96, 34):
            pred = sc >= thr
            if float(pred[~is_noise_v].mean()) > 0.025:
                continue
            f1 = float(f1_score(is_noise_v, pred, zero_division=0))
            rec = float(pred[is_noise_v].mean())
            if (f1, rec) > (best_n[0], best_n[1]):
                best_n = (f1, rec, float(alpha), float(thr))
    alpha_empty, noise_thr = best_n[2], round(best_n[3], 4)
    cal_noise_score = alpha_empty * cal_p_empty + (1.0 - alpha_empty) * (1.0 - cal_md)
    cal_noise_pred = cal_noise_score >= noise_thr

    known_v = cal_kinds == "known"
    unknown_v = cal_kinds == "unknown"
    bio_v = cal_kinds != "noise"
    wcs_bio_v = bio_v & np.char.startswith(cal_sources.astype(str), "WCS")
    inat_bio_v = bio_v & (cal_sources == "iNaturalist")

    cal_sig = {
        "knn3_crop": knn_cosine_distance(cal_crop, ref_crop, k=3),
        "knn3_fused": knn_cosine_distance(cal_fused, ref_fused, k=3),
        "energy": -logsumexp(cal_logits, axis=1).astype(np.float32),
        "zs_pred_dist": (1.0 - np.sum(cal_crop * known_text[cal_pred_cls], axis=1)).astype(
            np.float32
        ),
    }
    cal_raw = np.zeros(len(cal_kinds), dtype=np.float64)
    for sname, wt in EB_KNN_WEIGHTS.items():
        cal_raw += wt * eb_class_zscore(
            cal_sig[sname], cal_pred_cls, oof_class_stats, sname, prior_m=EB_PRIOR_M
        )
    low = float(np.quantile(cal_raw[known_v], 0.20))
    high = max(float(np.quantile(cal_raw[unknown_v], 0.85)), low + 1e-4)
    cal_nov = np.clip((cal_raw - low) / (high - low), 0.0, 1.0)

    margin = 0.04
    best_thr, best_obj = None, -1.0
    for thr in np.linspace(0.20, 0.88, 69):
        unk_flag = (cal_nov >= thr + margin) & (~cal_noise_pred)
        if float(unk_flag[known_v].mean()) > 0.11:
            continue
        fuk_wcs = (
            float(unk_flag[known_v & wcs_bio_v].mean()) if (known_v & wcs_bio_v).any() else 0.0
        )
        fuk_inat = (
            float(unk_flag[known_v & inat_bio_v].mean()) if (known_v & inat_bio_v).any() else 0.0
        )
        if fuk_wcs > 0.14 or fuk_inat > 0.14:
            continue
        f1_all = float(
            f1_score(unknown_v[bio_v], unk_flag[bio_v], average="macro", zero_division=0)
        )
        rec_wcs = (
            float(unk_flag[unknown_v & wcs_bio_v].mean()) if (unknown_v & wcs_bio_v).any() else 0.0
        )
        rec_inat = (
            float(unk_flag[unknown_v & inat_bio_v].mean())
            if (unknown_v & inat_bio_v).any()
            else 0.0
        )
        obj = 0.5 * f1_all + 0.25 * rec_wcs + 0.25 * rec_inat
        if obj > best_obj:
            best_obj, best_thr = obj, float(thr)
    if best_thr is None:
        best_thr = float(np.quantile(cal_nov[known_v], 0.88))

    calibration = {
        "novelty_method": "eb_knn_hybrid",
        "calibration_split": cal_split_label,
        "weights": dict(EB_KNN_WEIGHTS),
        "knn_k": 3,
        "prior_m": EB_PRIOR_M,
        "alpha_classifier_empty": alpha_empty,
        "noise_threshold": noise_thr,
        "novelty_low": low,
        "novelty_high": high,
        "novelty_threshold": round(best_thr, 4),
        "ambiguous_margin": margin,
        "crop_conf_threshold": 0.20,
        "crop_pad": 0.12,
    }

    provenance = json.loads((DATA / "expansion/cache/hf_vision/provenance.json").read_text())
    prov_meta = {
        "bioclip2": provenance["bioclip-2"],
        "megadetector": "agentmorris/MegaDetector v1000.0 md_v1000.0.0-larch.onnx",
    }
    # Always build (or reuse) the exact deterministic bc773f3 legacy cos_energy_zs bundle
    # so paired CI comparisons remain 100% reproducible even when re-running after promotion.
    existing_bundle = (
        joblib.load(MODELS / "bioclip2.joblib") if (MODELS / "bioclip2.joblib").exists() else None
    )
    if (
        existing_bundle is not None
        and existing_bundle["calibration"].get("novelty_method") == "cos_energy_zs"
    ):
        legacy_bundle = existing_bundle
    else:
        legacy_bundle = build_legacy_cos_energy_zs_bundle(
            clf,
            classes,
            prototypes,
            known_text,
            generic_wildlife_text,
            empty_bg_basis,
            crop_u,
            fused,
            md_conf,
            tr,
            va,
            kinds,
            targets,
            prov_meta,
        )
    bundle = {
        "backbone": "bioclip2",
        "classifier": clf,
        "classes": classes,
        "prototypes": prototypes,
        "ref_crop": ref_crop,
        "ref_fused": ref_fused,
        "oof_class_stats": oof_class_stats,
        "known_text": known_text,
        "generic_wildlife_text": generic_wildlife_text,
        "empty_bg_basis": empty_bg_basis,
        "calibration": calibration,
        "provenance": prov_meta,
    }
    joblib.dump(bundle, MODELS / "bioclip2.joblib")
    (PROCESSED / "bioclip2_index.jsonl").write_text((PROCESSED / "dino_index.jsonl").read_text())

    # Score all three splits using the EXACT live scoring function score_bioclip2_bundle!
    split_outputs = {}
    for sname, smask in (("train", tr), ("validation", va), ("test", te)):
        p, n, nov, out = score_bioclip2_bundle(bundle, full_u[smask], crop_u[smask], md_conf[smask])
        split_outputs[sname] = (p, n, nov, out)
        payload = {
            "probabilities": p,
            "noise": n,
            "novelty": nov,
            "outcomes": np.array(out),
            "indices": np.flatnonzero(smask),
        }
        if sname in ("validation", "test"):
            # Store 768-d full-frame BioCLIP-2 embeddings for discovery (matching val-selected visual discovery!)
            payload["embeddings"] = full_u[smask]
            payload["fused_embeddings"] = fused[smask]
        np.savez_compressed(MODELS / f"bioclip2_{sname}.npz", **payload)

    vp, vn, vnov, _vout = split_outputs["validation"]
    tp, tn, tnov, tout = split_outputs["test"]

    active_v = targets[va & (kinds == "known")].sum(0) > 0
    val_f1 = float(
        f1_score(
            targets[va & (kinds == "known")][:, active_v],
            np.eye(len(classes), dtype=bool)[vp[kinds[va] == "known"].argmax(1)][:, active_v],
            average="macro",
            zero_division=0,
        )
    )
    test_metrics = classification_metrics(
        tp,
        fused[te],
        tn,
        targets[te],
        kinds[te],
        classes,
        prototypes,
        calibration,
        False,
        novelty_scores=tnov,
    )
    val_metrics = classification_metrics(
        vp,
        fused[va],
        vn,
        targets[va],
        kinds[va],
        classes,
        prototypes,
        calibration,
        False,
        novelty_scores=vnov,
    )
    by_src = _by_source(tp, tout, targets[te], kinds[te], sources[te])
    paired_ci = _group_bootstrap_vs_dino(tp, tnov, tout, targets[te], kinds[te], groups[te], te)

    # Evaluate untouched strictly disjoint trail-cam holdouts & paired 95% CIs vs legacy cos_energy_zs
    trailcam_holdouts: dict[str, Any] = {}
    paired_ci_vs_legacy: dict[str, Any] = {}
    if tc_full_all is not None and tc_crop_all is not None and tc_md_all is not None:
        from .evaluate_trailcam_openset import score_trailcam_cohort

        for cname in ("wcs_holdout", "wcs_cross_region_ood"):
            cm = np.array([r["cohort"] == cname for r in tc_rows])
            if not cm.any():
                continue
            sub_rows = [tc_rows[i] for i in np.flatnonzero(cm)]
            cp, _, cnov, cout = score_bioclip2_bundle(
                bundle, tc_full_all[cm], tc_crop_all[cm], tc_md_all[cm]
            )
            trailcam_holdouts[cname] = score_trailcam_cohort(
                sub_rows, cp, cnov, np.array(cout), tc_dets, classes
            )
            if legacy_bundle is not None:
                _, _, lnov, lout = score_bioclip2_bundle(
                    legacy_bundle, tc_full_all[cm], tc_crop_all[cm], tc_md_all[cm]
                )
                lout_arr, cout_arr = np.array(lout), np.array(cout)
                ckinds = np.array([r["kind"] for r in sub_rows])
                cgroups = np.array([r["group_id"] for r in sub_rows])
                cuniq = np.unique(cgroups)
                cg2i = {g: np.flatnonzero(cgroups == g) for g in cuniq}
                rng_ci = np.random.default_rng(SEED + 91)
                deltas = []
                for _ in range(1000):
                    drawn = rng_ci.choice(cuniq, size=len(cuniq), replace=True)
                    idx = np.concatenate([cg2i[g] for g in drawn])
                    kk = ckinds[idx]
                    u_m, n_m, b_m = kk == "unknown", kk == "noise", kk != "noise"
                    d_ur = (
                        float((cout_arr[idx][u_m] == "unknown").mean())
                        - float((lout_arr[idx][u_m] == "unknown").mean())
                        if u_m.any()
                        else np.nan
                    )
                    d_nf1 = (
                        float(f1_score(n_m, cout_arr[idx] == "noise", zero_division=0))
                        - float(f1_score(n_m, lout_arr[idx] == "noise", zero_division=0))
                        if n_m.any()
                        else np.nan
                    )
                    d_auc = (
                        float(roc_auc_score(u_m[b_m], cnov[idx][b_m]))
                        - float(roc_auc_score(u_m[b_m], lnov[idx][b_m]))
                        if b_m.any() and len(set(u_m[b_m])) > 1
                        else np.nan
                    )
                    deltas.append((d_ur, d_nf1, d_auc))
                darr = np.asarray(deltas, dtype=float)
                u_all, n_all, b_all = ckinds == "unknown", ckinds == "noise", ckinds != "noise"
                ci_entry: dict[str, Any] = {
                    "unknown_recall": {
                        "legacy_cos_energy_zs": round(
                            float((lout_arr[u_all] == "unknown").mean()), 4
                        ),
                        "eb_knn_hybrid": round(float((cout_arr[u_all] == "unknown").mean()), 4),
                        "delta": round(
                            float((cout_arr[u_all] == "unknown").mean())
                            - float((lout_arr[u_all] == "unknown").mean()),
                            4,
                        ),
                        "ci95_low": round(float(np.nanquantile(darr[:, 0], 0.025)), 4),
                        "ci95_high": round(float(np.nanquantile(darr[:, 0], 0.975)), 4),
                    },
                    "noise_f1": {
                        "legacy_cos_energy_zs": round(
                            float(f1_score(n_all, lout_arr == "noise", zero_division=0)), 4
                        ),
                        "eb_knn_hybrid": round(
                            float(f1_score(n_all, cout_arr == "noise", zero_division=0)), 4
                        ),
                        "delta": round(
                            float(f1_score(n_all, cout_arr == "noise", zero_division=0))
                            - float(f1_score(n_all, lout_arr == "noise", zero_division=0)),
                            4,
                        ),
                        "ci95_low": round(float(np.nanquantile(darr[:, 1], 0.025)), 4),
                        "ci95_high": round(float(np.nanquantile(darr[:, 1], 0.975)), 4),
                    },
                }
                if len(set(u_all[b_all])) > 1:
                    ci_entry["unknown_auroc"] = {
                        "legacy_cos_energy_zs": round(
                            float(roc_auc_score(u_all[b_all], lnov[b_all])), 4
                        ),
                        "eb_knn_hybrid": round(float(roc_auc_score(u_all[b_all], cnov[b_all])), 4),
                        "delta": round(
                            float(roc_auc_score(u_all[b_all], cnov[b_all]))
                            - float(roc_auc_score(u_all[b_all], lnov[b_all])),
                            4,
                        ),
                        "ci95_low": round(float(np.nanquantile(darr[:, 2], 0.025)), 4),
                        "ci95_high": round(float(np.nanquantile(darr[:, 2], 0.975)), 4),
                    }
                paired_ci_vs_legacy[cname] = ci_entry

    if legacy_bundle is not None:
        _, _, l_tnov, l_tout = score_bioclip2_bundle(
            legacy_bundle, full_u[te], crop_u[te], md_conf[te]
        )
        l_tout_arr, c_tout_arr = np.array(l_tout), np.array(tout)
        tk, tsrc, tgrp = kinds[te], sources[te], groups[te]
        tuniq = np.unique(tgrp)
        tg2i = {g: np.flatnonzero(tgrp == g) for g in tuniq}
        rng_t = np.random.default_rng(SEED + 92)
        tdeltas = []
        for _ in range(1000):
            drawn = rng_t.choice(tuniq, size=len(tuniq), replace=True)
            idx = np.concatenate([tg2i[g] for g in drawn])
            kk, ss = tk[idx], tsrc[idx]
            u_m, k_m, n_m, b_m = kk == "unknown", kk == "known", kk == "noise", kk != "noise"
            wu_m = u_m & (ss == "WCS Camera Traps")
            tdeltas.append(
                (
                    float((c_tout_arr[idx][u_m] == "unknown").mean())
                    - float((l_tout_arr[idx][u_m] == "unknown").mean())
                    if u_m.any()
                    else np.nan,
                    float((c_tout_arr[idx][wu_m] == "unknown").mean())
                    - float((l_tout_arr[idx][wu_m] == "unknown").mean())
                    if wu_m.any()
                    else np.nan,
                    float((c_tout_arr[idx][k_m] == "unknown").mean())
                    - float((l_tout_arr[idx][k_m] == "unknown").mean())
                    if k_m.any()
                    else np.nan,
                    float(f1_score(n_m, c_tout_arr[idx] == "noise", zero_division=0))
                    - float(f1_score(n_m, l_tout_arr[idx] == "noise", zero_division=0))
                    if n_m.any()
                    else np.nan,
                    float(roc_auc_score(u_m[b_m], tnov[idx][b_m]))
                    - float(roc_auc_score(u_m[b_m], l_tnov[idx][b_m]))
                    if b_m.any() and len(set(u_m[b_m])) > 1
                    else np.nan,
                )
            )
        tarr = np.asarray(tdeltas, dtype=float)
        u_t, k_t, n_t, b_t = tk == "unknown", tk == "known", tk == "noise", tk != "noise"
        wu_t = u_t & (tsrc == "WCS Camera Traps")
        paired_ci_vs_legacy["original_test"] = {
            "unknown_recall": {
                "legacy_cos_energy_zs": round(float((l_tout_arr[u_t] == "unknown").mean()), 4),
                "eb_knn_hybrid": round(float((c_tout_arr[u_t] == "unknown").mean()), 4),
                "delta": round(
                    float((c_tout_arr[u_t] == "unknown").mean())
                    - float((l_tout_arr[u_t] == "unknown").mean()),
                    4,
                ),
                "ci95_low": round(float(np.nanquantile(tarr[:, 0], 0.025)), 4),
                "ci95_high": round(float(np.nanquantile(tarr[:, 0], 0.975)), 4),
            },
            "wcs_unknown_recall": {
                "legacy_cos_energy_zs": round(float((l_tout_arr[wu_t] == "unknown").mean()), 4),
                "eb_knn_hybrid": round(float((c_tout_arr[wu_t] == "unknown").mean()), 4),
                "delta": round(
                    float((c_tout_arr[wu_t] == "unknown").mean())
                    - float((l_tout_arr[wu_t] == "unknown").mean()),
                    4,
                ),
                "ci95_low": round(float(np.nanquantile(tarr[:, 1], 0.025)), 4),
                "ci95_high": round(float(np.nanquantile(tarr[:, 1], 0.975)), 4),
            },
            "known_false_unknown_rate": {
                "legacy_cos_energy_zs": round(float((l_tout_arr[k_t] == "unknown").mean()), 4),
                "eb_knn_hybrid": round(float((c_tout_arr[k_t] == "unknown").mean()), 4),
                "delta": round(
                    float((c_tout_arr[k_t] == "unknown").mean())
                    - float((l_tout_arr[k_t] == "unknown").mean()),
                    4,
                ),
                "ci95_low": round(float(np.nanquantile(tarr[:, 2], 0.025)), 4),
                "ci95_high": round(float(np.nanquantile(tarr[:, 2], 0.975)), 4),
            },
            "noise_f1": {
                "legacy_cos_energy_zs": round(
                    float(f1_score(n_t, l_tout_arr == "noise", zero_division=0)), 4
                ),
                "eb_knn_hybrid": round(
                    float(f1_score(n_t, c_tout_arr == "noise", zero_division=0)), 4
                ),
                "delta": round(
                    float(f1_score(n_t, c_tout_arr == "noise", zero_division=0))
                    - float(f1_score(n_t, l_tout_arr == "noise", zero_division=0)),
                    4,
                ),
                "ci95_low": round(float(np.nanquantile(tarr[:, 3], 0.025)), 4),
                "ci95_high": round(float(np.nanquantile(tarr[:, 3], 0.975)), 4),
            },
            "unknown_auroc": {
                "legacy_cos_energy_zs": round(float(roc_auc_score(u_t[b_t], l_tnov[b_t])), 4),
                "eb_knn_hybrid": round(float(roc_auc_score(u_t[b_t], tnov[b_t])), 4),
                "delta": round(
                    float(roc_auc_score(u_t[b_t], tnov[b_t]))
                    - float(roc_auc_score(u_t[b_t], l_tnov[b_t])),
                    4,
                ),
                "ci95_low": round(float(np.nanquantile(tarr[:, 4], 0.025)), 4),
                "ci95_high": round(float(np.nanquantile(tarr[:, 4], 0.975)), 4),
            },
        }

    report = {
        "model": "BioCLIP-2 (ViT-L/14, TreeOfLife-200M) [full + MegaDetector v1000-larch crop] + L2 logistic + eb_knn_hybrid open-set",
        "validation_macro_f1": val_f1,
        "device": str(device),
        "classes": classes,
        "training_images": int(tr.sum()),
        "augmented_images": len(aug_labels),
        "provenance": bundle["provenance"],
        "calibration": calibration,
        "validation": val_metrics,
        "test": test_metrics,
        "by_source": by_src,
        "trailcam_holdouts": trailcam_holdouts,
        "paired_ci_vs_dinov2_small": paired_ci,
        "paired_ci_vs_bioclip2_legacy": paired_ci_vs_legacy,
    }
    (MODELS / "bioclip2_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== PRODUCTION BIOCLIP-2 (EB-KNN HYBRID, ORT PARITY) HELD-OUT TEST ===")
    print(json.dumps(test_metrics, indent=2))
    print("\n=== BY SOURCE (ORIGINAL 377 TEST) ===")
    print(json.dumps(by_src, indent=2))
    print("\n=== DISJOINT TRAIL-CAM HOLDOUTS ===")
    print(json.dumps(trailcam_holdouts, indent=2))
    print("\n=== PAIRED 95% GROUP-CLUSTERED CI VS LEGACY BIOCLIP-2 ===")
    print(json.dumps(paired_ci_vs_legacy, indent=2))


if __name__ == "__main__":
    main()
