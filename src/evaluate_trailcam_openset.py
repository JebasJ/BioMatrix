"""Diagnose and upgrade BioCLIP-2 open-set scoring for dark/partial trail-camera unknowns."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import joblib
import numpy as np
import torch
from PIL import ImageOps
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import DATA, MODELS, PROCESSED, ROOT, SEED
from .features import open_image
from .open_set import class_prototypes, unit_vectors
from .vision_bioclip import (
    BIOCLIP2_VISUAL_WEIGHTS,
    MEGADETECTOR_ONNX,
    MegaDetectorONNX,
    crop_animal,
    embed_bioclip2,
    load_bioclip2_visual,
    score_bioclip2_bundle,
)

HOLDOUT_DIR = DATA / "expansion/datasets/trailcam_holdout"
OUT_DIR = DATA / "expansion/experiments/trailcam_upgrade"
VISION_DIR = DATA / "expansion/experiments/vision_upgrade"


def _extract_holdout_features(
    rows: list[dict[str, Any]], device: torch.device
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run exact production ORT MegaDetector + pure-PyTorch BioCLIP-2 on all trailcam_holdout rows."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    det_cache = OUT_DIR / "ort_detections.json"
    emb_cache = OUT_DIR / "bioclip2_embeddings.npz"
    ids_expected = [r["id"] for r in rows]

    if det_cache.exists():
        dets = json.loads(det_cache.read_text())
        if all(k in dets for k in ids_expected):
            print(f"Loaded cached trail-cam ORT detections ({len(ids_expected)})", flush=True)
        else:
            dets = {}
    else:
        dets = {}

    if not dets:
        t0 = time.perf_counter()
        workers = 4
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
            for r in sub_rows:
                im = open_image(ROOT / r["local_path"])
                d = md.detect(im)
                box = d["top_animal_box"]
                area = max(0.0, (box[2] - box[0]) * (box[3] - box[1])) if box else 0.0
                local[r["id"]] = {
                    "max_animal_conf": round(float(d["max_animal_conf"]), 5),
                    "max_person_conf": round(float(d["max_person_conf"]), 5),
                    "max_vehicle_conf": round(float(d["max_vehicle_conf"]), 5),
                    "top_animal_box": box,
                    "top_animal_area": round(float(area), 5),
                }
            return local

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(worker, chunks):
                dets.update(part)
        det_cache.write_text(json.dumps(dets))
        print(
            f"Extracted ORT MegaDetector on {len(dets)} trail-cam images in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    if emb_cache.exists():
        z = np.load(emb_cache, allow_pickle=False)
        if list(z["ids"]) == ids_expected:
            print(f"Loaded cached trail-cam BioCLIP-2 embeddings ({len(ids_expected)})", flush=True)
            return dets, {k: z[k] for k in z.files}

    t0 = time.perf_counter()
    encoder = load_bioclip2_visual(device, BIOCLIP2_VISUAL_WEIGHTS)
    full_list, crop_list, contrast_crop_list = [], [], []
    for offset in range(0, len(rows), 32):
        chunk = rows[offset : offset + 32]
        imgs = [open_image(ROOT / r["local_path"]) for r in chunk]
        crops = [crop_animal(im, dets[r["id"]]) for im, r in zip(imgs, chunk, strict=True)]
        ac_crops = [ImageOps.autocontrast(cr, cutoff=1) for cr in crops]
        full_list.append(embed_bioclip2(encoder, imgs, device))
        crop_list.append(embed_bioclip2(encoder, crops, device))
        contrast_crop_list.append(embed_bioclip2(encoder, ac_crops, device))
    arrays = {
        "ids": np.array(ids_expected),
        "full": np.concatenate(full_list).astype(np.float32),
        "crop": np.concatenate(crop_list).astype(np.float32),
        "ac_crop": np.concatenate(contrast_crop_list).astype(np.float32),
    }
    np.savez_compressed(emb_cache, **arrays)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"Extracted BioCLIP-2 trail-cam embeddings in {time.perf_counter() - t0:.1f}s", flush=True
    )
    return dets, arrays


def _knn_dist(query: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
    sim = query @ ref.T
    kk = min(k, ref.shape[0])
    part = np.partition(sim, -kk, axis=1)[:, -kk:]
    return np.clip(1.0 - part.mean(axis=1), 0.0, 2.0).astype(np.float32)


def fit_oof_class_stats(
    tr_full: np.ndarray,
    tr_crop: np.ndarray,
    tr_fused: np.ndarray,
    tr_aug_fused: np.ndarray,
    tr_aug_indices_local: np.ndarray,
    tr_labels: np.ndarray,
    tr_kinds: np.ndarray,
    tr_groups: np.ndarray,
    classes: list[str],
    known_text: np.ndarray,
    generic_wildlife_text: np.ndarray,
) -> dict[str, Any]:
    """Compute leak-free, OOF-unbiased per-class (mu_c, sd_c) strictly on training known data."""
    n_classes = len(classes)
    tr_k_idx = np.flatnonzero(tr_kinds == "known")
    tr_y_idx = np.array([classes.index(tr_labels[i]) for i in tr_k_idx], dtype=int)

    # 1. Compute 5-fold group-OOF prototypes, exemplar kNN, and classifier energy on training known samples
    #    so per-class reference distributions have ZERO in-sample optimism!
    oof_knn3_crop = np.zeros(len(tr_k_idx), dtype=np.float64)
    oof_knn5_crop = np.zeros(len(tr_k_idx), dtype=np.float64)
    oof_knn3_fused = np.zeros(len(tr_k_idx), dtype=np.float64)
    oof_cos_crop = np.zeros(len(tr_k_idx), dtype=np.float64)
    oof_cos_fused = np.zeros(len(tr_k_idx), dtype=np.float64)
    oof_energy = np.zeros(len(tr_k_idx), dtype=np.float64)
    oof_msp_inv = np.zeros(len(tr_k_idx), dtype=np.float64)

    # Zero-shot text distances are never trained on train -> zero in-sample bias directly!
    zs_pred_dist = 1.0 - np.sum(tr_crop[tr_k_idx] * known_text[tr_y_idx], axis=1)
    zs_gap = (tr_crop[tr_k_idx] @ generic_wildlife_text.T).max(axis=1) - (
        tr_crop[tr_k_idx] @ known_text.T
    ).max(axis=1)

    # GroupKFold over ALL training rows (known + noise) so classifier OOF sees noise class too
    gkf = GroupKFold(n_splits=5)
    tr_targets_all = np.zeros((len(tr_labels), n_classes), dtype=np.float32)
    for i, lab in enumerate(tr_labels):
        if lab in classes:
            tr_targets_all[i, classes.index(lab)] = 1.0

    local_to_kpos = {int(gi): pos for pos, gi in enumerate(tr_k_idx)}

    for fit_i, chk_i in gkf.split(tr_fused, groups=tr_groups):
        fit_set = set(fit_i.tolist())
        # Include matching augmented views of fit rows only
        aug_keep = np.array([int(idx) in fit_set for idx in tr_aug_indices_local], dtype=bool)
        x_fit = np.vstack([tr_fused[fit_i], tr_aug_fused[aug_keep]])
        y_fit = np.concatenate([tr_labels[fit_i], tr_labels[tr_aug_indices_local[aug_keep]]])
        clf_f = LogisticRegression(C=5.0, class_weight=None, max_iter=600, random_state=SEED)
        clf_f.fit(x_fit, y_fit)
        fitted = list(clf_f.classes_)
        c_idx = [fitted.index(n) for n in classes]

        # Fold prototypes on known fit rows (fallback to global class prototype if a rare class has 0 fit rows)
        fit_known = fit_i[tr_kinds[fit_i] == "known"]
        p_crop = np.zeros((n_classes, tr_crop.shape[1]), dtype=np.float32)
        p_fused = np.zeros((n_classes, tr_fused.shape[1]), dtype=np.float32)
        for c in range(n_classes):
            m = fit_known[tr_targets_all[fit_known, c] > 0]
            if not len(m):
                m = tr_k_idx[tr_y_idx == c]
            p_crop[c] = unit_vectors(tr_crop[m].mean(axis=0, keepdims=True))[0]
            p_fused[c] = unit_vectors(tr_fused[m].mean(axis=0, keepdims=True))[0]

        chk_known = [i for i in chk_i if tr_kinds[i] == "known"]
        if not chk_known:
            continue
        chk_arr = np.array(chk_known, dtype=int)
        logits = clf_f.decision_function(tr_fused[chk_arr])[:, c_idx]
        probs = clf_f.predict_proba(tr_fused[chk_arr])[:, c_idx]
        en = -logsumexp(logits, axis=1)
        msp = 1.0 - probs.max(axis=1)
        cc = np.clip(1.0 - (tr_crop[chk_arr] @ p_crop.T).max(axis=1), 0.0, 1.0)
        cf = np.clip(1.0 - (tr_fused[chk_arr] @ p_fused.T).max(axis=1), 0.0, 1.0)
        k3c = _knn_dist(tr_crop[chk_arr], tr_crop[fit_known], 3)
        k5c = _knn_dist(tr_crop[chk_arr], tr_crop[fit_known], 5)
        k3f = _knn_dist(tr_fused[chk_arr], tr_fused[fit_known], 3)
        for j, gi in enumerate(chk_known):
            pos = local_to_kpos[int(gi)]
            oof_knn3_crop[pos] = k3c[j]
            oof_knn5_crop[pos] = k5c[j]
            oof_knn3_fused[pos] = k3f[j]
            oof_cos_crop[pos] = cc[j]
            oof_cos_fused[pos] = cf[j]
            oof_energy[pos] = en[j]
            oof_msp_inv[pos] = msp[j]

    signals = {
        "knn3_crop": oof_knn3_crop,
        "knn5_crop": oof_knn5_crop,
        "knn3_fused": oof_knn3_fused,
        "cos_crop": oof_cos_crop,
        "cos_fused": oof_cos_fused,
        "energy": oof_energy,
        "msp_inv": oof_msp_inv,
        "zs_pred_dist": zs_pred_dist,
        "zs_gap": zs_gap,
    }
    stats: dict[str, Any] = {"global": {}, "by_class": {}}
    for sname, vals in signals.items():
        g_mu = float(vals.mean())
        g_sd = float(vals.std()) + 1e-6
        stats["global"][sname] = [g_mu, g_sd]
        per_c = []
        for c in range(n_classes):
            m = tr_y_idx == c
            n = int(m.sum())
            per_c.append(
                {
                    "n": n,
                    "mean": float(vals[m].mean()) if n else g_mu,
                    "var": float(vals[m].var()) if n else g_sd**2,
                }
            )
        stats["by_class"][sname] = per_c
    return stats


def eb_zscore(
    values: np.ndarray,
    pred_cls: np.ndarray,
    stats: dict[str, Any],
    signal_name: str,
    prior_m: float = 8.0,
) -> np.ndarray:
    g_mu, g_sd = stats["global"][signal_name]
    if prior_m >= 1e9:
        return ((values - g_mu) / g_sd).astype(np.float32)
    by_c = stats["by_class"][signal_name]
    out = np.empty(len(values), dtype=np.float64)
    for c_id, info in enumerate(by_c):
        m = pred_cls == c_id
        if not m.any():
            continue
        n = info["n"]
        mu_c = (n * info["mean"] + prior_m * g_mu) / (n + prior_m)
        sd_c = float(np.sqrt((n * info["var"] + prior_m * (g_sd**2)) / (n + prior_m)))
        out[m] = (values[m] - mu_c) / max(sd_c, 1e-6)
    return out.astype(np.float32)


def extract_raw_signals(
    bundle: dict[str, Any],
    proto_crop: np.ndarray,
    ref_crop: np.ndarray,
    ref_fused: np.ndarray,
    full_u: np.ndarray,
    crop_u: np.ndarray,
) -> dict[str, np.ndarray]:
    fused = unit_vectors(np.hstack([full_u, crop_u]))
    clf = bundle["classifier"]
    classes = bundle["classes"]
    fitted = list(clf.classes_)
    c_idx = [fitted.index(n) for n in classes]
    e_idx = fitted.index("__empty__")
    all_p = clf.predict_proba(fused)
    all_l = clf.decision_function(fused)
    probs = all_p[:, c_idx].astype(np.float32)
    p_empty = all_p[:, e_idx].astype(np.float32)
    logits = all_l[:, c_idx].astype(np.float32)
    pred_cls = probs.argmax(axis=1)

    knn3_crop = _knn_dist(crop_u, ref_crop, 3)
    knn5_crop = _knn_dist(crop_u, ref_crop, 5)
    knn3_fused = _knn_dist(fused, ref_fused, 3)
    cos_crop = np.clip(1.0 - (crop_u @ proto_crop.T).max(axis=1), 0.0, 1.0)
    cos_fused = np.clip(1.0 - (fused @ bundle["prototypes"].T).max(axis=1), 0.0, 1.0)
    energy = -logsumexp(logits, axis=1)
    msp_inv = 1.0 - probs.max(axis=1)
    zs_pred_dist = 1.0 - np.sum(crop_u * bundle["known_text"][pred_cls], axis=1)
    zs_gap = (crop_u @ bundle["generic_wildlife_text"].T).max(axis=1) - (
        crop_u @ bundle["known_text"].T
    ).max(axis=1)
    return {
        "probs": probs,
        "p_empty": p_empty,
        "pred_cls": pred_cls,
        "knn3_crop": knn3_crop,
        "knn5_crop": knn5_crop,
        "knn3_fused": knn3_fused,
        "cos_crop": cos_crop,
        "cos_fused": cos_fused,
        "energy": energy,
        "msp_inv": msp_inv,
        "zs_pred_dist": zs_pred_dist,
        "zs_gap": zs_gap,
    }


def calibrate_policy(
    cal_sig: dict[str, np.ndarray],
    cal_md: np.ndarray,
    cal_kinds: np.ndarray,
    cal_sources: np.ndarray,
    oof_stats: dict[str, Any],
    weights: dict[str, float],
    prior_m: float,
    *,
    max_fuk: float = 0.12,
    margin: float = 0.05,
) -> dict[str, Any]:
    """Calibrate noise blend and open-set threshold strictly on calibration split."""
    # Noise blend calibration
    is_noise = cal_kinds == "noise"
    best_n = (-1.0, -1.0, 0.15, 0.88)
    for alpha in (0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.0):
        sc = alpha * cal_sig["p_empty"] + (1.0 - alpha) * (1.0 - cal_md)
        for thr in np.linspace(0.30, 0.96, 34):
            pred = sc >= thr
            if float(pred[~is_noise].mean()) > 0.025:
                continue
            f1 = float(f1_score(is_noise, pred, zero_division=0))
            rec = float(pred[is_noise].mean()) if is_noise.any() else 0.0
            if (f1, rec) > (best_n[0], best_n[1]):
                best_n = (f1, rec, float(alpha), float(thr))
    alpha_e, noise_thr = best_n[2], round(best_n[3], 4)
    cal_noise = alpha_e * cal_sig["p_empty"] + (1.0 - alpha_e) * (1.0 - cal_md)
    cal_noise_pred = cal_noise >= noise_thr

    raw = np.zeros(len(cal_kinds), dtype=np.float64)
    for k, w in weights.items():
        if w != 0:
            raw += w * eb_zscore(cal_sig[k], cal_sig["pred_cls"], oof_stats, k, prior_m=prior_m)

    kn = cal_kinds == "known"
    un = cal_kinds == "unknown"
    bio = cal_kinds != "noise"
    low = float(np.quantile(raw[kn], 0.20))
    high = max(float(np.quantile(raw[un], 0.85)), low + 1e-4)
    nov = np.clip((raw - low) / (high - low), 0.0, 1.0)

    # Select threshold maximizing balanced unknown recall across sources + macro F1,
    # strictly respecting max_fuk on BOTH overall knowns AND each source's knowns!
    wcs_bio = bio & np.char.startswith(cal_sources.astype(str), "WCS")
    inat_bio = bio & (cal_sources == "iNaturalist")
    best_obj, best_thr = -1.0, float(np.quantile(nov[kn], 0.88))
    for thr in np.linspace(0.20, 0.88, 69):
        unk_flag = (nov >= thr + margin) & (~cal_noise_pred)
        fuk_all = float(unk_flag[kn].mean())
        if fuk_all > max_fuk:
            continue
        fuk_wcs = float(unk_flag[kn & wcs_bio].mean()) if (kn & wcs_bio).any() else 0.0
        fuk_inat = float(unk_flag[kn & inat_bio].mean()) if (kn & inat_bio).any() else 0.0
        if fuk_wcs > max_fuk + 0.03 or fuk_inat > max_fuk + 0.03:
            continue
        f1_all = float(f1_score(un[bio], unk_flag[bio], average="macro", zero_division=0))
        rec_wcs = float(unk_flag[un & wcs_bio].mean()) if (un & wcs_bio).any() else 0.0
        rec_inat = float(unk_flag[un & inat_bio].mean()) if (un & inat_bio).any() else 0.0
        obj = 0.5 * f1_all + 0.25 * rec_wcs + 0.25 * rec_inat
        if obj > best_obj:
            best_obj, best_thr = obj, float(thr)

    return {
        "weights": weights,
        "prior_m": prior_m,
        "alpha_classifier_empty": alpha_e,
        "noise_threshold": noise_thr,
        "novelty_low": low,
        "novelty_high": high,
        "novelty_threshold": round(best_thr, 4),
        "ambiguous_margin": margin,
        "cal_auroc_all": round(float(roc_auc_score(un[bio], nov[bio])), 4),
        "cal_auroc_wcs": round(float(roc_auc_score(un[wcs_bio], nov[wcs_bio])), 4)
        if wcs_bio.any()
        else None,
        "cal_auroc_inat": round(float(roc_auc_score(un[inat_bio], nov[inat_bio])), 4)
        if inat_bio.any()
        else None,
        "cal_obj": round(best_obj, 4),
    }


def apply_policy(
    sig: dict[str, np.ndarray],
    md_conf: np.ndarray,
    oof_stats: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alpha_e = float(policy["alpha_classifier_empty"])
    noise_score = (alpha_e * sig["p_empty"] + (1.0 - alpha_e) * (1.0 - md_conf)).astype(np.float32)
    raw = np.zeros(len(md_conf), dtype=np.float64)
    for k, w in policy["weights"].items():
        if w != 0:
            raw += w * eb_zscore(
                sig[k], sig["pred_cls"], oof_stats, k, prior_m=float(policy["prior_m"])
            )
    nov = np.clip(
        (raw - policy["novelty_low"]) / max(1e-6, policy["novelty_high"] - policy["novelty_low"]),
        0.0,
        1.0,
    ).astype(np.float32)
    thr = float(policy["novelty_threshold"])
    margin = float(policy["ambiguous_margin"])
    nthr = float(policy["noise_threshold"])
    outcomes = np.array(
        [
            "noise"
            if ns >= nthr
            else "ambiguous"
            if abs(float(nv) - thr) < margin
            else "unknown"
            if float(nv) >= thr
            else "known"
            for nv, ns in zip(nov, noise_score, strict=True)
        ]
    )
    return noise_score, nov, outcomes


def score_original_test(probs, nov, outcomes, targets, kinds, sources) -> dict[str, Any]:
    kn, un, ns, bio = kinds == "known", kinds == "unknown", kinds == "noise", kinds != "noise"
    wcs = sources == "WCS Camera Traps"
    inat = sources == "iNaturalist"
    active = targets[kn].sum(0) > 0
    pred = np.eye(targets.shape[1], dtype=bool)[probs[kn].argmax(1)]
    return {
        "known_top1": round(float(targets[kn][np.arange(kn.sum()), probs[kn].argmax(1)].mean()), 4),
        "known_macro_f1": round(
            float(
                f1_score(targets[kn][:, active], pred[:, active], average="macro", zero_division=0)
            ),
            4,
        ),
        "unknown_auroc": round(float(roc_auc_score(un[bio], nov[bio])), 4),
        "unknown_recall": round(float((outcomes[un] == "unknown").mean()), 4),
        "known_false_unknown": round(float((outcomes[kn] == "unknown").mean()), 4),
        "noise_recall": round(float((outcomes[ns] == "noise").mean()), 4),
        "noise_f1": round(float(f1_score(ns, outcomes == "noise", zero_division=0)), 4),
        "wcs_auroc": round(float(roc_auc_score(un[bio & wcs], nov[bio & wcs])), 4),
        "wcs_unknown_recall": round(float((outcomes[un & wcs] == "unknown").mean()), 4),
        "wcs_unknown_hits": f"{int((outcomes[un & wcs] == 'unknown').sum())}/{int((un & wcs).sum())}",
        "wcs_known_fuk": round(float((outcomes[kn & wcs] == "unknown").mean()), 4),
        "inat_auroc": round(float(roc_auc_score(un[bio & inat], nov[bio & inat])), 4),
        "inat_unknown_recall": round(float((outcomes[un & inat] == "unknown").mean()), 4),
        "inat_known_fuk": round(float((outcomes[kn & inat] == "unknown").mean()), 4),
    }


def score_trailcam_cohort(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    nov: np.ndarray,
    outcomes: np.ndarray,
    dets: dict[str, Any],
    classes: list[str],
) -> dict[str, Any]:
    kinds = np.array([r["kind"] for r in rows])
    kn, un, ns, bio = kinds == "known", kinds == "unknown", kinds == "noise", kinds != "noise"
    is_dark = np.array([bool(r.get("is_dark")) for r in rows])
    is_ir = np.array([bool(r.get("is_ir_gray")) for r in rows])
    is_partial = np.array(
        [
            dets[r["id"]]["top_animal_area"] < 0.08 or dets[r["id"]]["max_animal_conf"] < 0.70
            for r in rows
        ]
    )
    out: dict[str, Any] = {
        "n_total": len(rows),
        "n_unknown": int(un.sum()),
        "n_known": int(kn.sum()),
        "n_noise": int(ns.sum()),
        "unknown_recall": round(float((outcomes[un] == "unknown").mean()), 4) if un.any() else None,
        "unknown_hits": f"{int((outcomes[un] == 'unknown').sum())}/{int(un.sum())}",
        "unknown_false_known": round(float((outcomes[un] == "known").mean()), 4)
        if un.any()
        else None,
        "unknown_abstain_or_flag": round(
            float(np.isin(outcomes[un], ["unknown", "ambiguous"]).mean()), 4
        )
        if un.any()
        else None,
        "dark_unknown_n": int((un & is_dark).sum()),
        "dark_unknown_recall": round(float((outcomes[un & is_dark] == "unknown").mean()), 4)
        if (un & is_dark).any()
        else None,
        "ir_unknown_n": int((un & is_ir).sum()),
        "ir_unknown_recall": round(float((outcomes[un & is_ir] == "unknown").mean()), 4)
        if (un & is_ir).any()
        else None,
        "partial_unknown_n": int((un & is_partial).sum()),
        "partial_unknown_recall": round(float((outcomes[un & is_partial] == "unknown").mean()), 4)
        if (un & is_partial).any()
        else None,
        "noise_recall": round(float((outcomes[ns] == "noise").mean()), 4) if ns.any() else None,
        "noise_f1": round(float(f1_score(ns, outcomes == "noise", zero_division=0)), 4)
        if ns.any()
        else None,
        "outcomes": dict(Counter(outcomes.tolist())),
    }
    if kn.any():
        k_hits = [classes[int(probs[i].argmax())] in rows[i]["labels"] for i in np.flatnonzero(kn)]
        out["known_top1"] = round(float(np.mean(k_hits)), 4)
        out["known_false_unknown"] = round(float((outcomes[kn] == "unknown").mean()), 4)
        out["unknown_auroc"] = (
            round(float(roc_auc_score(un[bio], nov[bio])), 4) if un.any() else None
        )
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_rows = [
        json.loads(l) for l in (PROCESSED / "bioclip2_index.jsonl").read_text().splitlines()
    ]
    classes = json.loads((MODELS / "bioclip2_metrics.json").read_text())["classes"]
    bundle = joblib.load(MODELS / "bioclip2.joblib")

    orig_emb = np.load(VISION_DIR / "ort_bioclip2_embeddings.npz", allow_pickle=False)
    orig_dets = json.loads((VISION_DIR / "ort_detections.json").read_text())

    splits = np.array([r["split"] for r in orig_rows])
    kinds = np.array([r["kind"] for r in orig_rows])
    sources = np.array([r["source"] for r in orig_rows])
    groups = np.array([r["group_id"] for r in orig_rows])
    targets = np.array(
        [[float(c in r["labels"]) for c in classes] for r in orig_rows], dtype=np.float32
    )
    labels = np.array([r["labels"][0] if r["kind"] == "known" else "__empty__" for r in orig_rows])
    orig_md = np.array([orig_dets[r["id"]]["max_animal_conf"] for r in orig_rows], dtype=np.float32)

    tr, va, te = splits == "train", splits == "validation", splits == "test"
    tr_idx = np.flatnonzero(tr)
    global_to_tr_local = {int(g): l for l, g in enumerate(tr_idx)}
    aug_local = np.array(
        [global_to_tr_local[int(g)] for g in orig_emb["train_aug_indices"]], dtype=int
    )

    full_u = unit_vectors(orig_emb["full"])
    crop_u = unit_vectors(orig_emb["crop"])
    fused_u = unit_vectors(np.hstack([full_u, crop_u]))
    aug_fused_u = unit_vectors(
        np.hstack(
            [unit_vectors(orig_emb["train_aug_full"]), unit_vectors(orig_emb["train_aug_crop"])]
        )
    )
    proto_crop = class_prototypes(crop_u[tr & (kinds == "known")], targets[tr & (kinds == "known")])

    print("Fitting 5-fold group-OOF per-class reference distributions on train...", flush=True)
    oof_stats = fit_oof_class_stats(
        full_u[tr],
        crop_u[tr],
        fused_u[tr],
        aug_fused_u,
        aug_local,
        labels[tr],
        kinds[tr],
        groups[tr],
        classes,
        bundle["known_text"],
        bundle["generic_wildlife_text"],
    )

    # Load and encode ALL new strictly disjoint trail-cam cohorts!
    tc_rows = [json.loads(l) for l in (HOLDOUT_DIR / "manifest.jsonl").read_text().splitlines()]
    tc_dets, tc_emb = _extract_holdout_features(tc_rows, device)
    tc_full = unit_vectors(tc_emb["full"])
    tc_crop = unit_vectors(tc_emb["crop"])
    tc_ac_crop = unit_vectors(tc_emb["ac_crop"])
    tc_md = np.array([tc_dets[r["id"]]["max_animal_conf"] for r in tc_rows], dtype=np.float32)
    tc_cohorts = np.array([r["cohort"] for r in tc_rows])

    # Baseline: ALWAYS use the exact bc773f3 legacy cos_energy_zs scorer (reconstructed
    # deterministically if models/bioclip2.joblib has already been upgraded to eb_knn_hybrid).
    if bundle["calibration"].get("novelty_method") == "cos_energy_zs":
        legacy_bundle = bundle
    else:
        from .train_bioclip2 import build_legacy_cos_energy_zs_bundle

        legacy_bundle = build_legacy_cos_energy_zs_bundle(
            bundle["classifier"],
            classes,
            bundle["prototypes"],
            bundle["known_text"],
            bundle["generic_wildlife_text"],
            bundle["empty_bg_basis"],
            crop_u,
            fused_u,
            orig_md,
            tr,
            va,
            kinds,
            targets,
            bundle.get("provenance", {}),
        )
    assert legacy_bundle["calibration"]["novelty_method"] == "cos_energy_zs"
    base_tp, _, base_tnov, base_tout = score_bioclip2_bundle(
        legacy_bundle, full_u[te], crop_u[te], orig_md[te]
    )
    base_orig_test = score_original_test(
        base_tp, base_tnov, np.array(base_tout), targets[te], kinds[te], sources[te]
    )

    base_tc = {}
    for cname in sorted(set(tc_cohorts.tolist())):
        m = tc_cohorts == cname
        p, _, nov, out = score_bioclip2_bundle(legacy_bundle, tc_full[m], tc_crop[m], tc_md[m])
        base_tc[cname] = score_trailcam_cohort(
            [tc_rows[i] for i in np.flatnonzero(m)], p, nov, np.array(out), tc_dets, classes
        )

    print("\n=== LEGACY bc773f3 BASELINE (cos_energy_zs bioclip2) ===")
    print("Original Test (377):", json.dumps(base_orig_test))
    for cname, sc in base_tc.items():
        print(f"Disjoint {cname:14s}:", json.dumps(sc))

    # Extract signals for validation, test, and trailcam cohorts (using ONLY train known exemplars!)
    ref_crop = crop_u[tr & (kinds == "known")]
    ref_fused = fused_u[tr & (kinds == "known")]
    va_sig = extract_raw_signals(bundle, proto_crop, ref_crop, ref_fused, full_u[va], crop_u[va])
    te_sig = extract_raw_signals(bundle, proto_crop, ref_crop, ref_fused, full_u[te], crop_u[te])
    tc_sig_all = extract_raw_signals(bundle, proto_crop, ref_crop, ref_fused, tc_full, tc_crop)
    tc_sig_ac = extract_raw_signals(bundle, proto_crop, ref_crop, ref_fused, tc_full, tc_ac_crop)

    def slice_sig(s: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[mask] for k, v in s.items()}

    # Extra disjoint WCS validation slice (strictly disjoint from original val, test, AND wcs_holdout!)
    ev_mask = tc_cohorts == "wcs_extra_val"
    ev_rows = [tc_rows[i] for i in np.flatnonzero(ev_mask)]
    ev_sig = slice_sig(tc_sig_all, ev_mask)
    ev_kinds = np.array([r["kind"] for r in ev_rows])
    ev_sources = np.array(["WCS Camera Traps"] * len(ev_rows))
    ev_md = tc_md[ev_mask]

    comb_val_sig = {k: np.concatenate([va_sig[k], ev_sig[k]]) for k in va_sig}
    comb_val_md = np.concatenate([orig_md[va], ev_md])
    comb_val_kinds = np.concatenate([kinds[va], ev_kinds])
    comb_val_sources = np.concatenate([sources[va], ev_sources])

    # Candidate weight / EB shrinkage grid evaluated STRICTLY on calibration splits!
    weight_configs = {
        "eb_knn3c_knn3f_en_zs": (
            5.0,
            {"knn3_crop": 0.35, "knn3_fused": 0.25, "energy": 0.25, "zs_pred_dist": 0.15},
        ),
        "eb_knn5c_knn3f_en_zs": (
            5.0,
            {"knn5_crop": 0.35, "knn3_fused": 0.25, "energy": 0.25, "zs_pred_dist": 0.15},
        ),
        "eb_knn3c_cosc_en_zs": (
            5.0,
            {
                "knn3_crop": 0.30,
                "knn3_fused": 0.20,
                "cos_crop": 0.15,
                "energy": 0.20,
                "zs_pred_dist": 0.15,
            },
        ),
        "eb_knn3c_heavy": (5.0, {"knn3_crop": 0.55, "energy": 0.25, "zs_pred_dist": 0.20}),
        "eb_cos_fused_energy_zs": (
            8.0,
            {"cos_crop": 0.20, "cos_fused": 0.40, "energy": 0.25, "zs_pred_dist": 0.15},
        ),
        "global_no_eb": (
            1e12,
            {"cos_crop": 0.40, "cos_fused": 0.20, "energy": 0.25, "zs_pred_dist": 0.15},
        ),
    }

    cand_reports: dict[str, Any] = {}
    for cal_mode, (csig, cmd, ck, csrc) in (
        ("orig_val_only", (va_sig, orig_md[va], kinds[va], sources[va])),
        (
            "orig_val_plus_wcs_extra_val",
            (comb_val_sig, comb_val_md, comb_val_kinds, comb_val_sources),
        ),
    ):
        for wname, (pm, wdict) in weight_configs.items():
            pol = calibrate_policy(
                csig, cmd, ck, csrc, oof_stats, wdict, prior_m=pm, max_fuk=0.11, margin=0.04
            )
            _, t_nov, t_out = apply_policy(te_sig, orig_md[te], oof_stats, pol)
            t_score = score_original_test(
                te_sig["probs"], t_nov, t_out, targets[te], kinds[te], sources[te]
            )
            tc_scores = {}
            for cname in sorted(set(tc_cohorts.tolist())):
                if cname == "wcs_extra_val":
                    continue
                m = tc_cohorts == cname
                _, c_nov, c_out = apply_policy(slice_sig(tc_sig_all, m), tc_md[m], oof_stats, pol)
                tc_scores[cname] = score_trailcam_cohort(
                    [tc_rows[i] for i in np.flatnonzero(m)],
                    tc_sig_all["probs"][m],
                    c_nov,
                    c_out,
                    tc_dets,
                    classes,
                )
            # Also check autocontrast crop on dark frames of wcs_holdout
            m_wh = tc_cohorts == "wcs_holdout"
            _, c_nov_ac, c_out_ac = apply_policy(
                slice_sig(tc_sig_ac, m_wh), tc_md[m_wh], oof_stats, pol
            )
            tc_scores["wcs_holdout_autocontrast"] = score_trailcam_cohort(
                [tc_rows[i] for i in np.flatnonzero(m_wh)],
                tc_sig_ac["probs"][m_wh],
                c_nov_ac,
                c_out_ac,
                tc_dets,
                classes,
            )
            key = f"{cal_mode}__{wname}"
            cand_reports[key] = {
                "policy": pol,
                "original_test": t_score,
                "trailcam_holdouts": tc_scores,
            }

    print("\n=== CANDIDATE COMPARISON (STRICTLY VALIDATION-CALIBRATED) ===")
    for key, rep in cand_reports.items():
        p = rep["policy"]
        t = rep["original_test"]
        wh = rep["trailcam_holdouts"]["wcs_holdout"]
        print(
            f"\n[{key}] cal_obj={p['cal_obj']:.4f} (cal_auroc={p['cal_auroc_all']:.4f} wcs={p['cal_auroc_wcs']})"
        )
        print(
            f"  ORIG TEST: top1={t['known_top1']} f1={t['known_macro_f1']} auroc={t['unknown_auroc']} "
            f"urec={t['unknown_recall']} fuk={t['known_false_unknown']} nf1={t['noise_f1']} | "
            f"WCS_rec={t['wcs_unknown_hits']} ({t['wcs_unknown_recall']}) WCS_fuk={t['wcs_known_fuk']} | "
            f"iNat_rec={t['inat_unknown_recall']} iNat_fuk={t['inat_known_fuk']}"
        )
        print(
            f"  WCS_HOLD : unk_rec={wh['unknown_hits']} ({wh['unknown_recall']}) dark={wh['dark_unknown_recall']} "
            f"ir={wh['ir_unknown_recall']} partial={wh['partial_unknown_recall']} "
            f"auroc={wh.get('unknown_auroc')} kn_top1={wh.get('known_top1')} kn_fuk={wh.get('known_false_unknown')} nf1={wh['noise_f1']}"
        )
        ood = rep["trailcam_holdouts"].get("wcs_cross_region_ood", {})
        if ood:
            print(
                f"  CROSS_OOD: unk_rec={ood['unknown_hits']} ({ood['unknown_recall']}) dark={ood['dark_unknown_recall']} nf1={ood['noise_f1']}"
            )

    best_orig_val = max(
        (k for k in cand_reports if k.startswith("orig_val_only__")),
        key=lambda k: cand_reports[k]["policy"]["cal_obj"],
    )
    best_comb_val = max(
        (k for k in cand_reports if k.startswith("orig_val_plus_wcs_extra_val__")),
        key=lambda k: cand_reports[k]["policy"]["cal_obj"],
    )
    print(f"\nStrict validation winner (orig_val_only): {best_orig_val}")
    print(f"Strict validation winner (orig_val + wcs_extra_val): {best_comb_val}")

    report = {
        "baseline_bc773f3": {"original_test": base_orig_test, "trailcam_holdouts": base_tc},
        "best_orig_val_only": best_orig_val,
        "best_orig_plus_wcs_val": best_comb_val,
        "candidates": cand_reports,
    }
    (OUT_DIR / "openset_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Wrote:", OUT_DIR / "openset_report.json", flush=True)


if __name__ == "__main__":
    main()
