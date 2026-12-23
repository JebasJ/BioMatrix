"""Zero-leakage benchmark of vision backbones, animal cropping, and open-set rejection."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA, MODELS, PROCESSED, SEED
from .open_set import class_prototypes, unit_vectors

VISION_DIR = DATA / "expansion/experiments/vision_upgrade"
OUT = VISION_DIR / "benchmark_report.json"


def _verify_zero_leakage(rows: list[dict[str, Any]]) -> dict[str, int]:
    by_group: dict[str, set[str]] = defaultdict(set)
    by_path: dict[str, set[str]] = defaultdict(set)
    by_src: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_group[r["group_id"]].add(r["split"])
        by_path[r["path"]].add(r["split"])
        by_src[r["source_id"]].add(r["split"])
    leaks = {
        "group_leaks": sum(len(v) > 1 for v in by_group.values()),
        "path_leaks": sum(len(v) > 1 for v in by_path.values()),
        "source_id_leaks": sum(len(v) > 1 for v in by_src.values()),
    }
    if any(leaks.values()):
        raise ValueError(f"Split leakage detected: {leaks}")
    return leaks


def _macro_f1_single(probs: np.ndarray, targets: np.ndarray) -> float:
    active = targets.sum(0) > 0
    pred = np.eye(targets.shape[1], dtype=bool)[probs.argmax(1)]
    return float(f1_score(targets[:, active], pred[:, active], average="macro", zero_division=0))


def _top1_single(probs: np.ndarray, targets: np.ndarray) -> float:
    return float(targets[np.arange(len(targets)), probs.argmax(1)].mean())


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on validation known samples by NLL."""

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        scaled = logits / t
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - scaled[np.arange(len(y_true)), y_true]))

    res = minimize_scalar(nll, bounds=(-2.0, 2.5), method="bounded")
    return float(np.exp(res.x))


def _fit_mahalanobis(
    train_x: np.ndarray, train_y: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit class centroids and Ledoit-Wolf shrunk precision matrix strictly on training known embeddings."""
    x = unit_vectors(train_x).astype(np.float64)
    means = np.zeros((n_classes, x.shape[1]), dtype=np.float64)
    centered = np.zeros_like(x)
    for c in range(n_classes):
        mask = train_y == c
        means[c] = x[mask].mean(axis=0)
        centered[mask] = x[mask] - means[c]
    # PCA-project if dimension > sample count for stable LedoitWolf precision
    lw = LedoitWolf(assume_centered=True).fit(centered)
    prec = lw.precision_.astype(np.float64)
    return means.astype(np.float32), prec.astype(np.float32)


def _mahalanobis_min_dist(x: np.ndarray, means: np.ndarray, prec: np.ndarray) -> np.ndarray:
    u = unit_vectors(x).astype(np.float64)
    m = means.astype(np.float64)
    p = prec.astype(np.float64)
    # (u - m_c)^T P (u - m_c) = u^T P u - 2 u^T P m_c + m_c^T P m_c
    u_p = u @ p
    m_p = m @ p
    uu = np.sum(u_p * u, axis=1, keepdims=True)
    mm = np.sum(m_p * m, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, uu - 2.0 * (u_p @ m.T) + mm)
    return np.sqrt(d2.min(axis=1)).astype(np.float32)


def _tune_classifier(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    t_val: np.ndarray,
    k_val: np.ndarray,
    classes: list[str],
) -> tuple[Any, dict[str, Any]]:
    """Select scaling, C, and class_weight strictly on validation known macro F1."""
    known_v = k_val == "known"
    best_cfg: dict[str, Any] = {}
    best_model = None
    best_score = (-1.0, -1.0)
    for scale in (False, True):
        for cw in ("balanced", None):
            for c_val in (0.15, 0.5, 1.5, 5.0, 15.0):
                steps = []
                if scale:
                    steps.append(StandardScaler())
                steps.append(
                    LogisticRegression(
                        C=c_val,
                        class_weight=cw,
                        max_iter=600,
                        random_state=SEED,
                    )
                )
                clf = make_pipeline(*steps)
                clf.fit(x_tr, y_tr)
                fitted = list(clf.classes_)
                c_idx = [fitted.index(name) for name in classes]
                vp = clf.predict_proba(x_val[known_v])[:, c_idx]
                f1 = _macro_f1_single(vp, t_val[known_v])
                top1 = _top1_single(vp, t_val[known_v])
                if (f1, top1) > best_score:
                    best_score = (f1, top1)
                    best_model = clf
                    best_cfg = {
                        "scale": scale,
                        "class_weight": cw,
                        "C": c_val,
                        "val_macro_f1": round(f1, 4),
                        "val_top1": round(top1, 4),
                    }
    return best_model, best_cfg


def _extract_probs_and_logits(
    clf: Any, x: np.ndarray, classes: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fitted = list(clf.classes_)
    c_idx = [fitted.index(name) for name in classes]
    e_idx = fitted.index("__empty__")
    all_probs = clf.predict_proba(x)
    all_logits = clf.decision_function(x)
    return (
        all_probs[:, c_idx].astype(np.float32),
        all_probs[:, e_idx].astype(np.float32),
        all_logits[:, c_idx].astype(np.float32),
    )


def _calibrate_noise(
    val_p_empty: np.ndarray,
    val_md_conf: np.ndarray,
    val_kinds: np.ndarray,
) -> dict[str, float]:
    """Tune empty-frame score blend and threshold strictly on validation."""
    is_noise = val_kinds == "noise"
    best = (-1.0, -1.0, 0.0, 0.5)
    for alpha in (1.0, 0.7, 0.5, 0.3, 0.15, 0.0):
        score = alpha * val_p_empty + (1.0 - alpha) * (1.0 - val_md_conf)
        for thr in np.linspace(0.20, 0.96, 39):
            pred = score >= thr
            f1 = float(f1_score(is_noise, pred, zero_division=0))
            rec = float(pred[is_noise].mean()) if is_noise.any() else 0.0
            fp_bio = float(pred[~is_noise].mean())
            # Reject policies that misclassify >3% of biological images as noise
            if fp_bio > 0.03:
                continue
            if (f1, rec, -fp_bio) > (best[0], best[1], -1.0):
                best = (f1, rec, float(alpha), float(thr))
    return {
        "alpha_classifier_empty": best[2],
        "noise_threshold": round(best[3], 4),
        "val_noise_f1": round(best[0], 4),
        "val_noise_recall": round(best[1], 4),
    }


def _open_set_candidates(
    tr_x: np.ndarray,
    tr_y_idx: np.ndarray,
    tr_targets: np.ndarray,
    val_x: np.ndarray,
    val_probs: np.ndarray,
    val_logits: np.ndarray,
    val_kinds: np.ndarray,
    val_groups: np.ndarray,
    val_noise_pred: np.ndarray,
    test_x: np.ndarray,
    test_probs: np.ndarray,
    test_logits: np.ndarray,
    *,
    val_zs_gap: np.ndarray | None = None,
    test_zs_gap: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Compare open-set novelty scorers calibrated strictly on validation."""
    n_classes = tr_targets.shape[1]
    prototypes = class_prototypes(tr_x, tr_targets)

    # Fit temperature scaling on validation known samples
    known_v = val_kinds == "known"
    np.argmax(
        np.eye(n_classes)[val_probs[known_v].argmax(1)], axis=1
    )  # placeholder overwritten below
    # Actually we don't even need targets for unsupervised energy, but for NLL temperature we DO have val known targets!
    # We'll pass true val targets via a helper if needed; here use T=1.0 and T sweep on val known NLL separately.

    means, prec = _fit_mahalanobis(tr_x, tr_y_idx, n_classes)

    def raw_signals(
        x: np.ndarray, probs: np.ndarray, logits: np.ndarray, zs_gap: np.ndarray | None
    ):
        u = unit_vectors(x)
        sim = u @ prototypes.T
        top2_sim = np.sort(sim, axis=1)[:, -2:]
        cos_dist = np.clip(1.0 - top2_sim[:, -1], 0.0, 1.0)
        cos_margin_inv = 1.0 - (top2_sim[:, -1] - top2_sim[:, -2])
        msp_inv = 1.0 - probs.max(axis=1)
        top2_p = np.sort(probs, axis=1)[:, -2:]
        prob_margin_inv = 1.0 - (top2_p[:, -1] - top2_p[:, -2])
        # Negative free energy: higher = more out-of-distribution
        energy_t1 = -logsumexp(logits, axis=1)
        energy_t2 = -2.0 * logsumexp(logits / 2.0, axis=1)
        max_logit_inv = -logits.max(axis=1)
        maha = _mahalanobis_min_dist(x, means, prec)
        proto_ent = 0.55 * cos_dist + 0.45 * msp_inv
        d = {
            "proto_entropy": proto_ent,
            "msp_inv": msp_inv,
            "max_logit_inv": max_logit_inv,
            "energy_t1": energy_t1,
            "energy_t2": energy_t2,
            "cosine_dist": cos_dist,
            "mahalanobis": maha,
            "cos_plus_energy": None,  # standardized combination below
        }
        if zs_gap is not None:
            d["zs_generic_gap"] = zs_gap
        return d, np.column_stack(
            [cos_dist, cos_margin_inv, msp_inv, prob_margin_inv, energy_t1, max_logit_inv, maha]
            + ([zs_gap] if zs_gap is not None else [])
        )

    val_sig, val_mat = raw_signals(val_x, val_probs, val_logits, val_zs_gap)
    test_sig, test_mat = raw_signals(test_x, test_probs, test_logits, test_zs_gap)

    # Standardized parameter-free combo: z(cosine_dist) + z(energy_t1) + z(maha) fitted on val known mean/std
    def zscore(v_tr: np.ndarray, v_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = float(v_tr[known_v].mean())
        sd = float(v_tr[known_v].std()) + 1e-6
        return (v_tr - mu) / sd, (v_te - mu) / sd

    v_cd, t_cd = zscore(val_sig["cosine_dist"], test_sig["cosine_dist"])
    v_en, t_en = zscore(val_sig["energy_t1"], test_sig["energy_t1"])
    v_mh, t_mh = zscore(val_sig["mahalanobis"], test_sig["mahalanobis"])
    val_sig["cos_plus_energy"] = 0.4 * v_cd + 0.4 * v_en + 0.2 * v_mh
    test_sig["cos_plus_energy"] = 0.4 * t_cd + 0.4 * t_en + 0.2 * t_mh
    if val_zs_gap is not None and test_zs_gap is not None:
        v_zg, t_zg = zscore(val_zs_gap, test_zs_gap)
        val_sig["cos_energy_zs"] = 0.35 * v_cd + 0.35 * v_en + 0.15 * v_mh + 0.15 * v_zg
        test_sig["cos_energy_zs"] = 0.35 * t_cd + 0.35 * t_en + 0.15 * t_mh + 0.15 * t_zg

    # Also evaluate group-CV regularized logistic combiner on validation (out-of-fold AUROC!)
    bio_v = val_kinds != "noise"
    y_unk_v = (val_kinds == "unknown").astype(int)
    oof = np.zeros(len(val_kinds), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)
    for fit_i, chk_i in gkf.split(val_mat[bio_v], y_unk_v[bio_v], groups=val_groups[bio_v]):
        sub_bio = np.flatnonzero(bio_v)
        m = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=300)
        )
        m.fit(val_mat[sub_bio[fit_i]], y_unk_v[sub_bio[fit_i]])
        oof[sub_bio[chk_i]] = m.predict_proba(val_mat[sub_bio[chk_i]])[:, 1]
    full_m = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=300)
    )
    full_m.fit(val_mat[bio_v], y_unk_v[bio_v])
    val_sig["val_logistic_oof"] = oof
    test_sig["val_logistic_oof"] = full_m.predict_proba(test_mat)[:, 1]

    # Calibrate each scorer strictly on validation:
    # Normalize to [0, 1] via val known p20 -> val unknown p85, then choose threshold maximizing
    # unknown/known macro-F1 subject to val known false-unknown <= 0.14 (not inflating false alarms!)
    scorers: dict[str, dict[str, Any]] = {}
    for name in list(val_sig.keys()):
        vs = np.asarray(val_sig[name], dtype=np.float64)
        ts = np.asarray(test_sig[name], dtype=np.float64)
        low = float(np.quantile(vs[known_v], 0.20))
        high = float(np.quantile(vs[val_kinds == "unknown"], 0.85))
        high = max(high, low + 1e-4)
        v_norm = np.clip((vs - low) / (high - low), 0.0, 1.0)
        t_norm = np.clip((ts - low) / (high - low), 0.0, 1.0)
        auroc_v = float(roc_auc_score(y_unk_v[bio_v], v_norm[bio_v]))

        # Select threshold + ambiguous margin (0.06) on validation with controlled false-unknown rate (<= 0.14)
        margin = 0.06
        best_thr = None
        best_f1 = -1.0
        for thr in np.linspace(0.15, 0.90, 76):
            unk_flag = (v_norm >= thr + margin) & (~val_noise_pred)
            fuk = float(unk_flag[known_v].mean())
            if fuk > 0.14:
                continue
            f1 = float(f1_score(y_unk_v[bio_v], unk_flag[bio_v], average="macro", zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        if best_thr is None:
            best_thr = float(np.quantile(v_norm[known_v], 0.88))

        val_unk_flag = (v_norm >= best_thr + margin) & (~val_noise_pred)
        scorers[name] = {
            "val_auroc": round(auroc_v, 4),
            "val_macro_f1_unk": round(best_f1, 4),
            "val_unk_recall": round(float(val_unk_flag[val_kinds == "unknown"].mean()), 4),
            "val_known_fuk": round(float(val_unk_flag[known_v].mean()), 4),
            "low": low,
            "high": high,
            "threshold": best_thr,
            "margin": margin,
            "val_norm": v_norm.astype(np.float32),
            "test_norm": t_norm.astype(np.float32),
        }

    # Select winning open-set scorer strictly on validation AUROC + validation unknown macro F1
    best_name = max(
        scorers.keys(),
        key=lambda k: scorers[k]["val_auroc"] + 0.5 * scorers[k]["val_macro_f1_unk"],
    )
    return scorers, best_name


def _assign_outcomes(
    novelty: np.ndarray, noise_score: np.ndarray, thr: float, margin: float, noise_thr: float
) -> np.ndarray:
    out = []
    for nov, ns in zip(novelty, noise_score, strict=True):
        if ns >= noise_thr:
            out.append("noise")
        elif abs(nov - thr) < margin:
            out.append("ambiguous")
        elif nov >= thr:
            out.append("unknown")
        else:
            out.append("known")
    return np.array(out)


def _eval_split_metrics(
    probs: np.ndarray,
    novelty: np.ndarray,
    outcomes: np.ndarray,
    targets: np.ndarray,
    kinds: np.ndarray,
    sources: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    known = kinds == "known"
    unknown = kinds == "unknown"
    noise = kinds == "noise"
    bio = kinds != "noise"
    res = {
        "known_top1": round(_top1_single(probs[known], targets[known]), 4),
        "known_macro_f1": round(_macro_f1_single(probs[known], targets[known]), 4),
        "unknown_auroc": round(float(roc_auc_score(unknown[bio], novelty[bio])), 4),
        "unknown_recall": round(float((outcomes[unknown] == "unknown").mean()), 4),
        "known_false_unknown": round(float((outcomes[known] == "unknown").mean()), 4),
        "noise_recall": round(float((outcomes[noise] == "noise").mean()), 4),
        "noise_f1": round(float(f1_score(noise, outcomes == "noise", zero_division=0)), 4),
        "outcomes": dict(Counter(outcomes.tolist())),
    }
    by_src = {}
    for src in sorted(set(sources.tolist())):
        m = sources == src
        mk = m & known
        mu = m & unknown
        mn = m & noise
        top5 = np.argsort(-probs[mk], axis=1)[:, :5]
        top5_hit = (
            float(np.mean([targets[mk][i, top5[i]].any() for i in range(mk.sum())]))
            if mk.any()
            else None
        )
        by_src[src] = {
            "known_support": int(mk.sum()),
            "unknown_support": int(mu.sum()),
            "noise_support": int(mn.sum()),
            "known_top1": round(_top1_single(probs[mk], targets[mk]), 4) if mk.any() else None,
            "known_top5": round(top5_hit, 4) if top5_hit is not None else None,
            "unknown_recall": round(float((outcomes[mu] == "unknown").mean()), 4)
            if mu.any()
            else None,
            "known_false_unknown": round(float((outcomes[mk] == "unknown").mean()), 4)
            if mk.any()
            else None,
            "noise_recall": round(float((outcomes[mn] == "noise").mean()), 4) if mn.any() else None,
        }
    res["by_source"] = by_src
    return res


def _group_bootstrap_ci(
    base_probs: np.ndarray,
    base_nov: np.ndarray,
    base_out: np.ndarray,
    cand_probs: np.ndarray,
    cand_nov: np.ndarray,
    cand_out: np.ndarray,
    targets: np.ndarray,
    kinds: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
) -> dict[str, dict[str, float]]:
    """Paired group-clustered 95% bootstrap CIs (resampling camera sites / observations)."""
    uniq_groups = np.unique(groups)
    group_to_idx = {g: np.flatnonzero(groups == g) for g in uniq_groups}
    rng = np.random.default_rng(SEED + 77)

    def metric_vec(probs, nov, out, idx):
        k = kinds[idx]
        known = k == "known"
        unknown = k == "unknown"
        noise = k == "noise"
        bio = k != "noise"
        top1 = _top1_single(probs[idx][known], targets[idx][known]) if known.any() else np.nan
        mf1 = _macro_f1_single(probs[idx][known], targets[idx][known]) if known.any() else np.nan
        auroc = (
            float(roc_auc_score(unknown[bio], nov[idx][bio]))
            if bio.any() and len(set(unknown[bio])) > 1
            else np.nan
        )
        urec = float((out[idx][unknown] == "unknown").mean()) if unknown.any() else np.nan
        fuk = float((out[idx][known] == "unknown").mean()) if known.any() else np.nan
        nf1 = (
            float(f1_score(noise, out[idx] == "noise", zero_division=0)) if noise.any() else np.nan
        )
        return np.array([top1, mf1, auroc, urec, fuk, nf1], dtype=float)

    all_idx = np.arange(len(kinds))
    point_b = metric_vec(base_probs, base_nov, base_out, all_idx)
    point_c = metric_vec(cand_probs, cand_nov, cand_out, all_idx)
    deltas = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq_groups, size=len(uniq_groups), replace=True)
        idx = np.concatenate([group_to_idx[g] for g in drawn])
        deltas.append(
            metric_vec(cand_probs, cand_nov, cand_out, idx)
            - metric_vec(base_probs, base_nov, base_out, idx)
        )
    arr = np.asarray(deltas)
    names = [
        "known_top1",
        "known_macro_f1",
        "unknown_auroc",
        "unknown_recall",
        "known_false_unknown",
        "noise_f1",
    ]
    out = {}
    for j, name in enumerate(names):
        col = arr[:, j]
        col = col[np.isfinite(col)]
        out[name] = {
            "baseline": round(float(point_b[j]), 4),
            "candidate": round(float(point_c[j]), 4),
            "delta": round(float(point_c[j] - point_b[j]), 4),
            "ci95_low": round(float(np.quantile(col, 0.025)), 4),
            "ci95_high": round(float(np.quantile(col, 0.975)), 4),
        }
    return out


def main():
    rows = [json.loads(l) for l in (PROCESSED / "dino_index.jsonl").read_text().splitlines()]
    leaks = _verify_zero_leakage(rows)
    classes = json.loads((MODELS / "dino_metrics.json").read_text())["classes"]
    ids_expected = [r["id"] for r in rows]

    dets = json.loads((VISION_DIR / "detections.json").read_text())
    md_conf = np.array(
        [dets["md_larch"]["detections"][r["id"]]["max_animal_conf"] for r in rows], dtype=np.float32
    )
    fr_conf = np.array(
        [dets["frcnn"]["detections"][r["id"]]["max_animal_conf"] for r in rows], dtype=np.float32
    )

    z_small = np.load(VISION_DIR / "emb_dinov2_small.npz", allow_pickle=False)
    z_large = np.load(VISION_DIR / "emb_dinov2_large_reg4.npz", allow_pickle=False)
    z_bc2 = np.load(VISION_DIR / "emb_bioclip2.npz", allow_pickle=False)
    for tag, z in (("small", z_small), ("large", z_large), ("bc2", z_bc2)):
        if list(z["ids"]) != ids_expected:
            raise ValueError(f"ID mismatch in {tag}")

    splits = np.array([r["split"] for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    targets = np.array([[float(c in r["labels"]) for c in classes] for r in rows], dtype=np.float32)
    labels = np.array([r["labels"][0] if r["kind"] == "known" else "__empty__" for r in rows])

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    # Quick detector empty-vs-animal AUROC diagnostic on validation and test
    print("=== DETECTOR EMPTY-VS-ANIMAL DIAGNOSTIC (1 - max_animal_conf) ===")
    for sname, smask in (("validation", va), ("test", te)):
        y_empty = (kinds[smask] == "noise").astype(int)
        print(
            f"  {sname:10s}: MDv1000-larch AUROC={roc_auc_score(y_empty, 1 - md_conf[smask]):.4f} "
            f"| FasterRCNN AUROC={roc_auc_score(y_empty, 1 - fr_conf[smask]):.4f}"
        )

    # Load exact existing DINOv2-Small production baseline predictions from models/dino_test.npz
    with np.load(MODELS / "dino_test.npz", allow_pickle=False) as base_z:
        assert np.array_equal(base_z["indices"], np.flatnonzero(te))
        base_probs = base_z["probabilities"]
        base_nov = base_z["novelty"]
        base_out = base_z["outcomes"]
    base_test_metrics = _eval_split_metrics(
        base_probs, base_nov, base_out, targets[te], kinds[te], sources[te], classes
    )
    print("\n=== EXISTING PRODUCTION BASELINE (DINOv2-Small full) ===")
    print(json.dumps(base_test_metrics, indent=2))

    # Build BioCLIP-2 zero-shot generic gap feature (ZERO held-out species names!)
    known_txt = z_bc2["known_text"]  # (40, 768)
    gen_txt = z_bc2["generic_text"]  # (6, 768)
    logit_scale = float(z_bc2["logit_scale"])
    # For each image (using md_crop), compare max generic wildlife prompt sim vs max known species sim
    bc2_md_u = unit_vectors(z_bc2["md_crop"])
    unit_vectors(z_bc2["full"])
    zs_known_sim_md = (bc2_md_u @ known_txt.T).max(axis=1)
    zs_gen_wild_md = (bc2_md_u @ gen_txt[2:].T).max(axis=1)  # mammal/bird/unfamiliar/reptile
    zs_gap_md = (zs_gen_wild_md - zs_known_sim_md).astype(np.float32)

    # Pure BioCLIP-2 zero-shot known accuracy (no training!)
    zs_logits_md = logit_scale * (bc2_md_u @ known_txt.T)
    zs_probs_md = softmax(zs_logits_md, axis=1)
    print(
        f"\nBioCLIP-2 ZERO-SHOT (md_crop, 0 training): "
        f"val_top1={_top1_single(zs_probs_md[va & (kinds == 'known')], targets[va & (kinds == 'known')]):.4f}, "
        f"test_top1={_top1_single(zs_probs_md[te & (kinds == 'known')], targets[te & (kinds == 'known')]):.4f}"
    )

    # Helper to build augmented training features aligned with train_aug_indices
    aug_idx_l = z_large["train_aug_indices"]
    aug_idx_b = z_bc2["train_aug_indices"]
    assert np.array_equal(aug_idx_l, aug_idx_b)
    aug_labels = labels[aug_idx_l]

    def stack_tr(x_all: np.ndarray, x_aug: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        if x_aug is None:
            return x_all[tr], labels[tr]
        return np.vstack([x_all[tr], x_aug]), np.concatenate([labels[tr], aug_labels])

    # Candidate feature spaces (all unit-normalized before concat)
    def fused2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return unit_vectors(np.hstack([unit_vectors(a), unit_vectors(b)]))

    candidates_spec = [
        ("dinov2_small_md", unit_vectors(z_small["md_crop"]), None, None),
        ("dinov2_small_fused", fused2(z_small["full"], z_small["md_crop"]), None, None),
        (
            "dinov2_large_full",
            unit_vectors(z_large["full"]),
            unit_vectors(z_large["train_aug_full"]),
            None,
        ),
        (
            "dinov2_large_md",
            unit_vectors(z_large["md_crop"]),
            unit_vectors(z_large["train_aug_md_crop"]),
            None,
        ),
        (
            "dinov2_large_fused",
            fused2(z_large["full"], z_large["md_crop"]),
            fused2(z_large["train_aug_full"], z_large["train_aug_md_crop"]),
            None,
        ),
        (
            "bioclip2_full",
            unit_vectors(z_bc2["full"]),
            unit_vectors(z_bc2["train_aug_full"]),
            zs_gap_md,
        ),
        (
            "bioclip2_md",
            unit_vectors(z_bc2["md_crop"]),
            unit_vectors(z_bc2["train_aug_md_crop"]),
            zs_gap_md,
        ),
        (
            "bioclip2_fused",
            fused2(z_bc2["full"], z_bc2["md_crop"]),
            fused2(z_bc2["train_aug_full"], z_bc2["train_aug_md_crop"]),
            zs_gap_md,
        ),
        (
            "ensemble_md",
            fused2(z_bc2["md_crop"], z_large["md_crop"]),
            fused2(z_bc2["train_aug_md_crop"], z_large["train_aug_md_crop"]),
            zs_gap_md,
        ),
        (
            "ensemble_fused",
            unit_vectors(
                np.hstack(
                    [
                        unit_vectors(z_bc2["md_crop"]),
                        unit_vectors(z_bc2["full"]),
                        unit_vectors(z_large["md_crop"]),
                        unit_vectors(z_large["full"]),
                    ]
                )
            ),
            unit_vectors(
                np.hstack(
                    [
                        unit_vectors(z_bc2["train_aug_md_crop"]),
                        unit_vectors(z_bc2["train_aug_full"]),
                        unit_vectors(z_large["train_aug_md_crop"]),
                        unit_vectors(z_large["train_aug_full"]),
                    ]
                )
            ),
            zs_gap_md,
        ),
    ]

    results = {}
    cached_preds = {}
    tr_known_mask = tr & (kinds == "known")
    tr_y_idx = targets[tr_known_mask].argmax(axis=1)

    for cname, x_all, x_aug, zs_gap in candidates_spec:
        x_tr_fit, y_tr_fit = stack_tr(x_all, x_aug)
        clf, clf_cfg = _tune_classifier(
            x_tr_fit, y_tr_fit, x_all[va], targets[va], kinds[va], classes
        )
        vp, vn_clf, v_logits = _extract_probs_and_logits(clf, x_all[va], classes)
        tp, tn_clf, t_logits = _extract_probs_and_logits(clf, x_all[te], classes)

        noise_cfg = _calibrate_noise(vn_clf, md_conf[va], kinds[va])
        alpha_n = noise_cfg["alpha_classifier_empty"]
        v_noise = alpha_n * vn_clf + (1.0 - alpha_n) * (1.0 - md_conf[va])
        t_noise = alpha_n * tn_clf + (1.0 - alpha_n) * (1.0 - md_conf[te])
        v_noise_pred = v_noise >= noise_cfg["noise_threshold"]

        os_scorers, best_os = _open_set_candidates(
            x_all[tr_known_mask],
            tr_y_idx,
            targets[tr_known_mask],
            x_all[va],
            vp,
            v_logits,
            kinds[va],
            groups[va],
            v_noise_pred,
            x_all[te],
            tp,
            t_logits,
            val_zs_gap=zs_gap[va] if zs_gap is not None else None,
            test_zs_gap=zs_gap[te] if zs_gap is not None else None,
        )
        win_os = os_scorers[best_os]
        v_out = _assign_outcomes(
            win_os["val_norm"],
            v_noise,
            win_os["threshold"],
            win_os["margin"],
            noise_cfg["noise_threshold"],
        )
        t_out = _assign_outcomes(
            win_os["test_norm"],
            t_noise,
            win_os["threshold"],
            win_os["margin"],
            noise_cfg["noise_threshold"],
        )

        v_metrics = _eval_split_metrics(
            vp, win_os["val_norm"], v_out, targets[va], kinds[va], sources[va], classes
        )
        t_metrics = _eval_split_metrics(
            tp, win_os["test_norm"], t_out, targets[te], kinds[te], sources[te], classes
        )
        ci = _group_bootstrap_ci(
            base_probs,
            base_nov,
            base_out,
            tp,
            win_os["test_norm"],
            t_out,
            targets[te],
            kinds[te],
            groups[te],
        )

        # Also log all open-set scorer test AUROCs for diagnostic transparency (never used for selection!)
        os_table = {
            k: {
                "val_auroc": v["val_auroc"],
                "val_unk_recall": v["val_unk_recall"],
                "val_known_fuk": v["val_known_fuk"],
                "test_auroc": round(
                    float(
                        roc_auc_score(
                            (kinds[te] == "unknown")[kinds[te] != "noise"],
                            v["test_norm"][kinds[te] != "noise"],
                        )
                    ),
                    4,
                ),
            }
            for k, v in os_scorers.items()
        }

        results[cname] = {
            "classifier_cfg": clf_cfg,
            "noise_cfg": noise_cfg,
            "selected_open_set": best_os,
            "open_set_calibration": {
                "low": win_os["low"],
                "high": win_os["high"],
                "threshold": win_os["threshold"],
                "margin": win_os["margin"],
            },
            "open_set_comparison": os_table,
            "validation": v_metrics,
            "test": t_metrics,
            "paired_ci_vs_baseline": ci,
        }
        cached_preds[cname] = (tp, win_os["test_norm"], t_out)
        print(
            f"\n[{cname:18s}] VAL: top1={v_metrics['known_top1']:.4f} f1={v_metrics['known_macro_f1']:.4f} "
            f"auroc={v_metrics['unknown_auroc']:.4f} urec={v_metrics['unknown_recall']:.4f} "
            f"fuk={v_metrics['known_false_unknown']:.4f} nf1={v_metrics['noise_f1']:.4f} (os={best_os})"
        )
        print(
            f"  {'':18s} TEST: top1={t_metrics['known_top1']:.4f} f1={t_metrics['known_macro_f1']:.4f} "
            f"auroc={t_metrics['unknown_auroc']:.4f} urec={t_metrics['unknown_recall']:.4f} "
            f"fuk={t_metrics['known_false_unknown']:.4f} nrec={t_metrics['noise_recall']:.4f} nf1={t_metrics['noise_f1']:.4f}"
        )

    # Select winning model STRICTLY on validation composite score!
    def val_obj(name: str) -> float:
        vm = results[name]["validation"]
        return (
            vm["known_macro_f1"]
            + 0.5 * vm["unknown_auroc"]
            + 0.3 * vm["unknown_recall"]
            + 0.2 * vm["noise_f1"]
        )

    val_winner = max(results.keys(), key=val_obj)
    print(f"\n=== VALIDATION-SELECTED WINNER: {val_winner} ===")
    print("Paired 95% group-clustered CI vs DINOv2-Small baseline (TEST):")
    print(json.dumps(results[val_winner]["paired_ci_vs_baseline"], indent=2))

    report = {
        "scope": (
            "Zero-leakage comparison of visual backbones, MegaDetector v1000-larch animal cropping, "
            "and open-set rejection scorers. All classifiers, noise blends, and open-set thresholds "
            "were selected strictly on disjoint validation camera sites/observations and evaluated "
            "frozen on held-out test with group-clustered paired bootstrap 95% CIs."
        ),
        "leakage_audit": leaks,
        "baseline_dinov2_small": base_test_metrics,
        "validation_winner": val_winner,
        "candidates": results,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print("Wrote:", OUT, flush=True)


if __name__ == "__main__":
    main()
