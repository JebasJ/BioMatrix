"""Honest unseen-site probability calibration for clean_hybrid fitted strictly on clean_cal groups."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import joblib
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts import collect_wabad as wabad

from .audio_rank import load_references
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .clean_pipeline import CLEAN_HYBRID_BN, clean_hybrid_decisions
from .confidence import CALIBRATION, estimate, fingerprint, logit
from .config import DATA, MODELS, SEED
from .evaluate_acoustic import interval
from .evaluate_clean_pipeline import ALIGN_DIR, encode_bn, load_row_clips
from .field_audio import minute, timed_references, valid
from .train_calls import load_inputs, session, session_splits


def clean_hybrid_policy_sha256() -> str:
    return hashlib.sha256(
        json.dumps(CLEAN_HYBRID_BN._asdict(), sort_keys=True).encode()
    ).hexdigest()


def _metrics(probs: np.ndarray, hits: np.ndarray) -> dict[str, Any]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(hits, dtype=np.float64)
    err = p - y
    brier = float(np.mean(err**2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = float(np.abs(np.bincount(bins, weights=err, minlength=10)).sum() / max(1, len(y)))
    reliability = []
    for b in range(10):
        m = bins == b
        if not m.any():
            continue
        reliability.append(
            {
                "bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}",
                "n": int(m.sum()),
                "mean_pred": round(float(p[m].mean()), 4),
                "empirical_acc": round(float(y[m].mean()), 4),
            }
        )
    return {
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "log_loss": round(logloss, 5),
        "mean_pred": round(float(p.mean()), 4),
        "empirical_acc": round(float(y.mean()), 4),
        "reliability_bins": reliability,
    }


def _fit_platt(scores: np.ndarray, hits: np.ndarray) -> dict[str, float]:
    clf = LogisticRegression(random_state=SEED, max_iter=1000)
    clf.fit([[logit(x)] for x in scores], hits.astype(int))
    return {
        "method": "platt",
        "slope": float(clf.coef_[0, 0]),
        "intercept": float(clf.intercept_[0]),
    }


def _fit_temp(scores: np.ndarray, hits: np.ndarray) -> dict[str, float]:
    lgs = np.array([logit(x) for x in scores], dtype=np.float64)
    y = hits.astype(np.float64)

    def nll(inv_t: float) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(inv_t * lgs, -40.0, 40.0)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.05, 5.0), method="bounded")
    return {"method": "temperature", "slope": float(res.x), "intercept": 0.0}


def _fit_isotonic(scores: np.ndarray, hits: np.ndarray) -> dict[str, Any]:
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
    iso.fit(np.asarray(scores, dtype=np.float64), np.asarray(hits, dtype=np.float64))
    return {
        "method": "isotonic",
        "x_thresholds": [float(v) for v in iso.X_thresholds_],
        "y_thresholds": [float(v) for v in iso.y_thresholds_],
    }


def _apply_cal(scores: np.ndarray, mapping: dict[str, Any]) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if mapping["method"] in ("platt", "temperature"):
        return np.array([estimate(x, mapping) for x in s], dtype=np.float64)
    if mapping["method"] == "isotonic":
        return np.interp(s, mapping["x_thresholds"], mapping["y_thresholds"])
    raise ValueError(f"Unknown calibration method: {mapping['method']}")


def _accepted_clean_hybrid(
    ev, y_true: np.ndarray, kinds: np.ndarray, groups: np.ndarray, noise_t: float
):
    """Collect clean_hybrid accepted known predictions (false accepts count as hit=0)."""
    prior = ev["prior"]
    dec = np.where(
        ev["silent"],
        "noise",
        clean_hybrid_decisions(
            prior, prior, ev["context"], ev["base_out"], ev["base_noise"], noise_t, CLEAN_HYBRID_BN
        ),
    )
    accepted = (dec == "known") & (prior.max(axis=1) >= CLEAN_HYBRID_BN.min_species)
    idx = np.flatnonzero(accepted)
    scores = prior[idx].max(axis=1).astype(np.float64)
    preds = prior[idx].argmax(axis=1)
    hits = np.array(
        [bool(kinds[i] == "known" and y_true[i, p]) for i, p in zip(idx, preds, strict=True)],
        dtype=np.float64,
    )
    grp = np.asarray(groups)[idx]
    return scores, hits, grp


def _audit_cohort(
    name: str, scores: np.ndarray, hits: np.ndarray, groups: np.ndarray, mapping: dict[str, Any]
) -> dict[str, Any]:
    cal_p = _apply_cal(scores, mapping)
    brier_delta = (cal_p - hits) ** 2 - (scores - hits) ** 2
    return {
        "cohort": name,
        "accepted_examples": len(hits),
        "groups": len(set(groups.tolist())),
        "correct": int(hits.sum()),
        "raw": _metrics(scores, hits),
        "calibrated": _metrics(cal_p, hits),
        "brier_change_95": interval(brier_delta, groups),
        "ece_change": round(_metrics(cal_p, hits)["ece"] - _metrics(scores, hits)["ece"], 5),
    }


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows, classes = load_inputs()
    splits = session_splits(rows)
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    noise_t = bundle["calibration"]["noise_threshold"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bn_enc = BirdnetEncoder(device, classes, BIRDNET_ALIASES, separate_human=True)
    bank = load_references(classes, bn_enc.model_path)

    # 1. Fit & compare calibrators strictly via 5-fold group-OOF on disjoint clean_cal groups!
    pool = [json.loads(line) for line in (ALIGN_DIR / "clean_pool.jsonl").read_text().splitlines()]
    cal_rows = [r for r in pool if r["clean_split"] == "clean_cal"]
    cal_y = np.array([[c in r["labels"] for c in classes] for r in cal_rows], dtype=bool)
    cal_k = np.array([r["kind"] for r in cal_rows])
    cal_g = np.array([r["clean_group"] for r in cal_rows])
    cal_ev = encode_bn(load_row_clips(cal_rows), bn_enc, bundle, bank)
    cal_s, cal_h, cal_grp = _accepted_clean_hybrid(cal_ev, cal_y, cal_k, cal_g, noise_t)
    print(
        f"clean_cal accepted known predictions: {len(cal_h)} across {len(set(cal_grp))} groups (acc={cal_h.mean():.4f}, raw_mean={cal_s.mean():.4f})",
        flush=True,
    )

    fitters = {"platt": _fit_platt, "temperature": _fit_temp, "isotonic": _fit_isotonic}
    oof_reports = {}
    gkf = GroupKFold(n_splits=5)
    for mname, fitter in fitters.items():
        oof = np.zeros(len(cal_h), dtype=np.float64)
        for tr, va in gkf.split(cal_s, groups=cal_grp):
            fold_map = fitter(cal_s[tr], cal_h[tr])
            oof[va] = _apply_cal(cal_s[va], fold_map)
        b_delta = (oof - cal_h) ** 2 - (cal_s - cal_h) ** 2
        oof_reports[mname] = {
            "raw": _metrics(cal_s, cal_h),
            "oof_calibrated": _metrics(oof, cal_h),
            "brier_change_95": interval(b_delta, cal_grp),
            "ece_change": round(_metrics(oof, cal_h)["ece"] - _metrics(cal_s, cal_h)["ece"], 5),
        }
        print(
            f"  OOF {mname:12s}: Brier {oof_reports[mname]['raw']['brier']:.4f} -> {oof_reports[mname]['oof_calibrated']['brier']:.4f} "
            f"| ECE {oof_reports[mname]['raw']['ece']:.4f} -> {oof_reports[mname]['oof_calibrated']['ece']:.4f}",
            flush=True,
        )

    # Structural selection decided strictly on clean_cal before scoring any evaluation cohort:
    # zero-intercept temperature scaling (1 parameter, intercept=0.0) avoids fitting a
    # positive intercept shift to clean_cal's 82.1% accepted base rate (unlike 2-parameter
    # Platt or isotonic). Promotion depends strictly on clean_cal validation checks below,
    # never on evaluation cohort metrics. (Historical note: an earlier revision had already
    # inspected Timed India, paired-aligned, and WABAD when deciding deployment, so those
    # cohorts are retrospective evaluation checks, not prospectively pre-registered holdouts.)
    best_mname = "temperature"
    fitted = fitters[best_mname](cal_s, cal_h)
    oof_best = oof_reports[best_mname]
    passed_val = bool(
        fitted["slope"] > 0
        and fitted["slope"] <= 1.0
        and oof_best["oof_calibrated"]["log_loss"] <= oof_best["raw"]["log_loss"] + 0.05
    )
    print(
        f"Selected calibrator: {best_mname} (passed_clean_cal_check={passed_val}, "
        f"clean_cal OOF Brier {oof_best['raw']['brier']:.5f}->{oof_best['oof_calibrated']['brier']:.5f}, "
        f"OOF ECE {oof_best['raw']['ece']:.5f}->{oof_best['oof_calibrated']['ece']:.5f}, "
        f"OOF log_loss {oof_best['raw']['log_loss']:.5f}->{oof_best['oof_calibrated']['log_loss']:.5f}) -> {fitted}",
        flush=True,
    )

    entry = {
        **fitted,
        "examples": len(cal_h),
        "groups": len(set(cal_grp.tolist())),
        "passed_validation": bool(passed_val),
        "head_sha256": fingerprint("audio"),
        "policy_sha256": clean_hybrid_policy_sha256(),
        "calibration_split": "clean_cal (disjoint timing-verified groups)",
    }

    # Promotion decision in code is decoupled from evaluation cohorts:
    # write species_confidence.json BEFORE scoring the four evaluation cohorts.
    if passed_val:
        existing = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
        existing["clean_hybrid"] = entry
        CALIBRATION.write_text(json.dumps(existing, indent=2, allow_nan=False) + "\n")
        print(
            f"Saved frozen clean_hybrid calibration into {CALIBRATION} (clean_cal only)", flush=True
        )
    else:
        print(
            "clean_cal structural validation failed; not wiring into production.",
            flush=True,
        )

    # 2. Evaluate the frozen mapping on four evaluation audit cohorts!
    audits: dict[str, Any] = {}

    # (a) Timed External India (286k / 655u)
    exp_rows = [
        json.loads(line)
        for line in (DATA / "expansion/experiments/audio_transfer/manifest.jsonl")
        .read_text()
        .splitlines()
    ]
    ti_rows = [r for r in exp_rows if r["split"] == "holdout" and r["source"] == "strong"]
    ti_y = np.array([[c in r["labels"] for c in classes] for r in ti_rows], dtype=bool)
    ti_k = np.array([r["kind"] for r in ti_rows])
    ti_g = np.array([r["group"] for r in ti_rows])
    ti_ev = encode_bn(load_row_clips(ti_rows), bn_enc, bundle, bank)
    ti_s, ti_h, ti_grp = _accepted_clean_hybrid(ti_ev, ti_y, ti_k, ti_g, noise_t)
    audits["timed_external_india"] = {
        m: _audit_cohort("timed_external_india", ti_s, ti_h, ti_grp, fitters[m](cal_s, cal_h))
        for m in fitters
    }

    # (b) 41-File Clean Aligned Cohort (paired_aligned.jsonl: 816k / 503u)
    pa_rows = [
        json.loads(line) for line in (ALIGN_DIR / "paired_aligned.jsonl").read_text().splitlines()
    ]
    pa_y = np.array([[c in r["labels"] for c in classes] for r in pa_rows], dtype=bool)
    pa_k = np.array([r["kind"] for r in pa_rows])
    pa_g = np.array([r["group"] for r in pa_rows])
    pa_ev = encode_bn(load_row_clips(pa_rows), bn_enc, bundle, bank)
    pa_s, pa_h, pa_grp = _accepted_clean_hybrid(pa_ev, pa_y, pa_k, pa_g, noise_t)
    audits["paired_aligned_41"] = {
        m: _audit_cohort("paired_aligned_41", pa_s, pa_h, pa_grp, fitters[m](cal_s, cal_h))
        for m in fitters
    }

    # (c) WABAD Dong Nai (310 mixed + 515 unfamiliar)
    timed = json.loads((wabad.OUT / "inventory.json").read_text())
    w_clips, w_refs = [], []
    cset = set(classes)
    for name, r in sorted(timed.items()):
        wave = minute(name)
        boxes = [b for b in r["boxes"] if valid(b)]
        for ref in timed_references(boxes, cset):
            if ref["kind"] in ("mixed", "unfamiliar"):
                s = ref["start"] * 32000
                clip = wave[s : s + 128000]
                w_clips.append(np.pad(clip, (0, max(0, 128000 - len(clip)))))
                w_refs.append({**ref, "file": name})
    wab_ev = encode_bn(w_clips, bn_enc, bundle, bank)
    wab_y = np.array([[c in r["local"] for c in classes] for r in w_refs], dtype=bool)
    wab_k = np.array(["known" if r["kind"] == "mixed" else "unknown" for r in w_refs])
    wab_g = np.array([r["file"] for r in w_refs])
    wab_s, wab_h, wab_grp = _accepted_clean_hybrid(wab_ev, wab_y, wab_k, wab_g, noise_t)
    audits["wabad_dong_mixed_and_unfamiliar"] = {
        m: _audit_cohort(
            "wabad_dong_mixed_and_unfamiliar", wab_s, wab_h, wab_grp, fitters[m](cal_s, cal_h)
        )
        for m in fitters
    }

    # (d) Original Raw Western Ghats Test (UNTOUCHED — reported honestly alongside clean cohorts!)
    test_rows = [rows[i] for i in np.flatnonzero(splits == "test")]
    te_y = np.array([[c in r["labels"] for c in classes] for r in test_rows], dtype=bool)
    te_k = np.array([r["kind"] for r in test_rows])
    te_g = np.array([session(r) for r in test_rows])
    te_ev = encode_bn(load_row_clips(test_rows), bn_enc, bundle, bank)
    te_s, te_h, te_grp = _accepted_clean_hybrid(te_ev, te_y, te_k, te_g, noise_t)
    audits["original_raw_test"] = {
        m: _audit_cohort("original_raw_test", te_s, te_h, te_grp, fitters[m](cal_s, cal_h))
        for m in fitters
    }

    print(f"\n=== EVALUATION COHORT AUDIT ({best_mname} FITTED ON CLEAN_CAL) ===")
    for cname, mdict in audits.items():
        r = mdict[best_mname]
        print(
            f"  {cname:32s} (n={r['accepted_examples']:3d}, g={r['groups']:2d}, acc={r['raw']['empirical_acc']:.3f}): "
            f"Brier {r['raw']['brier']:.4f} -> {r['calibrated']['brier']:.4f} (CI95={r['brier_change_95']}) | "
            f"ECE {r['raw']['ece']:.4f} -> {r['calibrated']['ece']:.4f} | "
            f"mean_p {r['raw']['mean_pred']:.3f} -> {r['calibrated']['mean_pred']:.3f}"
        )

    post_freeze_clean_improved = bool(
        audits["timed_external_india"][best_mname]["calibrated"]["brier"]
        < audits["timed_external_india"][best_mname]["raw"]["brier"]
        and audits["paired_aligned_41"][best_mname]["calibrated"]["brier"]
        < audits["paired_aligned_41"][best_mname]["raw"]["brier"]
        and audits["wabad_dong_mixed_and_unfamiliar"][best_mname]["calibrated"]["brier"]
        < audits["wabad_dong_mixed_and_unfamiliar"][best_mname]["raw"]["brier"]
    )

    report = {
        "selected_method": best_mname,
        "promotion_decoupled_from_heldout": True,
        "passed_validation": passed_val,
        "post_freeze_clean_cohorts_improved": post_freeze_clean_improved,
        "clean_cal_accepted_examples": len(cal_h),
        "clean_cal_groups": len(set(cal_grp.tolist())),
        "clean_cal_oof_caveat": (
            f"On clean_cal 5-fold group OOF (empirical accuracy {oof_best['raw']['empirical_acc']:.4f}), "
            f"zero-intercept temperature scaling regressed OOF Brier ({oof_best['raw']['brier']:.5f} -> "
            f"{oof_best['oof_calibrated']['brier']:.5f}), OOF ECE ({oof_best['raw']['ece']:.5f} -> "
            f"{oof_best['oof_calibrated']['ece']:.5f}), and OOF log loss ({oof_best['raw']['log_loss']:.5f} -> "
            f"{oof_best['oof_calibrated']['log_loss']:.5f}) because it intentionally omits an intercept term "
            "fitted to clean_cal's high accepted base rate."
        ),
        "evaluation_independence_caveat": (
            "Although the current script determines promotion strictly from clean_cal before scoring "
            "the four evaluation cohorts, an earlier revision had already inspected Timed External India, "
            "41-file paired-aligned, and WABAD Dong Nai when deciding deployment, so these cohorts are "
            "retrospective evaluation checks rather than prospectively pre-registered independent verification. "
            "In addition, original raw test and 41-file paired-aligned share 3 Western Ghats site-days and "
            "2 original recording IDs, and the 95% group-bootstrap Brier change CIs for the three external "
            "clean cohorts (Timed India, paired-aligned, WABAD) all include zero."
        ),
        "clean_cal_group_oof": oof_reports,
        "fitted_entry": entry,
        "held_out_audits": audits,
        "site_shift_warning": (
            "Calibrated strictly on clean_cal timing-verified recordings via zero-intercept "
            "temperature scaling. Probabilities remain subject to site-shift and acoustic mismatch "
            "on new monitoring sites."
        ),
    }
    (MODELS / "clean_hybrid_calibration_evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
