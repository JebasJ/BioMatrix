"""Calibrate clean alignment-verified audio pipelines on disjoint sites and compare across all cohorts."""

import hashlib
import json
import math
from collections import Counter, defaultdict

import joblib
import numpy as np
import torch
from scipy.signal import resample_poly
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts import collect_field_frogs as ff
from scripts import collect_india_audio as india
from scripts import collect_india_b as india_b
from scripts import collect_wabad as wabad

from .acoustic import legacy_inputs, score_windows, window_batches
from .audio_production import POLICY as GUARDED_POLICY
from .audio_production import apply_policy as guarded_apply
from .audio_rank import load_references, reference_votes
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files
from .check_audio_sessions import windows as reserved_windows
from .clean_audio import (
    dual_monotonic_decisions,
    dual_open_set_signals,
    select_dual_policy,
)
from .clean_pipeline import (
    blend_clean_scores,
    clean_hybrid_decisions,
    fit_clean_ridge,
    predict_clean_ridge,
    select_clean_hybrid_policy,
)
from .config import DATA, MODELS, SAMPLE_RATE, SEED
from .evaluate import clip as eval_clip
from .evaluate import split_evidence, unique_groups
from .evaluate_acoustic import interval
from .evaluate_audio_review import verified_rows
from .evaluate_field_frogs import (
    MAX_SECONDS,
    paired_timed_records,
    slice_clips,
    valid_box,
    verify_sites,
    window_labels,
)
from .evaluate_frogs import controls as esc_controls
from .evaluate_monotonic import alert_profile, recording_decision
from .evaluate_noise import background_rows
from .evaluate_warblr import recordings as warblr_recordings
from .features import audio_quality, decode_audio
from .field_audio import minute, timed_references, valid
from .inference import candidates_from
from .monotonic_review import monotonic_decisions, monotonic_scores, select_monotonic_policy
from .perch import PerchEncoder
from .train_calls import load_inputs, session, session_splits

ALIGN_DIR = DATA / "expansion/experiments/clean_aligned"
PERCH_DIR = DATA / "expansion/experiments/perch"
MODVAL_DIR = DATA / "expansion/experiments/model_validation"
PERCH_CACHE = ALIGN_DIR / "perch_clip_cache.npz"


def annotated_windows(boxes, limit, vocabulary):
    """Assign short WABAD annotations by midpoint and filter overlapping vocalizations."""
    valid_boxes = [
        (start, end, label)
        for start, end, low, high, label in boxes
        if 0 <= start < end <= limit + 0.03 and 0 <= low < high
    ]
    midpoints = defaultdict(set)
    for start, end, label in valid_boxes:
        if end - start <= 4:
            midpoints[int((start + end) / 8) * 4].add(label)
    for start, labels in sorted(midpoints.items()):
        if start + 4 > limit:
            continue
        simultaneous = {label for a, b, label in valid_boxes if a < start + 4 and b > start}
        local = labels & vocabulary
        outside = labels - vocabulary
        if local and outside:
            kind = "mixed"
        elif local and simultaneous <= vocabulary:
            kind = "known"
        elif outside and not simultaneous.intersection(vocabulary):
            kind = "unfamiliar"
        else:
            continue
        yield start, kind, sorted(local), sorted(outside)


class PerchCache:
    """Deterministic clip-hash cache for CPU Perch 2.0 features."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.prior = {}
        self.out = {}
        if PERCH_CACHE.is_file():
            with np.load(PERCH_CACHE, allow_pickle=False) as arc:
                for k, p, o in zip(arc["keys"], arc["prior"], arc["out"], strict=True):
                    self.prior[str(k)] = p
                    self.out[str(k)] = float(o)
        self.dirty = False

    def encode(self, clips):
        keys = [hashlib.sha1(np.asarray(c, dtype=np.float32).tobytes()).hexdigest() for c in clips]
        missing_idx = []
        missing_keys = []
        seen_miss = set()
        for i, k in enumerate(keys):
            if k not in self.prior and k not in seen_miss:
                seen_miss.add(k)
                missing_idx.append(i)
                missing_keys.append(k)
        if missing_idx:
            todo = [clips[i] for i in missing_idx]
            for i in range(0, len(todo), 16):
                p, _, o = self.encoder.encode(todo[i : i + 16])
                for j, k in enumerate(missing_keys[i : i + 16]):
                    self.prior[k] = p[j].astype(np.float32)
                    self.out[k] = float(o[j, 0])
            self.dirty = True
        priors = np.stack([self.prior[k] for k in keys]).astype(np.float32)
        outs = np.array([self.out[k] for k in keys], dtype=np.float32)
        return priors, outs

    def save(self):
        if not self.dirty:
            return
        ALIGN_DIR.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.prior)
        np.savez_compressed(
            PERCH_CACHE,
            keys=np.array(keys),
            prior=np.stack([self.prior[k] for k in keys]).astype(np.float32),
            out=np.array([self.out[k] for k in keys], dtype=np.float32),
        )
        self.dirty = False


def encode_bn(clips, bn_enc, bundle, bank):
    priors, embs, ctxs = [], [], []
    with torch.jit.optimized_execution(False):
        for i in range(0, len(clips), 24):
            p, e, c = bn_enc.encode(clips[i : i + 24], 32000, return_context=True)
            priors.append(p)
            embs.append(e)
            ctxs.append(c)
    prior_m = np.concatenate(priors)
    emb = np.concatenate(embs)
    ctx4 = np.concatenate(ctxs)
    prior_leg, out_leg = legacy_inputs(prior_m, ctx4[:, :2], bn_enc.exact_matched)
    base_scores, base_noise, base_nov, base_out = score_windows(
        bundle, prior_leg, emb, out_leg, bn_enc.exact_matched
    )
    reduced = resample_poly(np.stack(clips), SAMPLE_RATE, 32000, axis=1)
    silent = np.array([audio_quality(x) < 0.025 for x in reduced])
    base_out = np.where(silent, "noise", base_out)
    votes = reference_votes(emb, *bank)
    grd_scores, grd_out = guarded_apply(base_scores, prior_m, ctx4, votes, base_out, GUARDED_POLICY)
    return {
        "prior": prior_m,
        "embedding": emb,
        "context": ctx4,
        "base_scores": base_scores,
        "base_noise": base_noise,
        "base_nov": base_nov,
        "base_out": base_out,
        "grd_scores": grd_scores,
        "grd_out": np.asarray(grd_out, dtype="U10"),
        "silent": silent,
    }


def load_row_clips(rows):
    clips_all = [None] * len(rows)
    for ids, batch in window_batches(rows, batch_size=24):
        for i, c in zip(ids, batch, strict=True):
            clips_all[i] = c
    if any(c is None for c in clips_all):
        raise ValueError("Missing window clips")
    return clips_all


def build_all_systems(ev, pe_p, pe_o, cfg, noise_t):
    """Score all seven frozen systems on identical windows."""
    silent = ev["silent"]
    prior = ev["prior"]
    ridge_p = predict_clean_ridge(cfg["ridge_models"], ev["embedding"])
    blend_p = blend_clean_scores(prior, ridge_p, alpha=cfg["ridge_alpha"])

    def mask_silent(arr):
        return np.where(silent, "noise", np.asarray(arr, dtype="U10"))

    o_bn_mono = mask_silent(
        monotonic_decisions(
            prior, prior, ev["context"], ev["base_noise"], noise_t, cfg["pol_bn_mono"]
        )
    )
    o_hyb_bn = mask_silent(
        clean_hybrid_decisions(
            prior,
            prior,
            ev["context"],
            ev["base_out"],
            ev["base_noise"],
            noise_t,
            cfg["pol_hyb_bn"],
        )
    )
    o_ridge_hyb = mask_silent(
        clean_hybrid_decisions(
            blend_p,
            prior,
            ev["context"],
            ev["base_out"],
            ev["base_noise"],
            noise_t,
            cfg["pol_ridge_hyb"],
        )
    )
    o_dual_mono = mask_silent(
        dual_monotonic_decisions(
            prior,
            prior,
            ev["context"],
            pe_p,
            pe_o,
            ev["base_noise"],
            noise_t,
            cfg["pol_dual_mono"],
        )
    )
    o_dual_hyb = mask_silent(
        clean_hybrid_decisions(
            prior,
            prior,
            ev["context"],
            ev["base_out"],
            ev["base_noise"],
            noise_t,
            cfg["pol_dual_hyb"],
            perch_prior=pe_p,
            perch_out=pe_o,
        )
    )
    return {
        "baseline": (ev["base_scores"], ev["base_out"], 0.15),
        "guarded_fixed": (ev["grd_scores"], ev["grd_out"], 0.15),
        "clean_mapped_mono": (prior, o_bn_mono, 0.15),
        "clean_hybrid_bn": (prior, o_hyb_bn, 0.15),
        "clean_ridge_hybrid_bn": (blend_p, o_ridge_hyb, 0.15),
        "clean_dual_mono": (prior, o_dual_mono, 0.15),
        "clean_dual_hybrid": (prior, o_dual_hyb, 0.15),
    }


def window_summary(scores, outcomes, display_floor, y, kinds):
    kinds = np.asarray(kinds)
    k = kinds == "known"
    u = kinds == "unknown"
    n = kinds == "noise"
    max_s = scores.max(axis=1)
    top1_hit = (
        y[np.arange(len(y)), scores.argmax(axis=1)] if len(y) else np.zeros(len(scores), bool)
    )
    acc = outcomes == "known"
    named = acc & (max_s >= display_floor)
    emp = int((acc & ~named).sum())
    hit = int((named & k & top1_hit).sum())
    tot = int(acc.sum())
    res = {
        "decisions": dict(Counter(outcomes.tolist())),
        "known_top1": int((k & top1_hit).sum()) if k.any() else 0,
        "known_top1_rate": float((k & top1_hit).sum() / k.sum()) if k.any() else None,
        "accepted_known": tot,
        "correct_named_known": hit,
        "wrong_named_known": int((named & ~(k & top1_hit)).sum()),
        "empty_known": emp,
        "accepted_precision": hit / tot if tot else None,
        "unknown_accepted": int((acc & u).sum()),
        "unknown_named_accepted": int((named & u).sum()),
        "noise_accepted": int((acc & n).sum()),
    }
    if k.any():
        res["macro_f1_at_0_15"] = float(
            f1_score(y[k], scores[k] >= 0.15, average="macro", zero_division=0)
        )
        res["known_false_unknown"] = float(((outcomes == "unknown") & k).sum() / k.sum())
    if u.any():
        res["unknown_recall"] = float(((outcomes == "unknown") & u).sum() / u.sum())
        mixed = u & y.any(axis=1)
        if mixed.any():
            top4 = np.argsort(-scores, axis=1, kind="stable")[:, :4]
            ret = np.take_along_axis(y, top4, axis=1).any(axis=1)
            res["mixed_flagged_retained"] = int(((outcomes == "unknown") & mixed & ret).sum())
            res["mixed_total"] = int(mixed.sum())
    if n.any():
        res["noise_recall"] = float(((outcomes == "noise") & n).sum() / n.sum())
        res["noise_f1"] = float(f1_score(n, outcomes == "noise", zero_division=0))
    return res


def paired_vs(pols, ref_name, y, kinds, groups):
    kinds = np.asarray(kinds)
    groups = np.asarray(groups)
    k, u = kinds == "known", kinds == "unknown"
    rs, ro, rfl = pols[ref_name]
    rhit = y[np.arange(len(y)), rs.argmax(axis=1)] if len(y) else np.zeros(len(rs), bool)
    r_cn = (ro == "known") & (rs.max(1) >= rfl) & rhit
    out = {}
    for name, (s, o, fl) in pols.items():
        if name == ref_name:
            continue
        hit = y[np.arange(len(y)), s.argmax(axis=1)] if len(y) else np.zeros(len(s), bool)
        cn = (o == "known") & (s.max(1) >= fl) & hit
        entry = {}
        if k.any() and len(set(groups[k])) >= 2:
            entry["known_top1"] = interval(hit[k].astype(float) - rhit[k].astype(float), groups[k])
            entry["correct_named"] = interval(
                cn[k].astype(float) - r_cn[k].astype(float), groups[k]
            )
        if u.any() and len(set(groups[u])) >= 2:
            entry["unknown_recall"] = interval(
                (o == "unknown")[u].astype(float) - (ro == "unknown")[u].astype(float), groups[u]
            )
            entry["unknown_false_known"] = interval(
                (o == "known")[u].astype(float) - (ro == "known")[u].astype(float), groups[u]
            )
        out[name] = entry
    return out


def bg_events(outcomes_by_file):
    """Report windows, event runs, events/hr, persistent runs, and known windows."""
    prof = alert_profile(outcomes_by_file)
    events = long_events = 0
    for seq in outcomes_by_file.values():
        flag = np.asarray(seq) == "unknown"
        change = np.diff(np.r_[False, flag, False].astype(int))
        runs = np.flatnonzero(change == -1) - np.flatnonzero(change == 1)
        events += len(runs)
        long_events += int((runs >= 3).sum())
    hours = prof["hours"]
    return {
        **prof,
        "alert_events": events,
        "long_events": long_events,
        "events_per_hour": round(events / hours, 2) if hours else 0.0,
    }


def score_files(items, classes, bn_enc, perch_cache, bundle, bank, cfg, noise_t):
    clips, slices = [], []
    for item in items:
        wave = item["wave"]
        n_seg = max(1, math.ceil(len(wave) / 128000))
        a = len(clips)
        for j in range(n_seg):
            c = wave[j * 128000 : (j + 1) * 128000]
            clips.append(np.pad(c, (0, 128000 - len(c))))
        slices.append((a, len(clips)))
    ev = encode_bn(clips, bn_enc, bundle, bank)
    pe_p, pe_o = perch_cache.encode(clips)
    pols = build_all_systems(ev, pe_p, pe_o, cfg, noise_t)
    summary, per_file = {}, {}
    for name, (scores, outcomes, floor) in pols.items():
        decs, hits, c_acc, w_acc, e_acc = [], 0, 0, 0, 0
        frows = []
        for item, (a, b) in zip(items, slices, strict=True):
            d = recording_decision(outcomes[a:b].tolist())
            decs.append(d)
            useful = [i for i in range(a, b) if outcomes[i] != "noise"] or list(range(a, b))
            maxima = scores[useful].max(axis=0)
            top_sp = classes[int(maxima.argmax())]
            top_v = float(maxima.max())
            is_hit = top_sp in item["labels"]
            is_empty = d == "known" and top_v < floor
            is_named_ok = d == "known" and top_v >= floor and is_hit
            hits += int(is_hit)
            if d == "known":
                if is_empty:
                    e_acc += 1
                elif is_hit:
                    c_acc += 1
                else:
                    w_acc += 1
            frows.append(
                {
                    "id": item["id"],
                    "site": item.get("site"),
                    "local": item.get("local", True),
                    "decision": d,
                    "first_hit": is_hit,
                    "named_correct": is_named_ok,
                    "empty_known": is_empty,
                }
            )
        per_file[name] = frows
        summary[name] = {
            "files": len(items),
            "decisions": dict(Counter(decs)),
            "first_hits": hits,
            "correct_accepts": c_acc,
            "wrong_accepts": w_acc,
            "empty_accepts": e_acc,
        }
    return summary, per_file


def calibrate_on_clean_splits(bn_enc, perch_cache, bundle, bank, classes, noise_t):
    """Fit clean-aligned ridge on clean_train and calibrate all open-set policies on clean_cal."""
    pool = [json.loads(line) for line in (ALIGN_DIR / "clean_pool.jsonl").read_text().splitlines()]
    tr_rows = [r for r in pool if r["clean_split"] == "clean_train"]
    cal_rows = [r for r in pool if r["clean_split"] == "clean_cal"]

    print(f"Encoding clean_train ({len(tr_rows)}) and clean_cal ({len(cal_rows)})...", flush=True)
    tr_known = [r for r in tr_rows if r["kind"] == "known"]
    tr_ev = encode_bn(load_row_clips(tr_known), bn_enc, bundle, bank)
    tr_y = np.array([[c in r["labels"] for c in classes] for r in tr_known], dtype=bool)
    tr_g = [r["clean_group"] for r in tr_known]
    ridge_models = fit_clean_ridge(tr_ev["embedding"], tr_y, tr_g)

    cal_clips = load_row_clips(cal_rows)
    cal_ev = encode_bn(cal_clips, bn_enc, bundle, bank)
    cal_pe_p, cal_pe_o = perch_cache.encode(cal_clips)
    perch_cache.save()
    cal_y = np.array([[c in r["labels"] for c in classes] for r in cal_rows], dtype=bool)
    cal_kinds = np.array([r["kind"] for r in cal_rows])
    cal_groups = np.array([r["clean_group"] for r in cal_rows])

    # Select ridge blend alpha strictly on clean_cal known rows!
    cal_ridge = predict_clean_ridge(ridge_models, cal_ev["embedding"])
    k_mask = cal_kinds == "known"
    alpha_scores = {}
    best_alpha = (0.0, (-1, -1.0))
    for alpha in (0.0, 0.10, 0.20, 0.35, 0.50):
        bl = blend_clean_scores(cal_ev["prior"], cal_ridge, alpha=alpha)
        hits = int(cal_y[k_mask][np.arange(k_mask.sum()), bl[k_mask].argmax(axis=1)].sum())
        mf1 = float(f1_score(cal_y[k_mask], bl[k_mask] >= 0.15, average="macro", zero_division=0))
        alpha_scores[str(alpha)] = {"top1": hits, "macro_f1_at_0_15": round(mf1, 4)}
        rank = (hits, round(mf1, 4))
        if alpha > 0 and rank > best_alpha[1]:
            best_alpha = (alpha, rank)
    ridge_alpha = best_alpha[0]
    cal_blend = blend_clean_scores(cal_ev["prior"], cal_ridge, alpha=ridge_alpha)

    # Calibrate ALL open-set policies strictly on clean_cal (zero misaligned 4-min WG files!)
    pol_bn_mono = select_monotonic_policy(
        cal_ev["prior"],
        cal_ev["prior"],
        cal_ev["context"],
        cal_ev["base_noise"],
        cal_kinds,
        noise_t,
        low_local_as_unknown=True,
        max_false_unknown=0.20,
    )
    pol_dual_mono = select_dual_policy(
        cal_ev["prior"],
        cal_ev["prior"],
        cal_ev["context"],
        cal_pe_p,
        cal_pe_o,
        cal_ev["base_noise"],
        cal_kinds,
        noise_t,
        low_local_as_unknown=True,
        max_false_unknown=0.20,
    )
    pol_hyb_bn = select_clean_hybrid_policy(
        cal_ev["prior"],
        cal_ev["prior"],
        cal_ev["context"],
        cal_ev["base_out"],
        cal_ev["base_noise"],
        cal_kinds,
        noise_t,
        use_dual=False,
        max_false_unknown=0.20,
    )
    pol_ridge_hyb = select_clean_hybrid_policy(
        cal_blend,
        cal_ev["prior"],
        cal_ev["context"],
        cal_ev["base_out"],
        cal_ev["base_noise"],
        cal_kinds,
        noise_t,
        use_dual=False,
        max_false_unknown=0.20,
    )
    pol_dual_hyb = select_clean_hybrid_policy(
        cal_ev["prior"],
        cal_ev["prior"],
        cal_ev["context"],
        cal_ev["base_out"],
        cal_ev["base_noise"],
        cal_kinds,
        noise_t,
        use_dual=True,
        perch_prior=cal_pe_p,
        perch_out=cal_pe_o,
        max_false_unknown=0.20,
    )

    # 5-fold GroupKFold OOF check on clean_cal (310 disjoint source groups)
    gkf = GroupKFold(5)
    oof_bn = np.empty(len(cal_rows), dtype="U10")
    oof_hyb = np.empty(len(cal_rows), dtype="U10")
    oof_dhyb = np.empty(len(cal_rows), dtype="U10")
    for tr, te in gkf.split(cal_rows, cal_kinds, cal_groups):
        p1 = select_monotonic_policy(
            cal_ev["prior"][tr],
            cal_ev["prior"][tr],
            cal_ev["context"][tr],
            cal_ev["base_noise"][tr],
            cal_kinds[tr],
            noise_t,
            low_local_as_unknown=True,
            max_false_unknown=0.20,
        )
        p2 = select_clean_hybrid_policy(
            cal_ev["prior"][tr],
            cal_ev["prior"][tr],
            cal_ev["context"][tr],
            cal_ev["base_out"][tr],
            cal_ev["base_noise"][tr],
            cal_kinds[tr],
            noise_t,
            use_dual=False,
            max_false_unknown=0.20,
        )
        p3 = select_clean_hybrid_policy(
            cal_ev["prior"][tr],
            cal_ev["prior"][tr],
            cal_ev["context"][tr],
            cal_ev["base_out"][tr],
            cal_ev["base_noise"][tr],
            cal_kinds[tr],
            noise_t,
            use_dual=True,
            perch_prior=cal_pe_p[tr],
            perch_out=cal_pe_o[tr],
            max_false_unknown=0.20,
        )
        oof_bn[te] = np.where(
            cal_ev["silent"][te],
            "noise",
            monotonic_decisions(
                cal_ev["prior"][te],
                cal_ev["prior"][te],
                cal_ev["context"][te],
                cal_ev["base_noise"][te],
                noise_t,
                p1,
            ),
        )
        oof_hyb[te] = np.where(
            cal_ev["silent"][te],
            "noise",
            clean_hybrid_decisions(
                cal_ev["prior"][te],
                cal_ev["prior"][te],
                cal_ev["context"][te],
                cal_ev["base_out"][te],
                cal_ev["base_noise"][te],
                noise_t,
                p2,
            ),
        )
        oof_dhyb[te] = np.where(
            cal_ev["silent"][te],
            "noise",
            clean_hybrid_decisions(
                cal_ev["prior"][te],
                cal_ev["prior"][te],
                cal_ev["context"][te],
                cal_ev["base_out"][te],
                cal_ev["base_noise"][te],
                noise_t,
                p3,
                perch_prior=cal_pe_p[te],
                perch_out=cal_pe_o[te],
            ),
        )

    _, bn_gap = monotonic_scores(cal_ev["prior"], cal_ev["context"])
    _, dual_gap = dual_open_set_signals(cal_ev["prior"], cal_ev["context"], cal_pe_p, cal_pe_o)
    bio_u = cal_kinds == "unknown"
    k_hit = k_mask & cal_y[np.arange(len(cal_y)), cal_ev["prior"].argmax(axis=1)]
    auc_mask = k_hit | bio_u

    cfg = {
        "ridge_models": ridge_models,
        "ridge_alpha": ridge_alpha,
        "pol_bn_mono": pol_bn_mono,
        "pol_dual_mono": pol_dual_mono,
        "pol_hyb_bn": pol_hyb_bn,
        "pol_ridge_hyb": pol_ridge_hyb,
        "pol_dual_hyb": pol_dual_hyb,
    }
    cal_pols = build_all_systems(cal_ev, cal_pe_p, cal_pe_o, cfg, noise_t)
    cal_report = {
        "clean_train_known": len(tr_known),
        "clean_cal_rows": len(cal_rows),
        "clean_cal_groups": len(set(cal_groups)),
        "ridge_alpha_grid": alpha_scores,
        "selected_ridge_alpha": ridge_alpha,
        "selected_policies": {
            "clean_mapped_mono": pol_bn_mono._asdict(),
            "clean_dual_mono": pol_dual_mono._asdict(),
            "clean_hybrid_bn": pol_hyb_bn._asdict(),
            "clean_ridge_hybrid_bn": pol_ridge_hyb._asdict(),
            "clean_dual_hybrid": pol_dual_hyb._asdict(),
        },
        "clean_cal_aucs": {
            "baseline_novelty_auc": float(
                roc_auc_score(bio_u[auc_mask], cal_ev["base_nov"][auc_mask])
            ),
            "bn_gap_auc": float(roc_auc_score(bio_u[auc_mask], bn_gap[auc_mask])),
            "dual_gap_auc": float(roc_auc_score(bio_u[auc_mask], dual_gap[auc_mask])),
        },
        "in_sample_clean_cal": {
            k: window_summary(s, o, fl, cal_y, cal_kinds) for k, (s, o, fl) in cal_pols.items()
        },
        "oof_clean_cal": {
            "clean_mapped_mono": window_summary(cal_ev["prior"], oof_bn, 0.15, cal_y, cal_kinds),
            "clean_hybrid_bn": window_summary(cal_ev["prior"], oof_hyb, 0.15, cal_y, cal_kinds),
            "clean_dual_hybrid": window_summary(cal_ev["prior"], oof_dhyb, 0.15, cal_y, cal_kinds),
        },
    }
    print(
        "CLEAN_CAL AUCs:",
        {k: round(v, 3) for k, v in cal_report["clean_cal_aucs"].items()},
        "policies:",
        {k: (v["tau_local"], v["tau_gap"]) for k, v in cal_report["selected_policies"].items()},
        flush=True,
    )
    print(
        "CLEAN_CAL OOF (corr_named, u_rec, u_acc):",
        {
            k: (v["correct_named_known"], round(v["unknown_recall"], 3), v["unknown_accepted"])
            for k, v in cal_report["oof_clean_cal"].items()
        },
        flush=True,
    )
    return cfg, cal_report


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
    perch_enc = PerchEncoder(classes, device="cpu")
    perch_cache = PerchCache(perch_enc)

    # 0. Calibrate strictly on clean_train / clean_cal (ZERO misaligned 4-min WG files)
    cfg, cal_rep = calibrate_on_clean_splits(bn_enc, perch_cache, bundle, bank, classes, noise_t)

    # Load pre-existing Perch archives for original + expansion
    orig_pe = np.load(PERCH_DIR / "original.npz", allow_pickle=True)
    exp_rows = [
        json.loads(line)
        for line in (DATA / "expansion/experiments/audio_transfer/manifest.jsonl")
        .read_text()
        .splitlines()
    ]
    exp_pe = np.load(PERCH_DIR / "expansion.npz", allow_pickle=True)

    # 1. Raw Original Western Ghats Test (UNTOUCHED) + Timing-Passing Subset
    test_idx = np.flatnonzero(splits == "test")
    test_rows = [rows[i] for i in test_idx]
    test_y = np.array([[c in r["labels"] for c in classes] for r in test_rows], dtype=bool)
    test_kinds = np.array([r["kind"] for r in test_rows])
    test_groups = np.array([session(r) for r in test_rows])
    test_ev = encode_bn(load_row_clips(test_rows), bn_enc, bundle, bank)
    test_pols = build_all_systems(
        test_ev, orig_pe["prior"][test_idx], orig_pe["context"][test_idx, 0], cfg, noise_t
    )
    timing_files = json.loads((MODELS / "acoustic_targeted/timing.json").read_text())["files"]
    pass_mask = np.array(
        [
            (not r["source"].startswith("Western"))
            or timing_files.get(r["path"].split("/")[-1], {}).get("alignment_percentile", 0.0)
            >= 0.95
            for r in test_rows
        ],
        dtype=bool,
    )
    orig_test_rep = {
        "all_1598": {
            "policies": {
                k: window_summary(s, o, fl, test_y, test_kinds)
                for k, (s, o, fl) in test_pols.items()
            },
            "paired_vs_baseline": paired_vs(test_pols, "baseline", test_y, test_kinds, test_groups),
        },
        "timing_passing_subset": {
            "windows": int(pass_mask.sum()),
            "policies": {
                k: window_summary(
                    s[pass_mask], o[pass_mask], fl, test_y[pass_mask], test_kinds[pass_mask]
                )
                for k, (s, o, fl) in test_pols.items()
            },
        },
    }
    print(
        "1. Original test (top1/756, corr_named, u_rec, unf_acc, mix_ret):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                round(v["unknown_recall"], 3),
                v["unknown_accepted"],
                v.get("mixed_flagged_retained"),
            )
            for k, v in orig_test_rep["all_1598"]["policies"].items()
        },
        flush=True,
    )

    # 2. Exhaustive 41-file Held-out Paired Cohort: Raw WG vs Timing-Verified Paired Type A!
    paired_rep = {}
    for variant in ("paired_raw", "paired_aligned"):
        prows = [
            json.loads(line) for line in (ALIGN_DIR / f"{variant}.jsonl").read_text().splitlines()
        ]
        py = np.array([[c in r["labels"] for c in classes] for r in prows], dtype=bool)
        pk = np.array([r["kind"] for r in prows])
        pg = np.array([r["group"] for r in prows])
        pclips = load_row_clips(prows)
        pev = encode_bn(pclips, bn_enc, bundle, bank)
        ppe_p, ppe_o = perch_cache.encode(pclips)
        perch_cache.save()
        ppols = build_all_systems(pev, ppe_p, ppe_o, cfg, noise_t)
        unseen_m = np.array([r["pair_role"] == "unseen_eval_pair" for r in prows], dtype=bool)
        ge5_m = np.array([r["pair_tier"] == "high_confidence_ge5" for r in prows], dtype=bool)
        paired_rep[variant] = {
            "all_41_files": {
                "policies": {
                    k: window_summary(s, o, fl, py, pk) for k, (s, o, fl) in ppols.items()
                },
                "paired_vs_baseline": paired_vs(ppols, "baseline", py, pk, pg),
            },
            "ge5_31_files": {
                k: window_summary(s[ge5_m], o[ge5_m], fl, py[ge5_m], pk[ge5_m])
                for k, (s, o, fl) in ppols.items()
            },
            "unseen_13_files": {
                k: window_summary(s[unseen_m], o[unseen_m], fl, py[unseen_m], pk[unseen_m])
                for k, (s, o, fl) in ppols.items()
            },
        }
        print(
            f"2. {variant} /816k,503u (top1, corr_named, wrong_named, u_rec, unf_acc):",
            {
                k: (
                    v["known_top1"],
                    v["correct_named_known"],
                    v["wrong_named_known"],
                    round(v["unknown_recall"], 3),
                    v["unknown_accepted"],
                )
                for k, v in paired_rep[variant]["all_41_files"]["policies"].items()
            },
            flush=True,
        )

    # 3. 39 Reserved WG
    held_paths, _, _ = checked_files()
    res_rows = reserved_windows(held_paths, classes)
    res_y = np.array([[c in r["labels"] for c in classes] for r in res_rows], dtype=bool)
    res_k = np.array([r["kind"] for r in res_rows])
    res_g = np.array([r.get("group") or r.get("session") or session(r) for r in res_rows])
    res_clips = load_row_clips(res_rows)
    res_ev = encode_bn(res_clips, bn_enc, bundle, bank)
    res_pe_p, res_pe_o = perch_cache.encode(res_clips)
    res_pols = build_all_systems(res_ev, res_pe_p, res_pe_o, cfg, noise_t)
    res_rep = {
        "policies": {
            k: window_summary(s, o, fl, res_y, res_k) for k, (s, o, fl) in res_pols.items()
        },
        "paired_vs_baseline": paired_vs(res_pols, "baseline", res_y, res_k, res_g),
    }
    print(
        "3. Reserved WG /379k,464u (top1, corr_named, u_rec, unf_acc):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                round(v["unknown_recall"], 3),
                v["unknown_accepted"],
            )
            for k, v in res_rep["policies"].items()
        },
        flush=True,
    )

    # 4. Timed External India (286k / 655u)
    ti_idx = [
        i for i, r in enumerate(exp_rows) if r["split"] == "holdout" and r["source"] == "strong"
    ]
    ti_rows = [exp_rows[i] for i in ti_idx]
    ti_y = np.array([[c in r["labels"] for c in classes] for r in ti_rows], dtype=bool)
    ti_k = np.array([r["kind"] for r in ti_rows])
    ti_g = np.array([r["group"] for r in ti_rows])
    ti_ev = encode_bn(load_row_clips(ti_rows), bn_enc, bundle, bank)
    ti_pols = build_all_systems(
        ti_ev, exp_pe["prior"][ti_idx], exp_pe["context"][ti_idx, 0], cfg, noise_t
    )
    ti_rep = {
        "policies": {k: window_summary(s, o, fl, ti_y, ti_k) for k, (s, o, fl) in ti_pols.items()},
        "paired_vs_baseline": paired_vs(ti_pols, "baseline", ti_y, ti_k, ti_g),
    }
    print(
        "4. Timed India /286k,655u (top1, corr_named, u_rec, unf_acc):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                round(v["unknown_recall"], 3),
                v["unknown_accepted"],
            )
            for k, v in ti_rep["policies"].items()
        },
        flush=True,
    )

    # 5. 70 Focal Birds
    focal_dir = DATA / "expansion/datasets/focal_check"
    focal_items = [
        {
            "id": r["id"],
            "labels": [r["species"]],
            "wave": decode_audio(focal_dir / r["id"], sample_rate_target=32000, local_only=True),
        }
        for r in json.loads((focal_dir / "inventory.json").read_text())
    ]
    focal_rep, _ = score_files(
        focal_items, classes, bn_enc, perch_cache, bundle, bank, cfg, noise_t
    )
    print(
        "5. 70 Focal birds (hits, corr, wrong, unk):",
        {
            k: (
                v["first_hits"],
                v["correct_accepts"],
                v["wrong_accepts"],
                v["decisions"].get("unknown", 0),
            )
            for k, v in focal_rep.items()
        },
        flush=True,
    )

    # 6. 657 Verified Unfamiliar Indian Calls
    ver_rows = verified_rows(classes, held_paths)
    ver_y = np.zeros((len(ver_rows), len(classes)), dtype=bool)
    ver_k = np.array(["unknown"] * len(ver_rows))
    ver_g = np.array([r["group"] for r in ver_rows])
    ver_clips = load_row_clips(ver_rows)
    ver_ev = encode_bn(ver_clips, bn_enc, bundle, bank)
    ver_pe_p, ver_pe_o = perch_cache.encode(ver_clips)
    ver_pols = build_all_systems(ver_ev, ver_pe_p, ver_pe_o, cfg, noise_t)
    ver_rep = {
        "policies": {
            k: window_summary(s, o, fl, ver_y, ver_k) for k, (s, o, fl) in ver_pols.items()
        },
        "paired_vs_baseline": paired_vs(ver_pols, "baseline", ver_y, ver_k, ver_g),
    }
    print(
        "6. Verified unfam /657 (u_rec, fk):",
        {
            k: (round(v["unknown_recall"], 3), v["unknown_accepted"])
            for k, v in ver_rep["policies"].items()
        },
        flush=True,
    )

    # 7. 60 WABAD Dong Nai (310 mixed + 515 unfamiliar)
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
    wab_pe_p, wab_pe_o = perch_cache.encode(w_clips)
    wab_pols = build_all_systems(wab_ev, wab_pe_p, wab_pe_o, cfg, noise_t)
    wab_rep = {}
    for kind in ("mixed", "unfamiliar"):
        idx = np.array([i for i, r in enumerate(w_refs) if r["kind"] == kind])
        sub_y = np.array([[c in w_refs[i]["local"] for c in classes] for i in idx], dtype=bool)
        sub_k = np.array(["known" if kind == "mixed" else "unknown"] * len(idx))
        sub_g = np.array([w_refs[i]["file"] for i in idx])
        sub_pols = {k: (s[idx], o[idx], fl) for k, (s, o, fl) in wab_pols.items()}
        wab_rep[kind] = {
            "policies": {
                k: window_summary(s, o, fl, sub_y, sub_k) for k, (s, o, fl) in sub_pols.items()
            },
            "paired_vs_baseline": paired_vs(sub_pols, "baseline", sub_y, sub_k, sub_g),
        }
        if kind == "mixed":
            for k, (s, o, _) in sub_pols.items():
                top4 = np.argsort(-s, axis=1, kind="stable")[:, :4]
                ret = np.take_along_axis(sub_y, top4, axis=1).any(axis=1)
                wab_rep[kind]["policies"][k]["flagged_retained"] = int(
                    ((o == "unknown") & ret).sum()
                )
    print(
        "7a. WABAD unfam /515 (u_rec, named_fk, empty):",
        {
            k: (round(v["unknown_recall"], 3), v["unknown_named_accepted"], v["empty_known"])
            for k, v in wab_rep["unfamiliar"]["policies"].items()
        },
        flush=True,
    )
    print(
        "7b. WABAD mixed /310 (top1, corr, wrong, empty, flag_ret):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                v["wrong_named_known"],
                v["empty_known"],
                v["flagged_retained"],
            )
            for k, v in wab_rep["mixed"]["policies"].items()
        },
        flush=True,
    )

    # 8. New WABAD BERB + BRCAS (122 timed unfamiliar windows)
    wb_dir = MODVAL_DIR / "wabad"
    wb_inv = json.loads((wb_dir / "inventory.json").read_text())
    wb_clips, wb_groups = [], []
    for name, rec in sorted(wb_inv.items()):
        wave = decode_audio(wb_dir / name, sample_rate_target=32000, local_only=True)
        for start, kind, _, _ in annotated_windows(rec["boxes"], len(wave) / 32000.0, cset):
            if kind == "unfamiliar":
                wb_clips.append(wave[start * 32000 : (start + 4) * 32000])
                wb_groups.append(name)
    wb_ev = encode_bn(wb_clips, bn_enc, bundle, bank)
    wb_pe_p, wb_pe_o = perch_cache.encode(wb_clips)
    wb_pols = build_all_systems(wb_ev, wb_pe_p, wb_pe_o, cfg, noise_t)
    wb_y = np.zeros((len(wb_clips), len(classes)), dtype=bool)
    wb_k = np.array(["unknown"] * len(wb_clips))
    wb_rep = {k: window_summary(s, o, fl, wb_y, wb_k) for k, (s, o, fl) in wb_pols.items()}
    print(
        f"8. WABAD BERB+BRCAS /{len(wb_clips)} (u_rec, named_fk, empty):",
        {
            k: (round(v["unknown_recall"], 3), v["unknown_named_accepted"], v["empty_known"])
            for k, v in wb_rep.items()
        },
        flush=True,
    )

    # 9. 33 GPS-Verified BirdNET-Absent Field Frogs (576 windows)
    frog_inv = json.loads((ff.OUT / "inventory.json").read_text())
    frog_records = {
        k: {**r, "path": ff.OUT / k, "cohort": "new", "other_boxes": []}
        for k, r in frog_inv.items()
    }
    frog_records.update(paired_timed_records())
    verify_sites(frog_records, india.rows("type_A_metadata.csv"))
    f_clips, f_groups = [], []
    for key_id, rec in sorted(frog_records.items()):
        if not rec["gps_verified"]:
            continue
        wave = decode_audio(rec["path"], sample_rate_target=32000, local_only=True)
        dur = len(wave) / 32000.0
        good_boxes = [b for b in rec["boxes"] if valid_box(b, dur)]
        clips, fps = slice_clips(wave, MAX_SECONDS)
        wk = window_labels(good_boxes, rec["other_boxes"], len(clips))
        for i, label in enumerate(wk):
            if label == "annotated" and fps[i] is not None:
                f_clips.append(clips[i])
                f_groups.append(key_id)
    fr_ev = encode_bn(f_clips, bn_enc, bundle, bank)
    fr_pe_p, fr_pe_o = perch_cache.encode(f_clips)
    fr_pols = build_all_systems(fr_ev, fr_pe_p, fr_pe_o, cfg, noise_t)
    fr_y = np.zeros((len(f_clips), len(classes)), dtype=bool)
    fr_k = np.array(["unknown"] * len(f_clips))
    frog_rep = {
        "policies": {k: window_summary(s, o, fl, fr_y, fr_k) for k, (s, o, fl) in fr_pols.items()},
        "paired_vs_baseline": paired_vs(fr_pols, "baseline", fr_y, fr_k, np.array(f_groups)),
    }
    print(
        f"9. GPS Frogs /{len(f_clips)} (u_rec, fk):",
        {
            k: (round(v["unknown_recall"], 3), v["unknown_accepted"])
            for k, v in frog_rep["policies"].items()
        },
        flush=True,
    )

    # 10. ALL Background Controls: ESC-50 (/38), DEMAND indoor & outdoor, Warblr, Freefield1010!
    esc_clips = load_row_clips(esc_controls(rows))
    esc_ev = encode_bn(esc_clips, bn_enc, bundle, bank)
    esc_pe_p, esc_pe_o = perch_cache.encode(esc_clips)
    esc_pols = build_all_systems(esc_ev, esc_pe_p, esc_pe_o, cfg, noise_t)
    esc_rep = {k: dict(Counter(o.tolist())) for k, (_, o, _) in esc_pols.items()}

    dem_rows = list(background_rows())
    dem_clips = load_row_clips(dem_rows)
    dem_ev = encode_bn(dem_clips, bn_enc, bundle, bank)
    dem_pe_p, dem_pe_o = perch_cache.encode(dem_clips)
    dem_pols = build_all_systems(dem_ev, dem_pe_p, dem_pe_o, cfg, noise_t)
    dem_rep = {}
    for env in ("indoor", "outdoor"):
        by_path = defaultdict(list)
        for i, r in enumerate(dem_rows):
            if r["kind"] == env:
                by_path[r["path"]].append(i)
        dem_rep[env] = {
            k: bg_events({p: o[idxs].tolist() for p, idxs in by_path.items()})
            for k, (_, o, _) in dem_pols.items()
        }

    war_clips, war_slices, war_labels = [], [], []
    for lbl, audio in warblr_recordings():
        n_seg = max(1, math.ceil(len(audio) / 128000))
        a = len(war_clips)
        for j in range(n_seg):
            c = audio[j * 128000 : (j + 1) * 128000]
            war_clips.append(np.pad(c, (0, 128000 - len(c))))
        war_slices.append((a, len(war_clips)))
        war_labels.append(lbl)
    war_ev = encode_bn(war_clips, bn_enc, bundle, bank)
    war_pe_p, war_pe_o = perch_cache.encode(war_clips)
    war_pols = build_all_systems(war_ev, war_pe_p, war_pe_o, cfg, noise_t)
    war_rep = {
        lbl: {
            k: dict(
                Counter(
                    recording_decision(o[a:b].tolist())
                    for (a, b), row_lbl in zip(war_slices, war_labels, strict=True)
                    if row_lbl == lbl
                )
            )
            for k, (_, o, _) in war_pols.items()
        }
        for lbl in ("presence", "absence")
    }

    ff_dir = MODVAL_DIR / "freefield"
    ff_inv = json.loads((ff_dir / "inventory.json").read_text())
    ff_clips = []
    for r in ff_inv:
        audio = decode_audio(ff_dir / (r["id"] + ".wav"), sample_rate_target=32000, local_only=True)
        for start in (0, 4, 8):
            chunk = audio[start * 32000 : (start + 4) * 32000]
            ff_clips.append(np.pad(chunk, (0, 128000 - len(chunk))))
    ff_ev = encode_bn(ff_clips, bn_enc, bundle, bank)
    ff_pe_p, ff_pe_o = perch_cache.encode(ff_clips)
    ff_pols = build_all_systems(ff_ev, ff_pe_p, ff_pe_o, cfg, noise_t)
    ff_rep = {}
    for hb, label in ((0, "bird_absent_60"), (1, "bird_present_30")):
        idxs = [i for i, r in enumerate(ff_inv) if r["hasbird"] == hb]
        ff_rep[label] = {}
        for k, (scores, outs, floor) in ff_pols.items():
            runs = named = unk_w = 0
            decs = Counter()
            for i in idxs:
                st = outs[i * 3 : (i + 1) * 3]
                sc = scores[i * 3 : (i + 1) * 3]
                decs[recording_decision(st.tolist())] += 1
                u_arr = st == "unknown"
                unk_w += int(u_arr.sum())
                runs += int((u_arr & ~np.r_[False, u_arr[:-1]]).sum())
                named += int(((st == "known") & (sc.max(1) >= floor)).any())
            ff_rep[label][k] = {
                "recording_decisions": dict(decs),
                "unknown_windows": unk_w,
                "unknown_event_runs": runs,
                "events_per_hour": round(runs * 3600.0 / (10 * len(idxs)), 1),
                "clips_with_named_known": named,
            }
    print(
        "10a. DEMAND outdoor (ev/hr, unk_w, known_w):",
        {
            k: (v["events_per_hour"], v["unknown_windows"], v["known_windows"])
            for k, v in dem_rep["outdoor"].items()
        },
        flush=True,
    )
    print(
        "10b. Freefield absent /60 (ev/hr, runs, named_clips):",
        {
            k: (v["events_per_hour"], v["unknown_event_runs"], v["clips_with_named_known"])
            for k, v in ff_rep["bird_absent_60"].items()
        },
        flush=True,
    )
    print(
        "10c. Warblr absence /50:",
        war_rep["absence"],
        flush=True,
    )

    # 11. Synthetic 2-Call Overlap Candidate Recall (14 pairs)
    rng = np.random.default_rng(SEED)
    audio_entries = split_evidence("audio")
    a_sub = unique_groups([e for e in audio_entries if e[0]["kind"] == "known"], 25, rng)
    ov_clips, ov_tgts = [], []
    for i, (row, _) in enumerate(a_sub):
        other = a_sub[(i + 1) % len(a_sub)][0]
        if set(row["labels"]) == set(other["labels"]):
            continue
        s1, s2 = eval_clip(row), eval_clip(other)
        ratio = np.sqrt(np.mean(s1**2) + 1e-9) / np.sqrt(np.mean(s2**2) + 1e-9)
        ov = s1 + 0.7 * ratio * s2
        ov = ov / max(1, np.abs(ov).max())
        ov_clips.append(ov)
        ov_tgts.append(set(row["labels"]) | set(other["labels"]))
    ov_ev = encode_bn(ov_clips, bn_enc, bundle, bank)
    ov_pe_p, ov_pe_o = perch_cache.encode(ov_clips)
    ov_pols = build_all_systems(ov_ev, ov_pe_p, ov_pe_o, cfg, noise_t)
    ov_rep = {}
    for k, (scores, outs, _) in ov_pols.items():
        recs = []
        for p, o, tgt in zip(scores, outs, ov_tgts, strict=True):
            cands = (
                set()
                if o == "noise"
                else {
                    c.species for c in candidates_from(p, classes, "audio", limit=5, minimum=0.025)
                }
            )
            recs.append(len(tgt & cands) / len(tgt))
        ov_rep[k] = round(float(np.mean(recs)), 4)
    print("11. Synthetic 2-call overlap recall:", ov_rep, flush=True)

    # 12. Previously-scored Madhya Pradesh Type B Holdout (171 files, secondary confirmation ONLY)
    mp_inv = json.loads((india_b.OUT / "inventory.json").read_text())
    mp_items = [
        {
            "id": r["id"],
            "site": r["site"],
            "local": r["local"],
            "labels": r["labels"] if r["local"] else [],
            "wave": decode_audio(india_b.OUT / r["id"], sample_rate_target=32000, local_only=True),
        }
        for r in sorted(mp_inv.values(), key=lambda x: x["id"])
        if r["split"] == "holdout"
    ]
    _, mp_files = score_files(mp_items, classes, bn_enc, perch_cache, bundle, bank, cfg, noise_t)
    mp_rep = {}
    for name, frows in mp_files.items():
        loc = [r for r in frows if r["local"]]
        unf = [r for r in frows if not r["local"]]
        mp_rep[name] = {
            "local_66_first_hits": sum(r["first_hit"] for r in loc),
            "local_66_correct_accepts": sum(r["named_correct"] for r in loc),
            "local_66_wrong_accepts": sum(
                r["decision"] == "known" and not r["empty_known"] and not r["first_hit"]
                for r in loc
            ),
            "unfam_105_unknown": sum(r["decision"] == "unknown" for r in unf),
            "unfam_105_false_known": sum(r["decision"] == "known" for r in unf),
            "unfam_105_empty_known": sum(r["empty_known"] for r in unf),
        }
    print("12. Madhya Pradesh /66 local, /105 unfam:", mp_rep, flush=True)

    perch_cache.save()
    report = {
        "scope": "Clean alignment-verified calibration (clean_train + clean_cal, zero misaligned 4-min WG files) compared across 12 cohorts. Original benchmark untouched; Madhya Pradesh reported transparently as previously-scored secondary reference.",
        "calibration": cal_rep,
        "original_test": orig_test_rep,
        "paired_heldout": paired_rep,
        "reserved_western_ghats": res_rep,
        "timed_india": ti_rep,
        "focal_birds_70": focal_rep,
        "verified_unfamiliar": ver_rep,
        "wabad_dong_nai": wab_rep,
        "wabad_berb_brcas": wb_rep,
        "gps_frogs": frog_rep,
        "controls": {"esc50": esc_rep, "demand": dem_rep, "warblr": war_rep, "freefield": ff_rep},
        "synthetic_overlap_recall": ov_rep,
        "madhya_pradesh_secondary": mp_rep,
    }
    ALIGN_DIR.mkdir(parents=True, exist_ok=True)
    (ALIGN_DIR / "pipeline_comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Wrote", ALIGN_DIR / "pipeline_comparison.json", flush=True)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
