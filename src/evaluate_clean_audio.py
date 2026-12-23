"""Offline comparison of clean pretrained BirdNET/Perch audio models vs default and screened."""

import argparse
import json
import math
from collections import Counter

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
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files
from .check_audio_sessions import windows as reserved_windows
from .clean_audio import (
    DUAL_MONOTONIC_UNKNOWN,
    dual_monotonic_decisions,
    dual_open_set_signals,
    select_dual_policy,
)
from .config import MODELS, ROOT, SAMPLE_RATE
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
from .inference import WildlifeModels
from .monotonic_review import MONOTONIC_UNKNOWN, monotonic_decisions, monotonic_scores
from .perch import PerchEncoder
from .train_calls import load_inputs, session, session_splits

OUT = ROOT / "data/expansion/experiments/clean_audio"
PERCH_DIR = ROOT / "data/expansion/experiments/perch"


def encode_birdnet_clips(clips, encoder, bundle, screened_bundle):
    """Run one BirdNET 4-channel pass and score both baseline and screened_full."""
    priors, embs, ctxs = [], [], []
    with torch.jit.optimized_execution(False):
        for i in range(0, len(clips), 24):
            p, e, c = encoder.encode(clips[i : i + 24], 32000, return_context=True)
            priors.append(p)
            embs.append(e)
            ctxs.append(c)
    prior_m = np.concatenate(priors)
    emb = np.concatenate(embs)
    ctx4 = np.concatenate(ctxs)
    prior_leg, out_leg = legacy_inputs(prior_m, ctx4[:, :2], encoder.exact_matched)
    base_scores, base_noise, base_nov, base_out = score_windows(
        bundle, prior_leg, emb, out_leg, encoder.exact_matched
    )
    sc_scores, _, _, sc_out = score_windows(
        screened_bundle, prior_m, emb, ctx4[:, :2], encoder.matched
    )
    reduced = resample_poly(np.stack(clips), SAMPLE_RATE, 32000, axis=1)
    silent = np.array([audio_quality(x) < 0.025 for x in reduced])
    return {
        "prior": prior_m,
        "context": ctx4,
        "base_scores": base_scores,
        "base_noise": base_noise,
        "base_nov": base_nov,
        "base_out": np.where(silent, "noise", base_out),
        "sc_scores": sc_scores,
        "sc_out": np.where(silent, "noise", sc_out),
        "silent": silent,
    }


def encode_perch_clips(clips, perch_enc):
    priors, outs = [], []
    for i in range(0, len(clips), 16):
        p, _, o = perch_enc.encode(clips[i : i + 16])
        priors.append(p)
        outs.append(o)
    return np.concatenate(priors), np.concatenate(outs)[:, 0]


def load_row_clips(rows):
    clips_all = [None] * len(rows)
    for ids, batch in window_batches(rows, batch_size=24):
        for i, c in zip(ids, batch, strict=True):
            clips_all[i] = c
    if any(c is None for c in clips_all):
        raise ValueError("Missing window clips")
    return clips_all


def build_policies(ev, perch_prior, perch_out, noise_t):
    """Return (scores, outcomes) for all six frozen systems on identical windows."""
    silent = ev["silent"]
    bn_mono_def = np.where(
        silent,
        "noise",
        monotonic_decisions(
            ev["base_scores"],
            ev["prior"],
            ev["context"],
            ev["base_noise"],
            noise_t,
            MONOTONIC_UNKNOWN,
        ),
    )
    bn_mono_map = np.where(
        silent,
        "noise",
        monotonic_decisions(
            ev["prior"],
            ev["prior"],
            ev["context"],
            ev["base_noise"],
            noise_t,
            MONOTONIC_UNKNOWN,
        ),
    )
    dual_def = np.where(
        silent,
        "noise",
        dual_monotonic_decisions(
            ev["base_scores"],
            ev["prior"],
            ev["context"],
            perch_prior,
            perch_out,
            ev["base_noise"],
            noise_t,
            DUAL_MONOTONIC_UNKNOWN,
        ),
    )
    dual_map = np.where(
        silent,
        "noise",
        dual_monotonic_decisions(
            ev["prior"],
            ev["prior"],
            ev["context"],
            perch_prior,
            perch_out,
            ev["base_noise"],
            noise_t,
            DUAL_MONOTONIC_UNKNOWN,
        ),
    )
    return {
        "baseline": (ev["base_scores"], ev["base_out"], 0.15),
        "screened_full": (ev["sc_scores"], ev["sc_out"], 0.0),
        "default_bn_mono": (ev["base_scores"], bn_mono_def, 0.15),
        "mapped_bn_mono": (ev["prior"], bn_mono_map, 0.15),
        "default_dual_mono": (ev["base_scores"], dual_def, 0.15),
        "mapped_bn_dual_mono": (ev["prior"], dual_map, 0.15),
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
    if u.any():
        res["unknown_recall"] = float(((outcomes == "unknown") & u).sum() / u.sum())
    if k.any():
        res["known_false_unknown"] = float(((outcomes == "unknown") & k).sum() / k.sum())
        kh = k & top1_hit
        if kh.any():
            res["known_hit_false_unknown"] = float(((outcomes == "unknown") & kh).sum() / kh.sum())
    if n.any():
        res["noise_recall"] = float(((outcomes == "noise") & n).sum() / n.sum())
        res["noise_f1"] = float(f1_score(n, outcomes == "noise", zero_division=0))
    return res


def validation_oof_report(ev, pe_p, pe_out, rows, y, noise_t):
    kinds = np.array([r["kind"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    groups = np.array([session(r) for r in rows])
    gkf = GroupKFold(5)
    oof_map_dual = np.empty(len(rows), dtype="U10")
    oof_def_dual = np.empty(len(rows), dtype="U10")
    folds = []
    for tr, te in gkf.split(rows, kinds, groups):
        p_map = select_dual_policy(
            ev["prior"][tr],
            ev["prior"][tr],
            ev["context"][tr],
            pe_p[tr],
            pe_out[tr],
            ev["base_noise"][tr],
            kinds[tr],
            noise_t,
        )
        p_def = select_dual_policy(
            ev["base_scores"][tr],
            ev["prior"][tr],
            ev["context"][tr],
            pe_p[tr],
            pe_out[tr],
            ev["base_noise"][tr],
            kinds[tr],
            noise_t,
        )
        folds.append([p_map.tau_local, p_map.tau_gap])
        oof_map_dual[te] = np.where(
            ev["silent"][te],
            "noise",
            dual_monotonic_decisions(
                ev["prior"][te],
                ev["prior"][te],
                ev["context"][te],
                pe_p[te],
                pe_out[te],
                ev["base_noise"][te],
                noise_t,
                p_map,
            ),
        )
        oof_def_dual[te] = np.where(
            ev["silent"][te],
            "noise",
            dual_monotonic_decisions(
                ev["base_scores"][te],
                ev["prior"][te],
                ev["context"][te],
                pe_p[te],
                pe_out[te],
                ev["base_noise"][te],
                noise_t,
                p_def,
            ),
        )
    _, bn_gap = monotonic_scores(ev["prior"], ev["context"])
    _, dual_gap = dual_open_set_signals(ev["prior"], ev["context"], pe_p, pe_out)
    u_field = (kinds == "unknown") & (sources != "ESC-50")
    kh_map = (kinds == "known") & y[np.arange(len(y)), ev["prior"].argmax(axis=1)]
    kh_def = (kinds == "known") & y[np.arange(len(y)), ev["base_scores"].argmax(axis=1)]
    return {
        "groups": len(set(groups)),
        "folds_mapped_dual": folds,
        "field_auc_bn_gap_on_mapped_hits": float(
            roc_auc_score(u_field[kh_map | u_field], bn_gap[kh_map | u_field])
        ),
        "field_auc_dual_gap_on_mapped_hits": float(
            roc_auc_score(u_field[kh_map | u_field], dual_gap[kh_map | u_field])
        ),
        "field_auc_dual_gap_on_default_hits": float(
            roc_auc_score(u_field[kh_def | u_field], dual_gap[kh_def | u_field])
        ),
        "oof_mapped_bn_dual_mono": window_summary(ev["prior"], oof_map_dual, 0.15, y, kinds),
        "oof_default_dual_mono": window_summary(ev["base_scores"], oof_def_dual, 0.15, y, kinds),
    }


def score_file_cohort(items, classes, bn_enc, perch_enc, bundle, screened_bundle, noise_t):
    """Evaluate whole recordings using WildlifeModels segment aggregation."""
    clips, slices = [], []
    for item in items:
        wave = item["wave"]
        n_seg = max(1, math.ceil(len(wave) / 128000))
        a = len(clips)
        for j in range(n_seg):
            c = wave[j * 128000 : (j + 1) * 128000]
            clips.append(np.pad(c, (0, 128000 - len(c))))
        slices.append((a, len(clips)))
    ev = encode_birdnet_clips(clips, bn_enc, bundle, screened_bundle)
    pe_p, pe_out = encode_perch_clips(clips, perch_enc)
    pols = build_policies(ev, pe_p, pe_out, noise_t)
    summary = {}
    per_file = {}
    for name, (scores, outcomes, floor) in pols.items():
        decs, hits, c_acc, w_acc, e_acc = [], 0, 0, 0, 0
        file_rows = []
        for item, (a, b) in zip(items, slices, strict=True):
            seg_o = outcomes[a:b]
            d = recording_decision(seg_o.tolist())
            decs.append(d)
            useful = [i for i in range(a, b) if outcomes[i] != "noise"] or list(range(a, b))
            maxima = scores[useful].max(axis=0)
            top_sp = classes[int(maxima.argmax())]
            top_v = float(maxima.max())
            is_hit = top_sp in item["labels"]
            is_empty = d == "known" and top_v < floor
            is_named_correct = d == "known" and top_v >= floor and is_hit
            hits += int(is_hit)
            if d == "known":
                if is_empty:
                    e_acc += 1
                elif is_hit:
                    c_acc += 1
                else:
                    w_acc += 1
            file_rows.append(
                {
                    "id": item["id"],
                    "site": item.get("site"),
                    "local": item.get("local", True),
                    "decision": d,
                    "top_species": top_sp,
                    "top_score": round(top_v, 4),
                    "first_hit": is_hit,
                    "named_correct": is_named_correct,
                    "empty_known": is_empty,
                }
            )
        per_file[name] = file_rows
        summary[name] = {
            "files": len(items),
            "decisions": dict(Counter(decs)),
            "first_hits": hits,
            "correct_accepts": c_acc,
            "wrong_accepts": w_acc,
            "empty_accepts": e_acc,
        }
    return summary, per_file


def run_diagnostics(bn_enc, perch_enc, bundle, screened_bundle, rows, classes, noise_t):
    splits = session_splits(rows)
    orig_pe = np.load(PERCH_DIR / "original.npz", allow_pickle=True)
    if orig_pe["ids"].tolist() != [r["id"] for r in rows]:
        raise ValueError("Cached original Perch IDs mismatch")

    # 1. Validation (strictly validation-only selection + 307-group OOF)
    val_idx = np.flatnonzero(splits == "validation")
    val_rows = [rows[i] for i in val_idx]
    val_y = np.array([[c in r["labels"] for c in classes] for r in val_rows], dtype=bool)
    val_kinds = [r["kind"] for r in val_rows]
    val_ev = encode_birdnet_clips(load_row_clips(val_rows), bn_enc, bundle, screened_bundle)
    val_pe_p, val_pe_o = orig_pe["prior"][val_idx], orig_pe["context"][val_idx, 0]
    sel_map = select_dual_policy(
        val_ev["prior"],
        val_ev["prior"],
        val_ev["context"],
        val_pe_p,
        val_pe_o,
        val_ev["base_noise"],
        val_kinds,
        noise_t,
    )
    sel_def = select_dual_policy(
        val_ev["base_scores"],
        val_ev["prior"],
        val_ev["context"],
        val_pe_p,
        val_pe_o,
        val_ev["base_noise"],
        val_kinds,
        noise_t,
    )
    if sel_map != DUAL_MONOTONIC_UNKNOWN or sel_def != DUAL_MONOTONIC_UNKNOWN:
        raise ValueError(f"Dual monotonic validation selection mismatch: {sel_map}, {sel_def}")
    val_pols = build_policies(val_ev, val_pe_p, val_pe_o, noise_t)
    val_rep = {
        "policies": {
            k: window_summary(s, o, fl, val_y, val_kinds) for k, (s, o, fl) in val_pols.items()
        },
        "oof": validation_oof_report(val_ev, val_pe_p, val_pe_o, val_rows, val_y, noise_t),
    }
    print(
        "1. Validation OOF field AUC (dual on mapped hits):",
        round(val_rep["oof"]["field_auc_dual_gap_on_mapped_hits"], 3),
        "OOF mapped_dual hit:",
        val_rep["oof"]["oof_mapped_bn_dual_mono"]["correct_named_known"],
        flush=True,
    )

    # 2. Original test (frozen)
    test_idx = np.flatnonzero(splits == "test")
    test_rows = [rows[i] for i in test_idx]
    test_y = np.array([[c in r["labels"] for c in classes] for r in test_rows], dtype=bool)
    test_kinds = [r["kind"] for r in test_rows]
    test_ev = encode_birdnet_clips(load_row_clips(test_rows), bn_enc, bundle, screened_bundle)
    test_pols = build_policies(
        test_ev, orig_pe["prior"][test_idx], orig_pe["context"][test_idx, 0], noise_t
    )
    test_rep = {
        k: window_summary(s, o, fl, test_y, test_kinds) for k, (s, o, fl) in test_pols.items()
    }
    print(
        "2. Original test (top1 / corr_acc / unf_acc / u_rec):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                v["unknown_accepted"],
                round(v["unknown_recall"], 3),
            )
            for k, v in test_rep.items()
        },
        flush=True,
    )

    # 3. 39 Reserved Western Ghats sessions (frozen)
    held_paths, _, _ = checked_files()
    res_rows = reserved_windows(held_paths, classes)
    res_y = np.array([[c in r["labels"] for c in classes] for r in res_rows], dtype=bool)
    res_kinds = np.array([r["kind"] for r in res_rows])
    res_groups = np.array([r.get("group") or r.get("session") or session(r) for r in res_rows])
    res_clips = load_row_clips(res_rows)
    res_ev = encode_birdnet_clips(res_clips, bn_enc, bundle, screened_bundle)
    res_pe_p, res_pe_o = encode_perch_clips(res_clips, perch_enc)
    res_pols = build_policies(res_ev, res_pe_p, res_pe_o, noise_t)
    res_rep = {
        "policies": {
            k: window_summary(s, o, fl, res_y, res_kinds) for k, (s, o, fl) in res_pols.items()
        }
    }
    base_s, base_o, _ = res_pols["baseline"]
    base_hit = res_y[np.arange(len(res_y)), base_s.argmax(axis=1)]
    res_k = res_kinds == "known"
    res_u = res_kinds == "unknown"
    res_rep["paired_95pct_vs_baseline"] = {}
    for k, (s, o, fl) in res_pols.items():
        if k == "baseline":
            continue
        hit = res_y[np.arange(len(res_y)), s.argmax(axis=1)]
        res_rep["paired_95pct_vs_baseline"][k] = {
            "known_top1": interval(
                hit[res_k].astype(float) - base_hit[res_k].astype(float), res_groups[res_k]
            ),
            "correct_named_known": interval(
                ((o == "known") & (s.max(1) >= fl) & hit)[res_k].astype(float)
                - ((base_o == "known") & (base_s.max(1) >= 0.15) & base_hit)[res_k].astype(float),
                res_groups[res_k],
            ),
            "unknown_recall": interval(
                (o == "unknown")[res_u].astype(float) - (base_o == "unknown")[res_u].astype(float),
                res_groups[res_u],
            ),
        }
    print(
        "3. Reserved WG (top1/379, corr_acc, unf_acc, u_rec):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                v["unknown_accepted"],
                round(v["unknown_recall"], 3),
            )
            for k, v in res_rep["policies"].items()
        },
        flush=True,
    )

    # 4. Timed external India holdout (286 known + 655 unfamiliar from expansion.npz!)
    exp_rows = list(
        map(
            json.loads,
            (ROOT / "data/expansion/experiments/audio_transfer/manifest.jsonl")
            .read_text()
            .splitlines(),
        )
    )
    exp_pe = np.load(PERCH_DIR / "expansion.npz", allow_pickle=True)
    if exp_pe["ids"].tolist() != [r["id"] for r in exp_rows]:
        raise ValueError("Cached expansion Perch IDs mismatch")
    ti_idx = [
        i for i, r in enumerate(exp_rows) if r["split"] == "holdout" and r["source"] == "strong"
    ]
    ti_rows = [exp_rows[i] for i in ti_idx]
    ti_y = np.array([[c in r["labels"] for c in classes] for r in ti_rows], dtype=bool)
    ti_kinds = np.array([r["kind"] for r in ti_rows])
    ti_groups = np.array([r["group"] for r in ti_rows])
    ti_ev = encode_birdnet_clips(load_row_clips(ti_rows), bn_enc, bundle, screened_bundle)
    ti_pols = build_policies(ti_ev, exp_pe["prior"][ti_idx], exp_pe["context"][ti_idx, 0], noise_t)
    ti_rep = {
        "policies": {
            k: window_summary(s, o, fl, ti_y, ti_kinds) for k, (s, o, fl) in ti_pols.items()
        }
    }
    b_s, b_o, _ = ti_pols["baseline"]
    b_hit = ti_y[np.arange(len(ti_y)), b_s.argmax(axis=1)]
    ti_k, ti_u = ti_kinds == "known", ti_kinds == "unknown"
    ti_rep["paired_95pct_vs_baseline"] = {}
    for k, (s, o, fl) in ti_pols.items():
        if k == "baseline":
            continue
        hit = ti_y[np.arange(len(ti_y)), s.argmax(axis=1)]
        ti_rep["paired_95pct_vs_baseline"][k] = {
            "known_top1": interval(
                hit[ti_k].astype(float) - b_hit[ti_k].astype(float), ti_groups[ti_k]
            ),
            "correct_named_known": interval(
                ((o == "known") & (s.max(1) >= fl) & hit)[ti_k].astype(float)
                - ((b_o == "known") & (b_s.max(1) >= 0.15) & b_hit)[ti_k].astype(float),
                ti_groups[ti_k],
            ),
            "unknown_recall": interval(
                (o == "unknown")[ti_u].astype(float) - (b_o == "unknown")[ti_u].astype(float),
                ti_groups[ti_u],
            ),
            "unknown_false_known": interval(
                (o == "known")[ti_u].astype(float) - (b_o == "known")[ti_u].astype(float),
                ti_groups[ti_u],
            ),
        }
    print(
        "4. Timed India holdout (top1/286, corr_acc, unf_acc/655, u_rec):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                v["unknown_accepted"],
                round(v["unknown_recall"], 3),
            )
            for k, v in ti_rep["policies"].items()
        },
        flush=True,
    )

    # 5. 70 independent focal known birds (new contributors, 19 local species)
    focal_dir = ROOT / "data/expansion/datasets/focal_check"
    focal_inv = json.loads((focal_dir / "inventory.json").read_text())
    focal_items = [
        {
            "id": r["id"],
            "labels": [r["species"]],
            "wave": decode_audio(focal_dir / r["id"], sample_rate_target=32000, local_only=True),
        }
        for r in focal_inv
    ]
    focal_rep, _ = score_file_cohort(
        focal_items, classes, bn_enc, perch_enc, bundle, screened_bundle, noise_t
    )
    print(
        "5. 70 Focal birds (top1, corr_acc, wrong_acc, unk):",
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

    # 6. 657 verified unfamiliar Indian calls (16 state/date groups)
    ver_rows = verified_rows(classes, held_paths)
    ver_y = np.zeros((len(ver_rows), len(classes)), dtype=bool)
    ver_kinds = ["unknown"] * len(ver_rows)
    ver_groups = np.array([r["group"] for r in ver_rows])
    ver_clips = load_row_clips(ver_rows)
    ver_ev = encode_birdnet_clips(ver_clips, bn_enc, bundle, screened_bundle)
    ver_pe_p, ver_pe_o = encode_perch_clips(ver_clips, perch_enc)
    ver_pols = build_policies(ver_ev, ver_pe_p, ver_pe_o, noise_t)
    ver_rep = {k: window_summary(s, o, fl, ver_y, ver_kinds) for k, (s, o, fl) in ver_pols.items()}
    vb_o = ver_pols["baseline"][1]
    ver_rep["paired_95pct_vs_baseline"] = {
        k: {
            "unknown_recall": interval(
                (o == "unknown").astype(float) - (vb_o == "unknown").astype(float), ver_groups
            ),
            "false_known": interval(
                (o == "known").astype(float) - (vb_o == "known").astype(float), ver_groups
            ),
        }
        for k, (_, o, _) in ver_pols.items()
        if k != "baseline"
    }
    print(
        "6. Verified unfamiliar /657 (unknown, known, amb, noise):",
        {k: v["decisions"] for k, v in ver_rep.items() if k != "paired_95pct_vs_baseline"},
        flush=True,
    )

    # 7. 60 WABAD Dong Nai timed soundscapes (310 mixed + 515 unfamiliar)
    timed = json.loads((wabad.OUT / "inventory.json").read_text())
    w_clips, w_refs = [], []
    class_set = set(classes)
    for name, r in sorted(timed.items()):
        wave = minute(name)
        boxes = [b for b in r["boxes"] if valid(b)]
        for ref in timed_references(boxes, class_set):
            if ref["kind"] in ("mixed", "unfamiliar"):
                s = ref["start"] * 32000
                clip = wave[s : s + 128000]
                w_clips.append(np.pad(clip, (0, max(0, 128000 - len(clip)))))
                w_refs.append({**ref, "file": name})
    wab_ev = encode_birdnet_clips(w_clips, bn_enc, bundle, screened_bundle)
    wab_pe_p, wab_pe_o = encode_perch_clips(w_clips, perch_enc)
    wab_pols = build_policies(wab_ev, wab_pe_p, wab_pe_o, noise_t)
    wab_rep = {}
    for kind in ("mixed", "unfamiliar"):
        idx = np.array([i for i, r in enumerate(w_refs) if r["kind"] == kind])
        wab_files = np.array([w_refs[i]["file"] for i in idx])
        sub_y = np.array([[c in w_refs[i]["local"] for c in classes] for i in idx], dtype=bool)
        sub_k = ["known" if kind == "mixed" else "unknown"] * len(idx)
        wab_rep[kind] = {}
        for k, (s, o, fl) in wab_pols.items():
            sub_s, sub_o = s[idx], o[idx]
            m = window_summary(sub_s, sub_o, fl, sub_y, sub_k)
            if kind == "mixed":
                top4 = np.argsort(-sub_s, axis=1)[:, :4]
                ret = np.array([bool(sub_y[j, top4[j]].any()) for j in range(len(idx))])
                m["flagged_retained"] = int(((sub_o == "unknown") & ret).sum())
            wab_rep[kind][k] = m
        wb_s, wb_o, _ = wab_pols["baseline"]
        wb_s, wb_o = wb_s[idx], wb_o[idx]
        wab_rep[kind]["paired_95pct_vs_baseline"] = {}
        for k, (s, o, fl) in wab_pols.items():
            if k == "baseline":
                continue
            sub_s, sub_o = s[idx], o[idx]
            if kind == "unfamiliar":
                wab_rep[kind]["paired_95pct_vs_baseline"][k] = {
                    "unknown_recall": interval(
                        (sub_o == "unknown").astype(float) - (wb_o == "unknown").astype(float),
                        wab_files,
                    ),
                    "named_false_known": interval(
                        ((sub_o == "known") & (sub_s.max(1) >= fl)).astype(float)
                        - ((wb_o == "known") & (wb_s.max(1) >= 0.15)).astype(float),
                        wab_files,
                    ),
                }
            else:
                top4 = np.argsort(-sub_s, axis=1)[:, :4]
                ret = np.array([bool(sub_y[j, top4[j]].any()) for j in range(len(idx))])
                top4_b = np.argsort(-wb_s, axis=1)[:, :4]
                ret_b = np.array([bool(sub_y[j, top4_b[j]].any()) for j in range(len(idx))])
                wab_rep[kind]["paired_95pct_vs_baseline"][k] = {
                    "flagged_retained": interval(
                        ((sub_o == "unknown") & ret).astype(float)
                        - ((wb_o == "unknown") & ret_b).astype(float),
                        wab_files,
                    ),
                    "named_wrong_known": interval(
                        (
                            (sub_o == "known")
                            & (sub_s.max(1) >= fl)
                            & ~sub_y[np.arange(len(idx)), sub_s.argmax(1)]
                        ).astype(float)
                        - (
                            (wb_o == "known")
                            & (wb_s.max(1) >= 0.15)
                            & ~sub_y[np.arange(len(idx)), wb_s.argmax(1)]
                        ).astype(float),
                        wab_files,
                    ),
                }
    print(
        "7a. WABAD unfamiliar /515 (u_rec, named_known, empty_known):",
        {
            k: (round(v["unknown_recall"], 3), v["unknown_named_accepted"], v["empty_known"])
            for k, v in wab_rep["unfamiliar"].items()
            if k != "paired_95pct_vs_baseline"
        },
        flush=True,
    )
    print(
        "7b. WABAD mixed /310 (top1, corr_acc, wrong_named, empty, flag_ret):",
        {
            k: (
                v["known_top1"],
                v["correct_named_known"],
                v["wrong_named_known"],
                v["empty_known"],
                v["flagged_retained"],
            )
            for k, v in wab_rep["mixed"].items()
            if k != "paired_95pct_vs_baseline"
        },
        flush=True,
    )

    # 8. 33 GPS-verified multi-site BirdNET-absent field frogs (annotated windows)
    frog_inv = json.loads((ff.OUT / "inventory.json").read_text())
    frog_records = {
        k: {**r, "path": ff.OUT / k, "cohort": "new", "other_boxes": []}
        for k, r in frog_inv.items()
    }
    frog_records.update(paired_timed_records())
    verify_sites(frog_records, india.rows("type_A_metadata.csv"))
    f_clips, f_groups = [], []
    for key, rec in sorted(frog_records.items()):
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
                f_groups.append(key)
    f_groups = np.array(f_groups)
    fr_ev = encode_birdnet_clips(f_clips, bn_enc, bundle, screened_bundle)
    fr_pe_p, fr_pe_o = encode_perch_clips(f_clips, perch_enc)
    fr_pols = build_policies(fr_ev, fr_pe_p, fr_pe_o, noise_t)
    fr_y = np.zeros((len(f_clips), len(classes)), dtype=bool)
    fr_kinds = ["unknown"] * len(f_clips)
    frog_rep = {k: window_summary(s, o, fl, fr_y, fr_kinds) for k, (s, o, fl) in fr_pols.items()}
    fb_o = fr_pols["baseline"][1]
    frog_rep["paired_95pct_vs_baseline"] = {
        k: {
            "unknown_recall": interval(
                (o == "unknown").astype(float) - (fb_o == "unknown").astype(float), f_groups
            ),
            "false_known": interval(
                (o == "known").astype(float) - (fb_o == "known").astype(float), f_groups
            ),
        }
        for k, (_, o, _) in fr_pols.items()
        if k != "baseline"
    }
    print(
        f"8. GPS-verified frogs /{len(f_clips)} (u_rec, known_err, empty):",
        {
            k: (round(v["unknown_recall"], 3), v["unknown_accepted"], v["empty_known"])
            for k, v in frog_rep.items()
            if k != "paired_95pct_vs_baseline"
        },
        flush=True,
    )

    # 9. Background controls: ESC-50 (/38), DEMAND (indoor + outdoor), Warblr (150 present + 50 absent)
    esc_rows = esc_controls(rows)
    esc_clips = load_row_clips(esc_rows)
    esc_ev = encode_birdnet_clips(esc_clips, bn_enc, bundle, screened_bundle)
    esc_pe_p, esc_pe_o = encode_perch_clips(esc_clips, perch_enc)
    esc_pols = build_policies(esc_ev, esc_pe_p, esc_pe_o, noise_t)
    esc_rep = {k: dict(Counter(o.tolist())) for k, (_, o, _) in esc_pols.items()}

    dem_rows = list(background_rows())
    dem_clips = load_row_clips(dem_rows)
    dem_ev = encode_birdnet_clips(dem_clips, bn_enc, bundle, screened_bundle)
    dem_pe_p, dem_pe_o = encode_perch_clips(dem_clips, perch_enc)
    dem_pols = build_policies(dem_ev, dem_pe_p, dem_pe_o, noise_t)
    dem_rep = {}
    for env in ("indoor", "outdoor"):
        by_path = {}
        for i, r in enumerate(dem_rows):
            if r["kind"] == env:
                by_path.setdefault(r["path"], []).append(i)
        dem_rep[env] = {
            name: alert_profile({p: o[idxs].tolist() for p, idxs in by_path.items()})
            for name, (_, o, _) in dem_pols.items()
        }

    w_items = [
        {"id": f"warblr_{i}", "label": lbl, "wave": audio}
        for i, (lbl, audio) in enumerate(warblr_recordings())
    ]
    war_clips, war_slices = [], []
    for item in w_items:
        n_seg = max(1, math.ceil(len(item["wave"]) / 128000))
        a = len(war_clips)
        for j in range(n_seg):
            c = item["wave"][j * 128000 : (j + 1) * 128000]
            war_clips.append(np.pad(c, (0, 128000 - len(c))))
        war_slices.append((a, len(war_clips)))
    war_ev = encode_birdnet_clips(war_clips, bn_enc, bundle, screened_bundle)
    war_pe_p, war_pe_o = encode_perch_clips(war_clips, perch_enc)
    war_pols = build_policies(war_ev, war_pe_p, war_pe_o, noise_t)
    war_rep = {}
    for label in ("presence", "absence"):
        war_rep[label] = {
            name: dict(
                Counter(
                    recording_decision(o[a:b].tolist())
                    for item, (a, b) in zip(w_items, war_slices, strict=True)
                    if item["label"] == label
                )
            )
            for name, (_, o, _) in war_pols.items()
        }
    print("9a. ESC-50 /38:", esc_rep, flush=True)
    print(
        "9b. DEMAND outdoor alerts/hr:",
        {k: (v["unknown_windows"], v["unknown_per_hour"]) for k, v in dem_rep["outdoor"].items()},
        flush=True,
    )
    print(
        "9c. Warblr absence /50:",
        war_rep["absence"],
        flush=True,
    )

    report = {
        "scope": "Frozen clean pretrained audio evaluation across nine diagnostic cohorts. Validation selection strictly on 1,063-row validation split. Production default BirdNET unchanged. 171-file Madhya Pradesh holdout unscored.",
        "policies": {
            "monotonic_unknown": MONOTONIC_UNKNOWN._asdict(),
            "dual_monotonic_unknown": DUAL_MONOTONIC_UNKNOWN._asdict(),
        },
        "validation": val_rep,
        "original_test": test_rep,
        "reserved_western_ghats": res_rep,
        "timed_india_holdout": ti_rep,
        "focal_birds_70": focal_rep,
        "verified_unfamiliar": ver_rep,
        "wabad": wab_rep,
        "gps_frogs": frog_rep,
        "controls": {"esc50": esc_rep, "demand": dem_rep, "warblr": war_rep},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", OUT / "diagnostics.json", flush=True)


def run_holdout_mp(bn_enc, perch_enc, bundle, screened_bundle, classes, noise_t):
    """Single-shot frozen evaluation on the sealed 171-file Madhya Pradesh Type B holdout."""
    inv = json.loads((india_b.OUT / "inventory.json").read_text())
    mp = [r for r in sorted(inv.values(), key=lambda x: x["id"]) if r["split"] == "holdout"]
    if len(mp) != 171 or any(r["state"] != "madhyaPradesh" or r["prior_contributor"] for r in mp):
        raise ValueError("Unexpected Madhya Pradesh holdout inventory")
    items = [
        {
            "id": r["id"],
            "site": r["site"],
            "local": r["local"],
            "labels": r["labels"] if r["local"] else [],
            "wave": decode_audio(india_b.OUT / r["id"], sample_rate_target=32000, local_only=True),
        }
        for r in mp
    ]
    _, per_file = score_file_cohort(
        items, classes, bn_enc, perch_enc, bundle, screened_bundle, noise_t
    )
    summary = {}
    for name, rows in per_file.items():
        loc = [r for r in rows if r["local"]]
        unf = [r for r in rows if not r["local"]]
        summary[name] = {
            "local_known_66": {
                "files": len(loc),
                "first_hits": sum(r["first_hit"] for r in loc),
                "decisions": dict(Counter(r["decision"] for r in loc)),
                "correct_accepts": sum(r["named_correct"] for r in loc),
                "wrong_accepts": sum(
                    r["decision"] == "known" and not r["empty_known"] and not r["first_hit"]
                    for r in loc
                ),
                "empty_accepts": sum(r["empty_known"] for r in loc),
            },
            "congeneric_unfamiliar_105": {
                "files": len(unf),
                "decisions": dict(Counter(r["decision"] for r in unf)),
                "unknown_flagged": sum(r["decision"] == "unknown" for r in unf),
                "false_known": sum(r["decision"] == "known" for r in unf),
                "named_false_known": sum(
                    r["decision"] == "known" and not r["empty_known"] for r in unf
                ),
                "empty_known": sum(r["empty_known"] for r in unf),
            },
        }
    # Paired site-bootstrap 95% CIs vs baseline across the 21 unseen Madhya Pradesh sites!
    base_loc = [r for r in per_file["baseline"] if r["local"]]
    base_unf = [r for r in per_file["baseline"] if not r["local"]]
    loc_sites = np.array([str(r["site"]) for r in base_loc])
    unf_sites = np.array([str(r["site"]) for r in base_unf])
    cis = {}
    for name, rows in per_file.items():
        if name == "baseline":
            continue
        loc = [r for r in rows if r["local"]]
        unf = [r for r in rows if not r["local"]]
        cis[name] = {
            "local_first_hit": interval(
                np.array([float(r["first_hit"]) for r in loc])
                - np.array([float(r["first_hit"]) for r in base_loc]),
                loc_sites,
            ),
            "local_correct_accept": interval(
                np.array([float(r["named_correct"]) for r in loc])
                - np.array([float(r["named_correct"]) for r in base_loc]),
                loc_sites,
            ),
            "unfamiliar_flagged": interval(
                np.array([float(r["decision"] == "unknown") for r in unf])
                - np.array([float(r["decision"] == "unknown") for r in base_unf]),
                unf_sites,
            ),
            "unfamiliar_false_known": interval(
                np.array([float(r["decision"] == "known") for r in unf])
                - np.array([float(r["decision"] == "known") for r in base_unf]),
                unf_sites,
            ),
            "unfamiliar_named_false_known": interval(
                np.array([float(r["decision"] == "known" and not r["empty_known"]) for r in unf])
                - np.array(
                    [float(r["decision"] == "known" and not r["empty_known"]) for r in base_unf]
                ),
                unf_sites,
            ),
        }
    report = {
        "scope": "One-shot frozen holdout evaluation on 171 unseen Madhya Pradesh Type B recordings (21 sites, 0 prior contributors: 66 local-species files, 105 congeneric unfamiliar bird files). Whole-file labels only; zero thresholds tuned on holdout.",
        "summary": summary,
        "paired_site_95pct_vs_baseline": cis,
        "cases": per_file,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "madhya_pradesh_holdout.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("MADHYA PRADESH HOLDOUT:", json.dumps(summary, indent=2), flush=True)
    print("MADHYA PRADESH 95% SITE CIs:", json.dumps(cis, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-holdout",
        action="store_true",
        help="Run the one-shot frozen evaluation on the sealed 171-file Madhya Pradesh holdout",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows, classes = load_inputs()
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    screened_bundle = WildlifeModels(audio_variant="screened_full").transfer
    noise_t = bundle["calibration"]["noise_threshold"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bn_enc = BirdnetEncoder(device, classes, BIRDNET_ALIASES, separate_human=True)
    perch_enc = PerchEncoder(classes, device="cpu")
    if args.score_holdout:
        run_holdout_mp(bn_enc, perch_enc, bundle, screened_bundle, classes, noise_t)
    else:
        run_diagnostics(bn_enc, perch_enc, bundle, screened_bundle, rows, classes, noise_t)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
