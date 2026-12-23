"""Validate monotonic open-set gates strictly on validation, then score frozen cohorts."""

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

from scripts import collect_frog_check as frogs
from scripts import collect_wabad as wabad

from .acoustic import legacy_inputs, score_windows, window_batches
from .audio_review import review_decisions
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files
from .check_audio_sessions import windows as reserved_windows
from .config import MODELS, ROOT, SAMPLE_RATE, WINDOW_SECONDS
from .evaluate_acoustic import interval
from .evaluate_audio_review import verified_rows
from .evaluate_frogs import controls as esc_controls
from .evaluate_noise import background_rows
from .evaluate_warblr import recordings as warblr_recordings
from .features import audio_quality, decode_audio
from .field_audio import minute, timed_references, valid
from .monotonic_review import (
    MONOTONIC_CAUTIOUS,
    MONOTONIC_UNKNOWN,
    monotonic_decisions,
    monotonic_scores,
    select_monotonic_policy,
)
from .open_set import assess, fit_novelty_classifier
from .train_calls import load_inputs, session, session_splits

OUT = ROOT / "data/expansion/experiments/monotonic_review"


def encode_clips(clips, encoder, bundle):
    """Run one BirdNET pass with 4-channel context and return all frozen baseline signals."""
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
    scores, noise, novelty, base_out = score_windows(
        bundle, prior_leg, emb, out_leg, encoder.exact_matched
    )
    reduced = resample_poly(np.stack(clips), SAMPLE_RATE, 32000, axis=1)
    silent = np.array([audio_quality(x) < 0.025 for x in reduced])
    return {
        "prior": prior_m,
        "embedding": emb,
        "context": ctx4,
        "out_leg": out_leg,
        "scores": scores,
        "noise": noise,
        "novelty": novelty,
        "base": np.where(silent, "noise", base_out),
        "silent": silent,
    }


def encode_rows(rows, encoder, bundle):
    clips_all = [None] * len(rows)
    for ids, clips in window_batches(rows, batch_size=24):
        for i, clip in zip(ids, clips, strict=True):
            clips_all[i] = clip
    if any(c is None for c in clips_all):
        raise ValueError("Missing window clips")
    return encode_clips(clips_all, encoder, bundle)


def all_policies(ev, noise_threshold):
    margin = np.where(
        ev["silent"],
        "noise",
        review_decisions(ev["scores"], ev["prior"], ev["context"][:, :2], ev["base"]),
    )
    mono_u = np.where(
        ev["silent"],
        "noise",
        monotonic_decisions(
            ev["scores"],
            ev["prior"],
            ev["context"],
            ev["noise"],
            noise_threshold,
            MONOTONIC_UNKNOWN,
        ),
    )
    mono_c = np.where(
        ev["silent"],
        "noise",
        monotonic_decisions(
            ev["scores"],
            ev["prior"],
            ev["context"],
            ev["noise"],
            noise_threshold,
            MONOTONIC_CAUTIOUS,
        ),
    )
    return {
        "baseline": ev["base"],
        "margin_review": margin,
        "monotonic_unknown": mono_u,
        "monotonic_cautious": mono_c,
    }


def window_metrics(ev, outcomes, y, kinds):
    kinds = np.asarray(kinds)
    scores = ev["scores"]
    max_score = scores.max(axis=1)
    top1_hit = (
        y[np.arange(len(y)), scores.argmax(axis=1)] if len(y) else np.zeros(len(scores), bool)
    )
    k = kinds == "known"
    u = kinds == "unknown"
    n = kinds == "noise"
    acc = outcomes == "known"
    hit = int((acc & k & top1_hit).sum())
    named_hit = int((acc & k & top1_hit & (max_score >= 0.15)).sum())
    tot = int(acc.sum())
    emp = int((acc & (max_score < 0.15)).sum())
    res = {
        "known_accepted": tot,
        "correct_known": hit,
        "correct_named_known": named_hit,
        "accepted_precision": hit / tot if tot else None,
        "named_precision": named_hit / (tot - emp) if (tot - emp) else None,
        "wrong_named_known": int((acc & (max_score >= 0.15) & ~(k & top1_hit)).sum()),
        "empty_known": emp,
        "unknown_accepted": int((acc & u).sum()),
        "unknown_named_accepted": int((acc & u & (max_score >= 0.15)).sum()),
        "noise_accepted": int((acc & n).sum()),
        "decisions": dict(Counter(outcomes.tolist())),
    }
    if u.any():
        res["unknown_recall"] = float(((outcomes == "unknown") & u).mean() / u.mean())
    if k.any():
        res["known_false_unknown"] = float(((outcomes == "unknown") & k).mean() / k.mean())
        kh = k & top1_hit
        if kh.any():
            res["known_hit_false_unknown"] = float(
                ((outcomes == "unknown") & kh).mean() / kh.mean()
            )
    if n.any():
        res["noise_recall"] = float(((outcomes == "noise") & n).mean() / n.mean())
        res["noise_f1"] = float(f1_score(n, outcomes == "noise", zero_division=0))
    return res


def conditional_aucs(ev, y, kinds, sources=None):
    kinds = np.asarray(kinds)
    scores = ev["scores"]
    top1_hit = y[np.arange(len(y)), scores.argmax(axis=1)]
    k_hit = (kinds == "known") & top1_hit
    u = kinds == "unknown"
    if sources is not None:
        u_field = u & (np.asarray(sources) != "ESC-50")
    else:
        u_field = u
    mapped_local, logit_gap = monotonic_scores(ev["prior"], ev["context"])
    mask = k_hit | u_field
    if not k_hit.any() or not u_field.any():
        return {}
    return {
        "n_known_hit": int(k_hit.sum()),
        "n_field_unknown": int(u_field.sum()),
        "baseline_novelty_auc": float(roc_auc_score(u_field[mask], ev["novelty"][mask])),
        "logit_gap_auc": float(roc_auc_score(u_field[mask], logit_gap[mask])),
        "local_absence_auc": float(roc_auc_score(u_field[mask], (1.0 - mapped_local)[mask])),
    }


def validation_folds(rows):
    """Keep each source recording or Western Ghats site-day in one fold."""
    groups = [session(row) for row in rows]
    return GroupKFold(5).split(rows, groups=groups)


def grouped_novelty(ev, rows, kinds, bundle):
    """Refit only the novelty decision on four validation folds at a time."""
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Grouped novelty fitting requires validation rows exclusively")
    noise_t = bundle["calibration"]["noise_threshold"]
    oof_lr_sc = np.zeros(len(rows))
    oof_lr_out = np.empty(len(rows), dtype="U10")
    for tr, te in validation_folds(rows):
        # Fit only the novelty head and its threshold. The species and noise models stay frozen.
        calibration = {"noise_threshold": noise_t}
        model = fit_novelty_classifier(
            ev["scores"][tr],
            ev["embedding"][tr],
            ev["noise"][tr],
            kinds[tr],
            bundle["prototypes"],
            calibration,
            ev["out_leg"][tr],
        )
        scores, outcomes = assess(
            ev["scores"][te],
            ev["embedding"][te],
            ev["noise"][te],
            bundle["prototypes"],
            calibration,
            model,
            ev["out_leg"][te],
        )
        oof_lr_sc[te] = scores
        oof_lr_out[te] = outcomes

    return oof_lr_sc, oof_lr_out


def validation_oof(ev, rows, y, bundle):
    kinds = np.array([r["kind"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    noise_t = bundle["calibration"]["noise_threshold"]
    oof_lr_sc, oof_lr_out = grouped_novelty(ev, rows, kinds, bundle)
    oof_lr_out[ev["silent"]] = "noise"
    oof_mu = np.empty(len(rows), dtype="U10")
    oof_mc = np.empty(len(rows), dtype="U10")
    folds_u, folds_c = [], []
    for tr, te in validation_folds(rows):
        pu = select_monotonic_policy(
            ev["scores"][tr],
            ev["prior"][tr],
            ev["context"][tr],
            ev["noise"][tr],
            kinds[tr],
            noise_t,
            low_local_as_unknown=True,
        )
        pc = select_monotonic_policy(
            ev["scores"][tr],
            ev["prior"][tr],
            ev["context"][tr],
            ev["noise"][tr],
            kinds[tr],
            noise_t,
            low_local_as_unknown=False,
        )
        folds_u.append([pu.tau_local, pu.tau_gap])
        folds_c.append([pc.tau_local, pc.tau_gap])
        oof_mu[te] = np.where(
            ev["silent"][te],
            "noise",
            monotonic_decisions(
                ev["scores"][te], ev["prior"][te], ev["context"][te], ev["noise"][te], noise_t, pu
            ),
        )
        oof_mc[te] = np.where(
            ev["silent"][te],
            "noise",
            monotonic_decisions(
                ev["scores"][te], ev["prior"][te], ev["context"][te], ev["noise"][te], noise_t, pc
            ),
        )
    k_hit = (kinds == "known") & y[np.arange(len(y)), ev["scores"].argmax(axis=1)]
    u_field = (kinds == "unknown") & (sources != "ESC-50")
    mask = k_hit | u_field
    return {
        "source_groups": len({session(row) for row in rows}),
        "folds_monotonic_unknown": folds_u,
        "folds_monotonic_cautious": folds_c,
        "oof_lr_field_auc": float(roc_auc_score(u_field[mask], oof_lr_sc[mask])),
        "oof_lr": window_metrics(ev, oof_lr_out, y, kinds),
        "oof_monotonic_unknown": window_metrics(ev, oof_mu, y, kinds),
        "oof_monotonic_cautious": window_metrics(ev, oof_mc, y, kinds),
    }


def recording_decision(outcomes):
    """Mirror WildlifeModels.analyze_audio segment aggregation exactly."""
    useful = [o for o in outcomes if o != "noise"]
    if not useful:
        return "noise"
    known = sum(o == "known" for o in useful)
    unknown = sum(o == "unknown" for o in useful)
    if known >= max(1, unknown * 2):
        return "known"
    if unknown > known:
        return "unknown"
    return "ambiguous"


def alert_profile(outcomes_by_file):
    """Measure alerts per hour and separate persistent runs from distinct isolated events."""
    total_windows = sum(len(v) for v in outcomes_by_file.values())
    hours = total_windows * WINDOW_SECONDS / 3600.0
    unknown_w = sum(sum(x == "unknown" for x in v) for v in outcomes_by_file.values())
    non_noise_w = sum(sum(x != "noise" for x in v) for v in outcomes_by_file.values())
    known_w = sum(sum(x == "known" for x in v) for v in outcomes_by_file.values())
    # A run of >= 3 consecutive unknown windows (~12s+) indicates persistent background; 1-2 is distinct.
    persistent_u, distinct_u = 0, 0
    for seq in outcomes_by_file.values():
        run = 0
        for x in [*seq, None]:
            if x == "unknown":
                run += 1
            elif run:
                if run >= 3:
                    persistent_u += run
                else:
                    distinct_u += run
                run = 0
    return {
        "windows": total_windows,
        "hours": round(hours, 4),
        "unknown_windows": unknown_w,
        "known_windows": known_w,
        "non_noise_windows": non_noise_w,
        "unknown_per_hour": round(unknown_w / hours, 2) if hours else 0.0,
        "non_noise_per_hour": round(non_noise_w / hours, 2) if hours else 0.0,
        "persistent_unknown_windows": persistent_u,
        "distinct_unknown_windows": distinct_u,
    }


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows, classes = load_inputs()
    splits = session_splits(rows)
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    noise_t = bundle["calibration"]["noise_threshold"]
    encoder = BirdnetEncoder(
        "cuda" if torch.cuda.is_available() else "cpu",
        classes,
        BIRDNET_ALIASES,
        separate_human=True,
    )

    # 1. Validation selection (STRICTLY validation only!)
    val_rows = [rows[i] for i in np.flatnonzero(splits == "validation")]
    val_y = np.array([[c in r["labels"] for c in classes] for r in val_rows], dtype=bool)
    val_kinds = [r["kind"] for r in val_rows]
    val_ev = encode_rows(val_rows, encoder, bundle)
    sel_u = select_monotonic_policy(
        val_ev["scores"],
        val_ev["prior"],
        val_ev["context"],
        val_ev["noise"],
        val_kinds,
        noise_t,
        low_local_as_unknown=True,
    )
    sel_c = select_monotonic_policy(
        val_ev["scores"],
        val_ev["prior"],
        val_ev["context"],
        val_ev["noise"],
        val_kinds,
        noise_t,
        low_local_as_unknown=False,
    )
    if sel_u != MONOTONIC_UNKNOWN or sel_c != MONOTONIC_CAUTIOUS:
        raise ValueError(f"Selected policy mismatch: {sel_u}, {sel_c}")
    val_pol = all_policies(val_ev, noise_t)
    val_rep = {
        "policies": {k: window_metrics(val_ev, v, val_y, val_kinds) for k, v in val_pol.items()},
        "aucs": conditional_aucs(val_ev, val_y, val_kinds, [r["source"] for r in val_rows]),
        "oof": validation_oof(val_ev, val_rows, val_y, bundle),
    }
    print(
        "Validation verified. OOF LR field AUC:",
        round(val_rep["oof"]["oof_lr_field_auc"], 3),
        "logit_gap AUC:",
        round(val_rep["aucs"]["logit_gap_auc"], 3),
        flush=True,
    )

    # 2. Original test (frozen!)
    test_rows = [rows[i] for i in np.flatnonzero(splits == "test")]
    test_y = np.array([[c in r["labels"] for c in classes] for r in test_rows], dtype=bool)
    test_kinds = [r["kind"] for r in test_rows]
    test_ev = encode_rows(test_rows, encoder, bundle)
    test_pol = all_policies(test_ev, noise_t)
    test_rep = {
        "policies": {
            k: window_metrics(test_ev, v, test_y, test_kinds) for k, v in test_pol.items()
        },
        "aucs": conditional_aucs(test_ev, test_y, test_kinds, [r["source"] for r in test_rows]),
    }
    print(
        "Original test:",
        {
            k: (
                v["correct_known"],
                v["unknown_accepted"],
                round(v["unknown_recall"], 3),
                round(v["noise_f1"], 3),
            )
            for k, v in test_rep["policies"].items()
        },
        flush=True,
    )

    # 3. Reserved Western Ghats (39 sessions, frozen!)
    held_paths, _, _ = checked_files()
    res_rows = reserved_windows(held_paths, classes)
    res_y = np.array([[c in r["labels"] for c in classes] for r in res_rows], dtype=bool)
    res_kinds = [r["kind"] for r in res_rows]
    res_ev = encode_rows(res_rows, encoder, bundle)
    res_pol = all_policies(res_ev, noise_t)
    res_rep = {
        "policies": {k: window_metrics(res_ev, v, res_y, res_kinds) for k, v in res_pol.items()},
        "aucs": conditional_aucs(res_ev, res_y, res_kinds),
    }
    res_groups = np.array([r.get("group") or r.get("session") or session(r) for r in res_rows])
    res_k = np.array(res_kinds) == "known"
    res_u = np.array(res_kinds) == "unknown"
    res_hit = res_y[np.arange(len(res_y)), res_ev["scores"].argmax(axis=1)]
    res_rep["paired_95pct_vs_baseline"] = {
        name: {
            "known_correct_accepts": interval(
                ((out == "known") & res_hit)[res_k].astype(float)
                - ((res_pol["baseline"] == "known") & res_hit)[res_k].astype(float),
                res_groups[res_k],
            ),
            "unknown_recall": interval(
                (out == "unknown")[res_u].astype(float)
                - (res_pol["baseline"] == "unknown")[res_u].astype(float),
                res_groups[res_u],
            ),
            "unknown_false_accepts": interval(
                (out == "known")[res_u].astype(float)
                - (res_pol["baseline"] == "known")[res_u].astype(float),
                res_groups[res_u],
            ),
        }
        for name, out in res_pol.items()
        if name != "baseline"
    }
    print("Reserved WG AUCs:", res_rep["aucs"], flush=True)
    print(
        "Reserved WG:",
        {
            k: (v["correct_known"], v["unknown_accepted"], round(v["unknown_recall"], 3))
            for k, v in res_rep["policies"].items()
        },
        flush=True,
    )

    # 4. Verified unfamiliar Indian calls (657 windows, frozen!)
    ver_rows = verified_rows(classes, held_paths)
    ver_y = np.zeros((len(ver_rows), len(classes)), dtype=bool)
    ver_kinds = ["unknown"] * len(ver_rows)
    ver_ev = encode_rows(ver_rows, encoder, bundle)
    ver_pol = all_policies(ver_ev, noise_t)
    ver_rep = {k: window_metrics(ver_ev, v, ver_y, ver_kinds) for k, v in ver_pol.items()}
    ver_groups = np.array([r.get("group") or r.get("session") or session(r) for r in ver_rows])
    ver_rep["paired_95pct_vs_baseline"] = {
        name: {
            "unknown_recall": interval(
                (out == "unknown").astype(float) - (ver_pol["baseline"] == "unknown").astype(float),
                ver_groups,
            ),
            "false_known": interval(
                (out == "known").astype(float) - (ver_pol["baseline"] == "known").astype(float),
                ver_groups,
            ),
        }
        for name, out in ver_pol.items()
        if name != "baseline"
    }
    print(
        "Verified unfamiliar:",
        {k: v["decisions"] for k, v in ver_rep.items() if k != "paired_95pct_vs_baseline"},
        flush=True,
    )

    # 5. WABAD Dong Nai (60 timed soundscapes, frozen!)
    timed = json.loads((wabad.OUT / "inventory.json").read_text())
    wabad_clips, wabad_refs = [], []
    class_set = set(classes)
    for name, r in sorted(timed.items()):
        wave = minute(name)
        boxes = [b for b in r["boxes"] if valid(b)]
        refs = timed_references(boxes, class_set)
        for ref in refs:
            s = ref["start"] * 32000
            wabad_clips.append(wave[s : s + 128000])
            wabad_refs.append({**ref, "file": name})
    wab_ev = encode_clips(wabad_clips, encoder, bundle)
    wab_pol = all_policies(wab_ev, noise_t)
    wab_rep = {}
    for kind in ("mixed", "unfamiliar"):
        idx = np.array([i for i, r in enumerate(wabad_refs) if r["kind"] == kind])
        wab_files = np.array([wabad_refs[i]["file"] for i in idx])
        sub_y = np.array([[c in wabad_refs[i]["local"] for c in classes] for i in idx], dtype=bool)
        sub_k = ["known" if kind == "mixed" else "unknown"] * len(idx)
        sub_ev = {k: v[idx] for k, v in wab_ev.items()}
        wab_rep[kind] = {}
        for name, out in wab_pol.items():
            o = out[idx]
            m = window_metrics(sub_ev, o, sub_y, sub_k)
            if kind == "mixed":
                # Also compute flagged_retained (decision == 'unknown' and a local species in top 4).
                top4 = np.argsort(-sub_ev["scores"], axis=1)[:, :4]
                ret = np.array([bool(sub_y[j, top4[j]].any()) for j in range(len(idx))])
                m["flagged_retained"] = int(((o == "unknown") & ret).sum())
            wab_rep[kind][name] = m
        base_o = wab_pol["baseline"][idx]
        max_s = sub_ev["scores"].max(axis=1)
        wab_rep[kind]["paired_95pct_vs_baseline"] = {}
        for name, out in wab_pol.items():
            if name == "baseline":
                continue
            o = out[idx]
            if kind == "unfamiliar":
                wab_rep[kind]["paired_95pct_vs_baseline"][name] = {
                    "unknown_recall": interval(
                        (o == "unknown").astype(float) - (base_o == "unknown").astype(float),
                        wab_files,
                    ),
                    "named_false_known": interval(
                        ((o == "known") & (max_s >= 0.15)).astype(float)
                        - ((base_o == "known") & (max_s >= 0.15)).astype(float),
                        wab_files,
                    ),
                }
            else:
                top4 = np.argsort(-sub_ev["scores"], axis=1)[:, :4]
                ret = np.array([bool(sub_y[j, top4[j]].any()) for j in range(len(idx))])
                wab_rep[kind]["paired_95pct_vs_baseline"][name] = {
                    "flagged_retained": interval(
                        ((o == "unknown") & ret).astype(float)
                        - ((base_o == "unknown") & ret).astype(float),
                        wab_files,
                    ),
                    "named_wrong_known": interval(
                        (
                            (o == "known")
                            & (max_s >= 0.15)
                            & ~sub_y[np.arange(len(idx)), sub_ev["scores"].argmax(axis=1)]
                        ).astype(float)
                        - (
                            (base_o == "known")
                            & (max_s >= 0.15)
                            & ~sub_y[np.arange(len(idx)), sub_ev["scores"].argmax(axis=1)]
                        ).astype(float),
                        wab_files,
                    ),
                }
    print(
        "WABAD unfam:",
        {
            k: (v["decisions"], v["unknown_named_accepted"], v["empty_known"])
            for k, v in wab_rep["unfamiliar"].items()
            if k != "paired_95pct_vs_baseline"
        },
        flush=True,
    )
    print(
        "WABAD mixed:",
        {
            k: (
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

    # 6. Frog pilot (28 focal + 183 timed Raorchestes luteolus + 38 ESC-50 controls, frozen!)
    frog_inv = json.loads((frogs.OUT / "inventory.json").read_text())
    focal_clips, focal_slices = [], []
    for r in frog_inv["focal"]:
        w = decode_audio(frogs.OUT / r["id"], sample_rate_target=32000, local_only=True)
        n_seg = max(1, math.ceil(len(w) / 128000))
        a = len(focal_clips)
        for j in range(n_seg):
            c = w[j * 128000 : (j + 1) * 128000]
            focal_clips.append(np.pad(c, (0, 128000 - len(c))))
        focal_slices.append((a, len(focal_clips)))
    ff_ev = encode_clips(focal_clips, encoder, bundle)
    ff_pol = all_policies(ff_ev, noise_t)
    frog_focal_rep = {
        k: dict(Counter(recording_decision(v[a:b]) for a, b in focal_slices))
        for k, v in ff_pol.items()
    }
    # Timed Raorchestes luteolus (183 annotated windows)
    tkey, trec = next(iter(frog_inv["timed"].items()))
    tw = decode_audio(frogs.OUT / tkey, sample_rate_target=32000, local_only=True)
    n_seg = max(1, math.ceil(len(tw) / 128000))
    t_clips = [
        np.pad(tw[j * 128000 : (j + 1) * 128000], (0, max(0, (j + 1) * 128000 - len(tw))))
        for j in range(n_seg)
    ]
    occ = sorted(
        {int(((a + b) / 2) // 4) for a, b in trec["events"] if 0 <= (a + b) / 2 < n_seg * 4}
    )
    ft_ev = encode_clips([t_clips[i] for i in occ], encoder, bundle)
    ft_pol = all_policies(ft_ev, noise_t)
    frog_timed_rep = {k: dict(Counter(v.tolist())) for k, v in ft_pol.items()}
    # 38 ESC-50 controls
    esc_rows = esc_controls(rows)
    esc_ev = encode_rows(esc_rows, encoder, bundle)
    esc_pol = all_policies(esc_ev, noise_t)
    esc_rep = {k: dict(Counter(v.tolist())) for k, v in esc_pol.items()}
    print("Frog focal /28:", frog_focal_rep, flush=True)
    print("Frog timed /183:", frog_timed_rep, flush=True)
    print("ESC-50 /38:", esc_rep, flush=True)

    # 7. DEMAND background controls (indoor/transport 900 + outdoor 375 -> alerts/hour + persistent vs distinct!)
    dem_rows = list(background_rows())
    dem_ev = encode_rows(dem_rows, encoder, bundle)
    dem_pol = all_policies(dem_ev, noise_t)
    dem_rep = {}
    for env in ("indoor", "outdoor"):
        by_file_idx = {}
        for i, r in enumerate(dem_rows):
            if r["kind"] == env:
                by_file_idx.setdefault(r["path"], []).append(i)
        dem_rep[env] = {
            name: alert_profile({p: out[idxs].tolist() for p, idxs in by_file_idx.items()})
            for name, out in dem_pol.items()
        }
    print(
        "DEMAND outdoor alerts/hr:",
        {
            k: (
                v["unknown_windows"],
                v["unknown_per_hour"],
                v["persistent_unknown_windows"],
                v["distinct_unknown_windows"],
            )
            for k, v in dem_rep["outdoor"].items()
        },
        flush=True,
    )
    print(
        "DEMAND indoor alerts/hr:",
        {
            k: (
                v["unknown_windows"],
                v["unknown_per_hour"],
                v["persistent_unknown_windows"],
                v["distinct_unknown_windows"],
            )
            for k, v in dem_rep["indoor"].items()
        },
        flush=True,
    )

    # 8. Warblr bird presence (150 present + 50 absent)
    w_clips, w_meta = [], []
    for label, audio in warblr_recordings():
        n_seg = max(1, math.ceil(len(audio) / 128000))
        a = len(w_clips)
        for j in range(n_seg):
            c = audio[j * 128000 : (j + 1) * 128000]
            w_clips.append(np.pad(c, (0, 128000 - len(c))))
        w_meta.append((label, a, len(w_clips)))
    war_ev = encode_clips(w_clips, encoder, bundle)
    war_pol = all_policies(war_ev, noise_t)
    war_rep = {}
    for label in ("presence", "absence"):
        war_rep[label] = {
            k: dict(Counter(recording_decision(v[a:b]) for lbl, a, b in w_meta if lbl == label))
            for k, v in war_pol.items()
        }
    print("Warblr absence /50:", war_rep["absence"], flush=True)
    print("Warblr presence /150:", war_rep["presence"], flush=True)

    # 9. Independent 70 known focal bird recordings (new contributors, 19 local species)
    focal_dir = ROOT / "data/expansion/datasets/focal_check"
    focal_inv = json.loads((focal_dir / "inventory.json").read_text())
    fb_clips, fb_slices, fb_species = [], [], []
    for r in focal_inv:
        w = decode_audio(focal_dir / r["id"], sample_rate_target=32000, local_only=True)
        n_seg = max(1, math.ceil(len(w) / 128000))
        a = len(fb_clips)
        for j in range(n_seg):
            c = w[j * 128000 : (j + 1) * 128000]
            fb_clips.append(np.pad(c, (0, 128000 - len(c))))
        fb_slices.append((a, len(fb_clips)))
        fb_species.append(r["species"])
    fb_ev = encode_clips(fb_clips, encoder, bundle)
    fb_pol = all_policies(fb_ev, noise_t)
    focal_birds_rep = {}
    for name, outs in fb_pol.items():
        decs, c_acc, w_acc = [], 0, 0
        for (a, b), sp in zip(fb_slices, fb_species, strict=True):
            d = recording_decision(outs[a:b].tolist())
            decs.append(d)
            useful = [i for i in range(a, b) if outs[i] != "noise"] or list(range(a, b))
            top_sp = classes[int(fb_ev["scores"][useful].max(0).argmax())]
            if d == "known":
                if top_sp == sp:
                    c_acc += 1
                else:
                    w_acc += 1
        focal_birds_rep[name] = {
            "files": len(fb_species),
            "decisions": dict(Counter(decs)),
            "correct_accepts": c_acc,
            "wrong_accepts": w_acc,
        }
    print(
        "Focal birds /70:",
        {
            k: (v["correct_accepts"], v["wrong_accepts"], v["decisions"].get("unknown", 0))
            for k, v in focal_birds_rep.items()
        },
        flush=True,
    )

    report = {
        "scope": "Thresholds selected strictly on the 1,063-row validation split. Production default BirdNET remains unchanged. Madhya Pradesh holdout unscored.",
        "policies": {
            "monotonic_unknown": MONOTONIC_UNKNOWN._asdict(),
            "monotonic_cautious": MONOTONIC_CAUTIOUS._asdict(),
        },
        "validation": val_rep,
        "original_test": test_rep,
        "reserved_western_ghats": res_rep,
        "verified_unfamiliar": ver_rep,
        "wabad": wab_rep,
        "focal_birds_70": focal_birds_rep,
        "frog_pilot": {
            "focal": frog_focal_rep,
            "timed_luteolus": frog_timed_rep,
            "esc50_controls": esc_rep,
        },
        "demand": dem_rep,
        "warblr": war_rep,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", OUT / "report.json", flush=True)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
