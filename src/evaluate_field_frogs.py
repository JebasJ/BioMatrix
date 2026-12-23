"""Offline multi-site evaluation of BirdNET-absent Indian frog soundscapes."""

import hashlib
import json
import math
from collections import Counter

import joblib
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts import collect_field_frogs as ff
from scripts import collect_frog_check as frogs
from scripts import collect_india_audio as india
from scripts import collect_india_b as india_b
from scripts import collect_verified_calls as verified_mod
from scripts import collect_wabad as wabad

from .acoustic import legacy_inputs, score_windows, window_batches
from .audio_expansion import pcm_digest
from .audio_review import recover_unknowns, review_decisions, wildlife_evidence
from .audit_timing import CUTOFF, annotation_mask, timing_percentile, waveform_peaks
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .call_search import Recording, find_matches
from .call_signature import disjoint_pairs, signature_features
from .config import MODELS, ROOT, SAMPLE_RATE
from .discover_calls import response_features, whole_features
from .discovery import density_clusters
from .evaluate_acoustic import interval
from .evaluate_frogs import controls as esc_controls
from .evaluate_monotonic import recording_decision
from .evaluate_noise import background_rows
from .evaluate_warblr import recordings as warblr_recordings
from .features import audio_quality, decode_audio
from .field_audio import prior_hashes
from .inference import WildlifeModels
from .monotonic_review import (
    MONOTONIC_CAUTIOUS,
    MONOTONIC_UNKNOWN,
    monotonic_decisions,
)
from .open_set import unit_vectors
from .perch import PerchEncoder
from .recurrence import cluster_scores, reference_pairs, retrieval
from .train_calls import load_inputs, session_splits

OUT = MODELS / "discovery_experiment" / "field_frogs.json"
MAX_SECONDS = 180
WIDTH = 4 * 32000


def all_prior_hashes():
    """Include every previously collected local audio file, including WABAD and Type B."""
    seen = set(prior_hashes())
    for folder in (wabad.OUT, india_b.OUT):
        inv = json.loads((folder / "inventory.json").read_text())
        for name in inv:
            path = folder / name
            try:
                sf.read(path, dtype="float32")
                seen.add(pcm_digest(path))
            except sf.LibsndfileError:
                s = decode_audio(path, sample_rate_target=32000, local_only=True)
                pcm = np.clip(s * 32768, -32768, 32767).astype("<i2")
                seen.add(hashlib.sha256(pcm.tobytes()).hexdigest())
    return seen


def paired_timed_records():
    """Load the two previously collected timed frog files for cross-site pairing."""
    paired = {}
    # 1. Validated Karnataka Raorchestes luteolus from frog_check (GPS unavailable).
    frog_inv = json.loads((frogs.OUT / "inventory.json").read_text())["timed"]
    tkey, trec = next(iter(frog_inv.items()))
    boxes = []
    for row in india.rows("type_A_annotations.csv"):
        if india.key(row["media_file_name"]) == tkey and row["validation"] != "0":
            boxes.append(
                [
                    float(row["begin_time"]),
                    float(row["end_time"]),
                    float(row["low_freq"]),
                    float(row["high_freq"]),
                    trec["species"],
                ]
            )
    paired[tkey] = {
        "id": tkey,
        "species": trec["species"],
        "state": trec["state"],
        "session": trec["session"],
        "in_birdnet": False,
        "in_perch": True,
        "validated": True,
        "cohort": "paired_prior",
        "path": frogs.OUT / tkey,
        "sha256": trec["sha256"],
        "boxes": sorted(boxes),
        "other_boxes": [],
    }
    # 2. Validated Himachal Pradesh Bufotes latastii from verified_calls (separate GPS site).
    vkey = "himachalPradesh_20250614_4977b393"
    vinv = json.loads((verified_mod.OUT / "inventory.json").read_text())[vkey]
    b_boxes, other_boxes = [], []
    for row in india.rows("type_A_annotations.csv"):
        if india.key(row["media_file_name"]) == vkey and row["validation"] != "0":
            sp = " ".join(row["scientific_name"].split()[:2])
            box = [
                float(row["begin_time"]),
                float(row["end_time"]),
                float(row["low_freq"]),
                float(row["high_freq"]),
                sp,
            ]
            if sp == "Bufotes latastii":
                b_boxes.append(box)
            else:
                other_boxes.append(box)
    paired[vkey] = {
        "id": vkey,
        "species": "Bufotes latastii",
        "state": "himachalPradesh",
        "session": vinv["session"],
        "in_birdnet": False,
        "in_perch": False,
        "validated": True,
        "cohort": "paired_prior",
        "path": verified_mod.OUT / vkey,
        "sha256": vinv["sha256"],
        "boxes": sorted(b_boxes),
        "other_boxes": sorted(other_boxes),
    }
    return paired


def verify_sites(records, metadata):
    """Use source dates and GPS for both cohorts. Never infer an unseen site from a file ID."""
    locations = {}
    for row in metadata:
        key = india.key(row["media_file_name"])
        if key not in records:
            continue
        if key in locations:
            raise ValueError(f"Duplicate location metadata for {key}")
        locations[key] = ff.location(row)
        records[key]["date"] = row["recording_date"]
    if locations.keys() != records.keys():
        raise ValueError("Incomplete location metadata")
    seen = set()
    for key, rec in records.items():
        loc = locations[key]
        rec["gps_verified"] = loc is not None
        if loc is None:
            if rec["cohort"] == "new":
                raise ValueError(f"Missing GPS for new field recording {key}")
            rec["site"] = "unverified"
        else:
            if loc in seen:
                raise ValueError(f"Repeated GPS site for {key}")
            seen.add(loc)
            if rec["cohort"] == "paired_prior":
                rec["site"] = f"prior-{key}"


def verify_and_load():
    """Verify plan, inventory, SHA-256, and zero PCM overlap against all prior local audio."""
    plan = ff.selection(offline_only=True)
    if plan != json.loads((ff.OUT / "plan.json").read_text()):
        raise ValueError("Field frog selection plan changed")
    inv = json.loads((ff.OUT / "inventory.json").read_text())
    if set(plan) != set(inv):
        raise ValueError("Incomplete field frog inventory")
    for key, rec in plan.items():
        if any(inv[key].get(k) != v for k, v in rec.items()):
            raise ValueError(f"Changed field frog metadata: {key}")

    prior = all_prior_hashes()
    seen_new = set()
    records = {}
    for key, rec in sorted(inv.items()):
        path = ff.OUT / key
        if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError(f"File bytes changed: {key}")
        digest = pcm_digest(path)
        if digest in prior:
            raise ValueError(f"Repeats prior local audio: {key}")
        if digest in seen_new:
            raise ValueError(f"Duplicate within new field frogs: {key}")
        seen_new.add(digest)
        records[key] = {
            **rec,
            "cohort": "new",
            "path": path,
            "pcm_sha256": digest,
            "other_boxes": [],
        }

    for key, rec in paired_timed_records().items():
        if hashlib.sha256(rec["path"].read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError(f"Paired prior file changed: {key}")
        records[key] = {**rec, "pcm_sha256": pcm_digest(rec["path"])}
    verify_sites(records, india.rows("type_A_metadata.csv"))
    return records, len(prior)


def valid_box(box, duration):
    a, b, lo, hi, _ = box
    return 0 <= a < b <= duration + 1e-3 and 0 <= lo < hi


def timing_boxes(boxes, duration):
    """Clip ultrasonic upper bounds to the 12 kHz spectral audit band."""
    return [
        [a, b, min(lo, 11999.0), min(hi, 12000.0), sp]
        for a, b, lo, hi, sp in boxes
        if b <= duration and lo < 12000.0
    ]


def window_labels(boxes, other_boxes, n_windows):
    """Classify each 4s window as annotated frog, unannotated background (>=4s clear), or edge."""
    kinds = []
    for idx in range(n_windows):
        start = 4 * idx
        end = start + 4
        has_target = any(
            0 <= a < b and b - a <= 8 and start <= (a + b) / 2 < end for a, b, *_ in boxes
        )
        other_ov = any(a < end and b > start for a, b, *_ in other_boxes)
        any_near = any(a < end + 4 and b > start - 4 for a, b, *_ in (*boxes, *other_boxes))
        if has_target and not other_ov:
            kinds.append("annotated")
        elif not any_near:
            kinds.append("unannotated")
        else:
            kinds.append("edge")
    return kinds


def slice_clips(samples, max_seconds=MAX_SECONDS):
    trimmed = np.asarray(samples[: max_seconds * 32000], dtype=np.float32)
    n = max(1, math.ceil(len(trimmed) / WIDTH))
    padded = np.pad(trimmed, (0, n * WIDTH - len(trimmed)))
    clips = padded.reshape(n, WIDTH)
    fingerprints = [hashlib.sha256(c.tobytes()).digest() if c.any() else None for c in clips]
    return clips, fingerprints


def encode_gallery(clips, bn_enc, perch_enc, bundle, screened_model):
    """Extract BirdNET, outside-animal profile, Perch, acoustic signature, and frozen policies."""
    n = len(clips)
    priors, embs, ctxs, profiles = [], [], [], []
    with torch.jit.optimized_execution(False):
        for i in range(0, n, 16):
            batch = clips[i : i + 16]
            p, e, c = bn_enc.encode(batch, 32000, return_context=True)
            _, prof = whole_features(bn_enc, batch)
            priors.append(p)
            embs.append(e)
            ctxs.append(c)
            profiles.append(prof)
    prior_m = np.concatenate(priors)
    bn_emb = np.concatenate(embs)
    ctx4 = np.concatenate(ctxs)
    prof = np.concatenate(profiles)

    perch_parts = []
    for i in range(0, n, 16):
        perch_parts.append(perch_enc.encode(clips[i : i + 16])[1])
    perch_emb = np.concatenate(perch_parts)

    sig = signature_features(clips, bn_emb)["signature"]

    prior_leg, out_leg = legacy_inputs(prior_m, ctx4[:, :2], bn_enc.exact_matched)
    scores, noise, novelty, base_out = score_windows(
        bundle, prior_leg, bn_emb, out_leg, bn_enc.exact_matched
    )
    reduced = resample_poly(clips, SAMPLE_RATE, 32000, axis=1)
    silent = np.array([audio_quality(x) < 0.025 for x in reduced])
    noise_t = bundle["calibration"]["noise_threshold"]
    base = np.where(silent, "noise", base_out)
    margin = np.where(silent, "noise", review_decisions(scores, prior_m, ctx4[:, :2], base))
    n_rev = np.where(
        silent,
        "noise",
        recover_unknowns(base, novelty, bundle["calibration"], wildlife_evidence(prior_m, ctx4)),
    )
    mono_u = np.where(
        silent,
        "noise",
        monotonic_decisions(scores, prior_m, ctx4, noise, noise_t, MONOTONIC_UNKNOWN),
    )
    mono_c = np.where(
        silent,
        "noise",
        monotonic_decisions(scores, prior_m, ctx4, noise, noise_t, MONOTONIC_CAUTIOUS),
    )
    _, _, _, sc_out = score_windows(
        screened_model.transfer, prior_m, bn_emb, ctx4[:, :2], bn_enc.matched
    )
    screened = np.where(silent, "noise", sc_out)

    bn_u = unit_vectors(bn_emb)
    pe_u = unit_vectors(perch_emb)
    bp_u = unit_vectors(np.concatenate([bn_u, pe_u], axis=1))
    bn_prof = response_features(bn_emb, prof)

    return {
        "vectors": {
            "birdnet": bn_u,
            "birdnet_profile": bn_prof,
            "perch": pe_u,
            "birdnet_perch": bp_u,
            "signature": sig,
        },
        "raw_bn": bn_emb,
        "scores": scores,
        "outside_animal": ctx4[:, 2],
        "novelty": novelty,
        "policies": {
            "baseline": base,
            "margin_review": margin,
            "noise_review": n_rev,
            "screened_full": screened,
            "monotonic_unknown": mono_u,
            "monotonic_cautious": mono_c,
        },
    }


def validation_bn_mean(bn_enc):
    """Mean BirdNET embedding on the validation split only (for zero-leakage centering)."""
    rows, _ = load_inputs()
    splits = session_splits(rows)
    val_rows = [rows[i] for i in np.flatnonzero(splits == "validation")]
    embs = []
    with torch.jit.optimized_execution(False):
        for _, batch in window_batches(val_rows, batch_size=24):
            embs.append(bn_enc.encode(batch, 32000)[1])
    return np.concatenate(embs).mean(axis=0)


def eval_search_mode(
    frog_recs, control_recs, vec_name, query_windows, *, pool_ids=None, subset_fn=None
):
    """Cross-site search by example (top-1, top-5, mAP, control intrusions, unmatched ROC-AUC)."""
    # find_matches removes same-site recordings. Positive pairs also require distinct dates.
    gallery_all = []
    meta = {}
    for rec in frog_recs:
        if pool_ids is not None and rec["id"] not in pool_ids:
            continue
        gallery_all.append(
            Recording(
                id=rec["id"],
                group=f"site:{rec['site']}",
                path=rec["path"],
                offset=0.0,
                vectors=rec["vectors"][vec_name],
                fingerprints=rec["fingerprints"],
            )
        )
        meta[rec["id"]] = rec
    for ctrl in control_recs:
        if pool_ids is not None and ctrl["id"] not in pool_ids:
            continue
        gallery_all.append(
            Recording(
                id=ctrl["id"],
                group=f"ctrl:{ctrl['group']}",
                path=None,
                offset=0.0,
                vectors=ctrl["vectors"][vec_name],
                fingerprints=ctrl["fingerprints"],
            )
        )
        meta[ctrl["id"]] = ctrl

    top1_hits, top5_hits, rel5, ctrl5, aps = [], [], [], [], []
    query_sites = []
    matched_top1_scores, unmatched_top1_scores = [], []
    for rec in frog_recs:
        if subset_fn is not None and not subset_fn(rec):
            continue
        w_idx = query_windows[rec["id"]]
        if w_idx is None:
            continue
        # Ensure at least one positive exists in the full frog cohort at another site & date.
        has_pos_anywhere = any(
            other["id"] != rec["id"]
            and other["species"] == rec["species"]
            and other["site"] != rec["site"]
            and other["date"] != rec["date"]
            for other in frog_recs
        )
        if not has_pos_anywhere:
            continue
        q_obj = Recording(
            id=rec["id"],
            group=f"site:{rec['site']}",
            path=rec["path"],
            offset=0.0,
            vectors=rec["vectors"][vec_name],
            fingerprints=rec["fingerprints"],
        )
        # Filter out same (species, date) in gallery for strict cross-site AND cross-date search.
        elig_gallery = [
            g
            for g in gallery_all
            if not (
                meta[g.id].get("species") == rec["species"]
                and meta[g.id].get("date") == rec["date"]
            )
        ]
        matches = find_matches(q_obj, w_idx, elig_gallery, limit=len(elig_gallery))
        top5 = matches[:5]
        hits_all = [1 if meta[m["id"]].get("species") == rec["species"] else 0 for m in matches]
        top1_hits.append(hits_all[0] if hits_all else 0)
        top5_hits.append(int(any(hits_all[:5])))
        rel5.append(sum(hits_all[:5]))
        ctrl5.append(sum(1 for m in top5 if meta[m["id"]].get("kind") == "control"))
        n_pos_pool = sum(hits_all)
        if n_pos_pool:
            c, ap = 0, 0.0
            for rank, h in enumerate(hits_all, 1):
                if h:
                    c += 1
                    ap += c / rank
            aps.append(ap / n_pos_pool)
        else:
            aps.append(0.0)
        query_sites.append(f"site:{rec['site']}")
        if matches:
            matched_top1_scores.append((matches[0]["cosine"], bool(hits_all[0])))
        # Leave-one-species-out unmatched query (all other recordings of same species removed!)
        unmatched_gallery = [g for g in elig_gallery if meta[g.id].get("species") != rec["species"]]
        um = find_matches(q_obj, w_idx, unmatched_gallery, limit=1)
        if um:
            unmatched_top1_scores.append(um[0]["cosine"])

    n = len(top1_hits)
    # The controls include bird-absent and unverified background recordings.
    frog_only_gallery = [g for g in gallery_all if meta[g.id].get("kind") != "control"]
    ctrl_top1_scores = []
    if frog_only_gallery:
        for ctrl in control_recs:
            valid_w = [i for i, fp in enumerate(ctrl["fingerprints"]) if fp is not None]
            if not valid_w:
                continue
            q_ctrl = Recording(
                id=ctrl["id"],
                group=f"ctrl:{ctrl['group']}",
                path=None,
                offset=0.0,
                vectors=ctrl["vectors"][vec_name],
                fingerprints=ctrl["fingerprints"],
            )
            cm = find_matches(q_ctrl, valid_w[0], frog_only_gallery, limit=1)
            if cm:
                ctrl_top1_scores.append(cm[0]["cosine"])

    pos_scores = [s for s, ok in matched_top1_scores if ok]
    thresholds = {}
    for th in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        thresholds[f"{th:.2f}"] = {
            "true_top1_recall": sum(s >= th and ok for s, ok in matched_top1_scores) / max(n, 1),
            "unmatched_frog_false_match": (
                sum(s >= th for s in unmatched_top1_scores) / len(unmatched_top1_scores)
                if unmatched_top1_scores
                else None
            ),
            "control_query_false_match": (
                sum(s >= th for s in ctrl_top1_scores) / len(ctrl_top1_scores)
                if ctrl_top1_scores
                else None
            ),
        }

    auc_unmatched = (
        float(
            roc_auc_score(
                [1] * len(pos_scores) + [0] * len(unmatched_top1_scores),
                pos_scores + unmatched_top1_scores,
            )
        )
        if pos_scores and unmatched_top1_scores
        else None
    )
    auc_control = (
        float(
            roc_auc_score(
                [1] * len(pos_scores) + [0] * len(ctrl_top1_scores),
                pos_scores + ctrl_top1_scores,
            )
        )
        if pos_scores and ctrl_top1_scores
        else None
    )
    return {
        "queries": n,
        "top1": int(sum(top1_hits)),
        "top5": int(sum(top5_hits)),
        "relevant_in_top5": int(sum(rel5)),
        "control_in_top5": int(sum(ctrl5)),
        "map": float(np.mean(aps)) if aps else None,
        "control_queries": len(ctrl_top1_scores),
        "unmatched_queries": len(unmatched_top1_scores),
        "auc_true_vs_unmatched_frog": auc_unmatched,
        "auc_true_vs_control_query": auc_control,
        "thresholds": thresholds,
        "_top5_arr": np.array(top5_hits, dtype=float),
        "_ap_arr": np.array(aps, dtype=float),
        "_groups": np.array(query_sites),
    }


def eval_auto_discovery(items, vec_names, classes):
    """Automatic cross-site discovery (1 window per file, no query example)."""
    rows = [
        {
            "id": r["id"],
            "source": "field_frogs" if r["kind"] == "unknown" else r.get("source", "control"),
            "group_id": f"site:{r['site']}" if r["kind"] == "unknown" else f"ctrl:{r['group']}",
            "kind": r["kind"],
            "labels": [r["species"]] if r["kind"] == "unknown" else [],
            "path": r["id"],
            "offset": 0,
        }
        for r in items
    ]
    groups = np.array([r["group_id"] for r in rows])
    cross, truth = reference_pairs(rows, classes)
    # Also forbid same (species, date) pairs
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if (
                a["kind"] == "unknown"
                and b["kind"] == "unknown"
                and a["species"] == b["species"]
                and a["date"] == b["date"]
            ):
                cross[i, j] = False
                truth[i, j] = False
    query = truth.any(axis=1)
    ap_map = {}
    methods = {}
    for name in vec_names:
        mat = np.stack([r["rep_vectors"][name] for r in items])
        sim = np.clip(mat @ mat.T, -1, 1)
        first, ap_map[name] = retrieval(sim, cross, truth)
        pairs5 = disjoint_pairs(sim, groups, budget=5)
        pairs10 = disjoint_pairs(sim, groups, budget=10)
        methods[name] = {
            "first_correct": int(first),
            "map": float(ap_map[name].mean()) if query.any() else None,
            "top5_pairs_correct": sum(bool(truth[i, j]) for i, j in pairs5),
            "top5_pairs_reviewed": len(pairs5),
            "top5_noise_pairs": sum(
                "noise" in (rows[i]["kind"], rows[j]["kind"]) for i, j in pairs5
            ),
            "top10_pairs_correct": sum(bool(truth[i, j]) for i, j in pairs10),
            "top10_pairs_reviewed": len(pairs10),
            "top10_noise_pairs": sum(
                "noise" in (rows[i]["kind"], rows[j]["kind"]) for i, j in pairs10
            ),
            "hdbscan": cluster_scores(density_clusters(mat), rows, classes, cross, truth),
        }
    if query.any() and "birdnet" in ap_map:
        for name in vec_names:
            if name != "birdnet":
                methods[name]["map_delta_vs_birdnet_95pct"] = interval(
                    ap_map[name] - ap_map["birdnet"], groups[query]
                )
    return {
        "observations": len(items),
        "eligible_queries": int(query.sum()),
        "positive_pairs": int(np.triu(truth, 1).sum()),
        "methods": methods,
    }


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    records, prior_count = verify_and_load()
    print(
        f"Verified {len(records)} frog field recordings against {prior_count} prior PCM hashes",
        flush=True,
    )

    rows, classes = load_inputs()
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bn_enc = BirdnetEncoder(device, classes, BIRDNET_ALIASES, separate_human=True)
    perch_enc = PerchEncoder(classes, device="cpu")
    screened = WildlifeModels(audio_variant="screened_full")
    val_mean = validation_bn_mean(bn_enc)

    # 1. Decode, run spectral timing audit, slice <=180s windows, and encode all 34 frog files
    frog_recs = []
    timing = {}
    for idx, (key, rec) in enumerate(sorted(records.items()), 1):
        wave = decode_audio(rec["path"], sample_rate_target=32000, local_only=True)
        dur = len(wave) / 32000.0
        good_boxes = [b for b in rec["boxes"] if valid_box(b, dur)]
        # Align length to 50 ms blocks (1,600 samples at 32 kHz) for circular-shift timing check.
        cap = min(len(wave), 650 * 32000)
        check_wave = wave[: (cap // 1600) * 1600]
        check_dur = len(check_wave) / 32000.0
        check_boxes = timing_boxes(good_boxes, check_dur)
        peaks, p_dur = waveform_peaks(check_wave, "cpu")
        rank = timing_percentile(peaks, annotation_mask(check_boxes, p_dur))
        timing[key] = {
            "species": rec["species"],
            "cohort": rec["cohort"],
            "duration_s": round(dur, 2),
            "boxes": len(rec["boxes"]),
            "invalid_boxes": len(rec["boxes"]) - len(good_boxes),
            "timing_percentile": rank,
            "timing_pass": bool(rank is not None and rank >= CUTOFF),
        }
        clips, fps = slice_clips(wave, MAX_SECONDS)
        w_kinds = window_labels(good_boxes, rec["other_boxes"], len(clips))
        enc = encode_gallery(clips, bn_enc, perch_enc, bundle, screened)
        enc["vectors"]["birdnet_centered"] = unit_vectors(enc["raw_bn"] - val_mean)

        # Representative windows for automatic discovery & query modes:
        ann_idx = [i for i, k in enumerate(w_kinds) if k == "annotated" and fps[i] is not None]
        rms = np.sqrt(np.mean(clips**2, axis=1))
        non_silent = [i for i, fp in enumerate(fps) if fp is not None]
        peak_rms_i = int(max(non_silent, key=lambda i: rms[i]))
        # Blind default representative (matches discover_calls.representative: prefer unknown, tie-break by outside_animal).
        base_out = enc["policies"]["baseline"]
        order = {"unknown": 0, "ambiguous": 1, "known": 1, "noise": 2}
        best_rank = min(order[str(base_out[i])] for i in non_silent)
        rep_blind = int(
            max(
                (i for i in non_silent if order[str(base_out[i])] == best_rank),
                key=lambda i: float(enc["outside_animal"][i]),
            )
        )
        rep_ann = ann_idx[0] if ann_idx else peak_rms_i
        frog_recs.append(
            {
                **rec,
                "kind": "unknown",
                "timing_pass": timing[key]["timing_pass"],
                "n_windows": len(clips),
                "window_kinds": w_kinds,
                "fingerprints": fps,
                "vectors": enc["vectors"],
                "policies": enc["policies"],
                "scores": enc["scores"],
                "file_decisions": {
                    p: recording_decision(v.tolist()) for p, v in enc["policies"].items()
                },
                "q_timed_first": ann_idx[0] if ann_idx else None,
                "q_blind_first": 0 if fps[0] is not None else non_silent[0],
                "q_blind_peak": peak_rms_i,
                "rep_ann_idx": rep_ann,
                "rep_blind_idx": rep_blind,
                "rep_vectors_ann": {k: v[rep_ann] for k, v in enc["vectors"].items()},
                "rep_vectors_blind": {k: v[rep_blind] for k, v in enc["vectors"].items()},
            }
        )
        if idx % 10 == 0 or idx == len(records):
            print(f"Encoded {idx}/{len(records)} frog recordings", flush=True)
    print(
        f"Timing passed: {sum(r['timing_pass'] for r in frog_recs)}/{len(frog_recs)}",
        "new:",
        f"{sum(r['timing_pass'] for r in frog_recs if r['cohort'] == 'new')}/32",
        flush=True,
    )

    # 2. Encode background controls for retrieval. Only ESC-50 and Warblr enter clustering.
    control_recs = []
    # ESC-50 (38 test noise controls)
    for row in esc_controls(rows):
        wave = decode_audio(ROOT / row["path"], sample_rate_target=32000, local_only=True)
        clips, fps = slice_clips(wave, 12)
        enc = encode_gallery(clips, bn_enc, perch_enc, bundle, screened)
        enc["vectors"]["birdnet_centered"] = unit_vectors(enc["raw_bn"] - val_mean)
        control_recs.append(
            {
                "id": f"esc:{row['source_id']}",
                "group": f"esc:{row['source_id']}",
                "source": "ESC-50",
                "kind": "control",
                "fingerprints": fps,
                "vectors": enc["vectors"],
                "rep_vectors_ann": {k: v[0] for k, v in enc["vectors"].items()},
                "rep_vectors_blind": {k: v[0] for k, v in enc["vectors"].items()},
            }
        )
    # Warblr bird-absent (50 recordings)
    w_idx = 0
    for label, audio in warblr_recordings():
        if label != "absence":
            continue
        w_idx += 1
        clips, fps = slice_clips(audio, 12)
        enc = encode_gallery(clips, bn_enc, perch_enc, bundle, screened)
        enc["vectors"]["birdnet_centered"] = unit_vectors(enc["raw_bn"] - val_mean)
        control_recs.append(
            {
                "id": f"warblr_abs:{w_idx:02d}",
                "group": f"warblr_abs:{w_idx:02d}",
                "source": "Warblr_absence",
                "kind": "control",
                "fingerprints": fps,
                "vectors": enc["vectors"],
                "rep_vectors_ann": {k: v[0] for k, v in enc["vectors"].items()},
                "rep_vectors_blind": {k: v[0] for k, v in enc["vectors"].items()},
            }
        )
    # DEMAND (first 12s from each scene)
    seen_scene = set()
    for row in background_rows():
        scene = row["group"]
        if scene in seen_scene:
            continue
        seen_scene.add(scene)
        wave = decode_audio(ROOT / row["path"], sample_rate_target=32000, local_only=True)
        clips, fps = slice_clips(wave, 12)
        enc = encode_gallery(clips, bn_enc, perch_enc, bundle, screened)
        enc["vectors"]["birdnet_centered"] = unit_vectors(enc["raw_bn"] - val_mean)
        control_recs.append(
            {
                "id": f"demand:{scene}",
                "group": f"demand:{scene}",
                "source": f"DEMAND_{row['kind']}",
                "kind": "control",
                "fingerprints": fps,
                "vectors": enc["vectors"],
                "rep_vectors_ann": {k: v[0] for k, v in enc["vectors"].items()},
                "rep_vectors_blind": {k: v[0] for k, v in enc["vectors"].items()},
            }
        )
    print(f"Encoded {len(control_recs)} background controls", flush=True)

    # 3. Detection summary across policies
    pol_names = list(frog_recs[0]["policies"].keys())
    detection = {}
    subsets = {
        "all_34": lambda r: True,
        "new_32": lambda r: r["cohort"] == "new",
        "kerala_30": lambda r: r["state"] == "kerala",
        "absent_both_26": lambda r: not r["in_perch"],
        "perch_only_8": lambda r: r["in_perch"],
        "timing_pass": lambda r: r["timing_pass"],
    }
    for sname, sfn in subsets.items():
        sub = [r for r in frog_recs if sfn(r)]
        entry = {
            "files": len(sub),
            "file_decisions": {},
            "annotated_windows": {},
            "unannotated_windows": {},
        }
        for p in pol_names:
            entry["file_decisions"][p] = dict(Counter(r["file_decisions"][p] for r in sub))
            ann_d, unann_d = [], []
            ann_empty_k, ann_named_k = 0, 0
            for r in sub:
                for i, wk in enumerate(r["window_kinds"]):
                    d = r["policies"][p][i]
                    if wk == "annotated":
                        ann_d.append(d)
                        if d == "known":
                            if r["scores"][i].max() < 0.15 and p in (
                                "baseline",
                                "margin_review",
                                "noise_review",
                            ):
                                ann_empty_k += 1
                            else:
                                ann_named_k += 1
                    elif wk == "unannotated":
                        unann_d.append(d)
            entry["annotated_windows"][p] = {
                "n": len(ann_d),
                "decisions": dict(Counter(ann_d)),
                "unknown_rate": sum(x == "unknown" for x in ann_d) / len(ann_d) if ann_d else None,
                "named_known": ann_named_k,
                "empty_known": ann_empty_k,
            }
            entry["unannotated_windows"][p] = {
                "n": len(unann_d),
                "decisions": dict(Counter(unann_d)),
                "unknown_rate": sum(x == "unknown" for x in unann_d) / len(unann_d)
                if unann_d
                else None,
            }
        detection[sname] = entry
    print(
        "Detection (all_34 annotated):",
        {
            p: (d["decisions"], round(d["unknown_rate"], 3))
            for p, d in detection["all_34"]["annotated_windows"].items()
        },
        flush=True,
    )
    print(
        "Detection (all_34 unannotated):",
        {
            p: (d["decisions"], round(d["unknown_rate"], 3))
            for p, d in detection["all_34"]["unannotated_windows"].items()
        },
        flush=True,
    )

    # 4. Cross-site search by example & false-match analysis
    vec_names = [
        "birdnet",
        "birdnet_profile",
        "perch",
        "birdnet_perch",
        "birdnet_centered",
        "signature",
    ]
    q_modes = {
        "timed_first": {r["id"]: r["q_timed_first"] for r in frog_recs},
        "blind_first": {r["id"]: r["q_blind_first"] for r in frog_recs},
        "blind_peak": {r["id"]: r["q_blind_peak"] for r in frog_recs},
    }
    default_alert_ids = {
        r["id"] for r in frog_recs if r["file_decisions"]["baseline"] == "unknown"
    } | {c["id"] for c in control_recs}
    mono_alert_ids = {
        r["id"] for r in frog_recs if r["file_decisions"]["monotonic_unknown"] == "unknown"
    } | {c["id"] for c in control_recs}
    gps_recs = [r for r in frog_recs if r["gps_verified"]]
    search = {}
    for qm_name, q_map in q_modes.items():
        search[qm_name] = {}
        for sub_name, sub_fn in [
            ("all_34", None),
            ("gps_verified", None),
            ("absent_both_26", lambda r: not r["in_perch"]),
            ("perch_only_8", lambda r: r["in_perch"]),
            ("timing_pass", lambda r: r["timing_pass"]),
        ]:
            res = {}
            raw = {}
            for vn in vec_names:
                # Exclude missing GPS from both sides of the strict comparison.
                cohort = gps_recs if sub_name == "gps_verified" else frog_recs
                out_m = eval_search_mode(cohort, control_recs, vn, q_map, subset_fn=sub_fn)
                raw[vn] = out_m
                res[vn] = {k: v for k, v in out_m.items() if not k.startswith("_")}
            # Paired site-bootstrap deltas vs birdnet
            base_top5 = raw["birdnet"]["_top5_arr"]
            base_ap = raw["birdnet"]["_ap_arr"]
            grps = raw["birdnet"]["_groups"]
            if len(grps):
                for vn in vec_names:
                    if vn != "birdnet":
                        res[vn]["top5_delta_vs_birdnet_95pct"] = interval(
                            raw[vn]["_top5_arr"] - base_top5, grps
                        )
                        res[vn]["map_delta_vs_birdnet_95pct"] = interval(
                            raw[vn]["_ap_arr"] - base_ap, grps
                        )
            search[qm_name][sub_name] = res
        # Alert-filtered pools for BirdNET & BirdNET+Perch on all_34
        search[qm_name]["alerts_comparison"] = {}
        for pname, pids in [
            ("all_files", None),
            ("default_alerts_only", default_alert_ids),
            ("monotonic_alerts_only", mono_alert_ids),
        ]:
            search[qm_name]["alerts_comparison"][pname] = {
                vn: {
                    k: v
                    for k, v in eval_search_mode(
                        frog_recs, control_recs, vn, q_map, pool_ids=pids
                    ).items()
                    if not k.startswith("_")
                }
                for vn in ("birdnet", "perch", "birdnet_perch")
            }
    print(f"\nSEARCH timed_first (all_34, +{len(control_recs)} controls):")
    for vn, d in search["timed_first"]["all_34"].items():
        print(
            f"  {vn:18s} top1={d['top1']}/{d['queries']} top5={d['top5']}/{d['queries']} rel5={d['relevant_in_top5']} ctrl5={d['control_in_top5']} mAP={d['map']:.3f} auc_unm={d['auc_true_vs_unmatched_frog']:.3f} auc_ctrl={d['auc_true_vs_control_query']:.3f}"
        )
    print("\nSEARCH timed_first (absent_both_26 — absent from BOTH BirdNET & Perch!):")
    for vn, d in search["timed_first"]["absent_both_26"].items():
        print(
            f"  {vn:18s} top1={d['top1']}/{d['queries']} top5={d['top5']}/{d['queries']} rel5={d['relevant_in_top5']} ctrl5={d['control_in_top5']} mAP={d['map']:.3f} auc_unm={d['auc_true_vs_unmatched_frog']:.3f}"
        )

    # 5. Automatic cross-site discovery (1 representative window per recording, no query example)
    discovery = {}
    for rep_mode in ("ann", "blind"):
        frog_items = [{**r, "rep_vectors": r[f"rep_vectors_{rep_mode}"]} for r in frog_recs]
        ctrl_items = [
            {**c, "kind": "noise", "rep_vectors": c[f"rep_vectors_{rep_mode}"]}
            for c in control_recs
            if c["source"] in ("ESC-50", "Warblr_absence")
        ]
        discovery[rep_mode] = {
            "frogs_only_34": eval_auto_discovery(frog_items, vec_names, classes),
            "gps_verified": eval_auto_discovery(
                [r for r in frog_items if r["gps_verified"]], vec_names, classes
            ),
            "absent_both_26": eval_auto_discovery(
                [r for r in frog_items if not r["in_perch"]], vec_names, classes
            ),
            "frogs_plus_88_controls": eval_auto_discovery(
                frog_items + ctrl_items, vec_names, classes
            ),
        }
    print("\nAUTO DISCOVERY (rep=ann, frogs_only_34):")
    for vn, d in discovery["ann"]["frogs_only_34"]["methods"].items():
        print(
            f"  {vn:18s} top1={d['first_correct']} mAP={d['map']:.3f} p5={d['top5_pairs_correct']}/{d['top5_pairs_reviewed']} p10={d['top10_pairs_correct']}/{d['top10_pairs_reviewed']} hdb_f1={d['hdbscan']['pairs']['f1']:.3f}"
        )
    print("\nAUTO DISCOVERY (rep=ann, absent_both_26):")
    for vn, d in discovery["ann"]["absent_both_26"]["methods"].items():
        print(
            f"  {vn:18s} top1={d['first_correct']} mAP={d['map']:.3f} p5={d['top5_pairs_correct']}/{d['top5_pairs_reviewed']} p10={d['top10_pairs_correct']}/{d['top10_pairs_reviewed']} hdb_f1={d['hdbscan']['pairs']['f1']:.3f}"
        )
    print("\nAUTO DISCOVERY (rep=ann, frogs_plus_88_controls):")
    for vn, d in discovery["ann"]["frogs_plus_88_controls"]["methods"].items():
        print(
            f"  {vn:18s} top1={d['first_correct']} mAP={d['map']:.3f} p5={d['top5_pairs_correct']}/{d['top5_pairs_reviewed']}(noise={d['top5_noise_pairs']}) p10={d['top10_pairs_correct']}/{d['top10_pairs_reviewed']}(noise={d['top10_noise_pairs']})"
        )

    report = {
        "scope": "Frozen offline evaluation on multi-site BirdNET-absent Indian frog soundscapes (32 new sites and 2 prior recordings, one without GPS). Zero fitting or threshold selection on frogs.",
        "prior_pcm_checked": prior_count,
        "inventory_sha256": hashlib.sha256((ff.OUT / "inventory.json").read_bytes()).hexdigest(),
        "cohort": {
            "total_recordings": len(frog_recs),
            "gps_verified_recordings": len(gps_recs),
            "new_recordings": sum(r["cohort"] == "new" for r in frog_recs),
            "paired_prior_recordings": sum(r["cohort"] == "paired_prior" for r in frog_recs),
            "species_counts": dict(Counter(r["species"] for r in frog_recs)),
            "absent_from_both_species": sorted(
                {r["species"] for r in frog_recs if not r["in_perch"]}
            ),
            "perch_only_species": sorted({r["species"] for r in frog_recs if r["in_perch"]}),
            "control_counts": dict(Counter(c["source"] for c in control_recs)),
            "timing_passed": sum(r["timing_pass"] for r in frog_recs),
            "timing_passed_new": sum(r["timing_pass"] for r in frog_recs if r["cohort"] == "new"),
        },
        "timing": timing,
        "detection": detection,
        "search_scope": (
            "gps_verified excludes recordings without GPS from queries and gallery. "
            "AUC compares correct top-1 scores with unmatched or control queries. "
            "Alert filters retain all controls."
        ),
        "search": search,
        "discovery": discovery,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
