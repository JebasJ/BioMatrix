"""Exhaustive WG<->TypeA alignment audit and leak-free clean audio manifest builder."""

import json
from collections import Counter
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from scripts.collect_clean_cohort import OUT as COHORT_DIR
from scripts.collect_clean_cohort import exhaustive_plan, sha256
from scripts.collect_paired_audio import GHATS, local_files
from scripts.collect_paired_audio import OUT as PAIRED_OUT
from scripts.collect_targeted_audio import session_key
from src.audio_expansion import EXPERIMENT
from src.audio_integrity import scan
from src.audit_audio_pairs import (
    DURATION,
    matching_audio,
    peak_similarity,
    read,
    waveform_correlation,
    waveform_index,
)
from src.audit_timing import (
    CUTOFF,
    RATE,
    annotation_boxes,
    annotation_mask,
    timing_percentile,
    waveform_peaks,
)
from src.batch import offline
from src.check_audio_sessions import windows
from src.config import DATA, MODELS, ROOT
from src.train_calls import load_inputs, session, session_splits

OUT = DATA / "expansion/experiments/clean_aligned"


def disposition(western, alternate=None):
    """Require positive spectral timing evidence (>= 95th pct) for retention or replacement."""
    for rank in (western, alternate):
        if rank is not None and not 0 <= rank <= 1:
            raise ValueError("Invalid timing rank")
    if western is not None and western >= CUTOFF:
        return "retain"
    if alternate is not None and alternate >= CUTOFF:
        return "replace"
    return "unresolved"


def load_verified_inventory():
    plan = exhaustive_plan()
    saved_plan = json.loads((COHORT_DIR / "plan.json").read_text())
    if plan != saved_plan:
        raise ValueError("Exhaustive pair plan changed since collection")
    inv = json.loads((COHORT_DIR / "inventory.json").read_text())
    if inv.keys() != plan.keys():
        raise ValueError("Incomplete exhaustive pair inventory")
    pairs = {}
    for alt, rec in sorted(inv.items()):
        if any(rec[k] != v for k, v in plan[alt].items()):
            raise ValueError(f"Metadata mismatch for {alt}")
        ta_path = ROOT / rec["type_a_path"]
        wg_path = ROOT / rec["western_path"]
        if sha256(ta_path) != rec["type_a_sha256"] or sha256(wg_path) != rec["western_sha256"]:
            raise ValueError(f"Checksum mismatch for {alt}")
        for path, expected_rate in ((wg_path, RATE), (ta_path, 48000)):
            info = sf.info(path)
            if (info.samplerate, info.channels, info.frames) != (
                expected_rate,
                1,
                expected_rate * DURATION,
            ):
                raise ValueError(f"Unexpected audio format for {path}")
        pairs[alt] = (wg_path, ta_path, rec)
    return pairs


def run_exhaustive_timing(pairs, device):
    """Run spectral timing, waveform correlation, duplicate scan, and negative controls."""
    boxes = annotation_boxes()
    all_wg = {p.name: p for p in local_files().values()}
    for folder in (
        GHATS / "unlabelled",
        PAIRED_OUT / "unseen",
        PAIRED_OUT.parent / "ghats_pilot",
        DATA / "expansion/experiments/ghats_repair/media",
        DATA / "expansion/experiments/ghats_repair/training/media",
        COHORT_DIR / "media",
    ):
        if folder.exists():
            for p in folder.glob("WGH_*.flac"):
                all_wg.setdefault(p.name, p)
    for wg_p, _, _ in pairs.values():
        all_wg.setdefault(wg_p.name, wg_p)

    # Full 4-minute duplicate scan across all local WG + all 88 Type A recordings
    ta_paths = [ta_p for _, (_, ta_p, _) in sorted(pairs.items())]
    dup_conflicts = scan([*sorted(all_wg.values()), *ta_paths])
    # Exclude self-matching pairs where WG and its own paired Type A genuinely share audio
    own_pairs = {frozenset({wg_p.name, ta_p.name}) for wg_p, ta_p, _ in pairs.values()}
    cross_duplicates = [c for c in dup_conflicts if frozenset(c["files"]) not in own_pairs]
    blocked_names = {name for c in cross_duplicates for name in c["files"]}

    index = waveform_index(list(all_wg.values()))
    file_rows = []
    masks_ge5, alts_ge5 = [], []
    for alt, (wg_p, ta_p, rec) in sorted(pairs.items()):
        x, y = read(wg_p), read(ta_p)
        corr = waveform_correlation(x, y)
        corr8 = waveform_correlation(resample_poly(x, 1, 4), resample_poly(y, 1, 4))
        first, seconds = waveform_peaks(x, device)
        second, _ = waveform_peaks(y, device)
        mask = annotation_mask(boxes[wg_p.name], seconds)
        w_rank = timing_percentile(first, mask)
        t_rank = timing_percentile(second, mask)
        if w_rank is None or t_rank is None:
            raise ValueError(f"Unscorable annotation mask for {wg_p.name}")
        ta_matches = matching_audio(y, index)
        cross_match = sorted(set(ta_matches) - {wg_p.name})
        action = disposition(w_rank, t_rank)
        is_dup = bool({wg_p.name, ta_p.name} & blocked_names) or bool(cross_match)
        row = {
            "type_a": alt,
            "western": wg_p.name,
            "type_a_path": rec["type_a_path"],
            "western_path": rec["western_path"],
            "date": rec["date"],
            "site": wg_p.name.split("_")[2],
            "shared_boxes": rec["shared_boxes"],
            "tier": rec["tier"],
            "role": rec["role"],
            "waveform_correlation": round(corr, 6),
            "correlation_8khz": round(corr8, 6),
            "peak_similarity_any_lag": round(peak_similarity(first, second), 6),
            "same_waveform": abs(corr8) >= 0.90,
            "western_rank": round(float(w_rank), 6),
            "type_a_rank": round(float(t_rank), 6),
            "action": action,
            "cross_waveform_matches": cross_match,
            "duplicate_blocked": is_dup,
        }
        file_rows.append(row)
        if rec["tier"] == "high_confidence_ge5":
            masks_ge5.append(mask)
            alts_ge5.append(second)

    # Negative control across all high-confidence pairs (mismatched recordings)
    controls = [
        timing_percentile(alt_p, m)
        for i, m in enumerate(masks_ge5)
        for j, alt_p in enumerate(alts_ge5)
        if i != j
    ]
    ctrl_pass = sum(r is not None and r >= CUTOFF for r in controls)

    summary = {}
    for label, sub in (
        ("all_88", file_rows),
        ("ge5_boxes", [r for r in file_rows if r["tier"] == "high_confidence_ge5"]),
        ("boxes_1_to_4", [r for r in file_rows if r["tier"] == "low_box_1_to_4"]),
    ):
        summary[label] = {
            "pairs": len(sub),
            "same_waveform": sum(r["same_waveform"] for r in sub),
            "different_waveform": sum(not r["same_waveform"] for r in sub),
            "western_pass_95pct": sum(r["western_rank"] >= CUTOFF for r in sub),
            "type_a_pass_95pct": sum(r["type_a_rank"] >= CUTOFF for r in sub),
            "actions": dict(Counter(r["action"] for r in sub)),
            "duplicate_blocked": sum(r["duplicate_blocked"] for r in sub),
            "roles": dict(Counter(r["role"] for r in sub)),
        }
    return {
        "cutoff": CUTOFF,
        "screened_four_minute_wg_files": len(index[0]),
        "cross_duplicate_clusters": cross_duplicates,
        "negative_control_ge5": {
            "passed": ctrl_pass,
            "total": len(controls),
            "rate": round(ctrl_pass / max(1, len(controls)), 5),
        },
        "summary": summary,
        "files": file_rows,
    }


def build_clean_manifests(audit, classes):
    """Build strictly site/session-disjoint clean_train, clean_cal, and clean_eval manifests."""
    rows, _ = load_inputs()
    splits = session_splits(rows)
    timing_meta = json.loads((MODELS / "acoustic_targeted/timing.json").read_text())["files"]
    pair_by_wg = {r["western"]: r for r in audit["files"]}

    # Track ALL protected evaluation site-dates from original test, reserved, additional
    protected_eval_sd = set()
    for r, sp in zip(rows, splits, strict=True):
        if sp == "test" and r["source"].startswith("Western"):
            protected_eval_sd.add(session_key(Path(r["path"]).name))
    for name, path in local_files().items():
        if path.parent.name in ("session_check", "external_test"):
            protected_eval_sd.add(session_key(name))

    # 1. Held-out paired evaluation cohort: ALL non-duplicate pairs strictly disjoint
    #    from train and validation sessions/timestamps!
    eval_roles = {
        "original_test_pair",
        "reserved_or_additional_pair",
        "eval_session_pair",
        "unseen_eval_pair",
    }
    heldout_pairs = [
        r for r in audit["files"] if r["role"] in eval_roles and not r["duplicate_blocked"]
    ]
    eval_pair_sd = {(r["site"], r["date"]) for r in heldout_pairs}
    protected_eval_sd |= eval_pair_sd

    paired_raw_rows, paired_aligned_rows = [], []
    for rec in heldout_pairs:
        wg_path = ROOT / rec["western_path"]
        w_rows = windows([wg_path], classes)
        for wr in w_rows:
            base = {
                **wr,
                "pair_tier": rec["tier"],
                "pair_role": rec["role"],
                "pair_action": rec["action"],
                "western_rank": rec["western_rank"],
                "type_a_rank": rec["type_a_rank"],
                "site": rec["site"],
                "date": rec["date"],
                "group": f"wg_{rec['site']}_{rec['date']}",
            }
            paired_raw_rows.append(base)
            aligned = dict(base)
            if rec["action"] == "replace":
                aligned["path"] = rec["type_a_path"]
                aligned["audio_source"] = "India Ecoacoustics Type A (paired)"
            else:
                aligned["audio_source"] = "Western Ghats (retained)"
            paired_aligned_rows.append(aligned)

    # 2. Clean alignment-verified training & calibration pool (ZERO misaligned 4-min files,
    #    ZERO overlap with ANY protected_eval_sd or heldout states!).
    clean_pool = []
    seen_ids = set()

    # 2a. Timing-passing original WG train + validation windows (19 5-min + passing 4-min)
    #     AND Type A replacements for paired train/val WG files (strictly non-duplicate).
    for r, sp in zip(rows, splits, strict=True):
        if sp not in ("train", "validation"):
            continue
        if r["source"].startswith("Western"):
            wg_name = Path(r["path"]).name
            sd = session_key(wg_name)
            if sd in protected_eval_sd:
                continue
            pair = pair_by_wg.get(wg_name)
            if pair and pair["duplicate_blocked"]:
                continue
            if pair and pair["action"] == "replace":
                entry = {
                    **r,
                    "path": pair["type_a_path"],
                    "clean_source": "wg_paired_type_a",
                    "clean_group": f"wg_{sd[0]}_{sd[1]}",
                    "orig_split": sp,
                }
            else:
                tinfo = timing_meta.get(wg_name)
                if tinfo is None or tinfo.get("alignment_percentile", 0.0) < CUTOFF:
                    continue
                entry = {
                    **r,
                    "clean_source": "wg_timing_verified",
                    "clean_group": f"wg_{sd[0]}_{sd[1]}",
                    "orig_split": sp,
                }
        elif r["source"] == "ESC-50" or r["source"].startswith("India"):
            # Clean non-WG original rows (ESC-50 noise/animals + India Type A Goa/TN in train/val)
            entry = {
                **r,
                "clean_source": f"orig_{r['source']}",
                "clean_group": session(r),
                "orig_split": sp,
            }
        else:
            continue
        if entry["id"] not in seen_ids:
            seen_ids.add(entry["id"])
            clean_pool.append(entry)

    # 2b. Uncollected overlap_train_session pairs that pass Type A timing (strictly non-eval!)
    for rec in audit["files"]:
        if rec["role"] != "overlap_train_session" or rec["duplicate_blocked"]:
            continue
        if rec["action"] == "unresolved":
            continue
        sd = (rec["site"], rec["date"])
        if sd in protected_eval_sd:
            continue
        wg_path = ROOT / rec["western_path"]
        for wr in windows([wg_path], classes):
            wid = f"cleanpair:{wr['id']}"
            if wid in seen_ids:
                continue
            seen_ids.add(wid)
            clean_pool.append(
                {
                    **wr,
                    "id": wid,
                    "split": "train",
                    "path": rec["type_a_path"]
                    if rec["action"] == "replace"
                    else rec["western_path"],
                    "clean_source": "wg_paired_extra_train",
                    "clean_group": f"wg_{sd[0]}_{sd[1]}",
                    "orig_split": "train",
                }
            )

    # 2c. Clean external India Type A training states (Karnataka + pre-2020 Tamil Nadu)
    exp_rows = [
        json.loads(line) for line in (EXPERIMENT / "manifest.jsonl").read_text().splitlines()
    ]
    for r in exp_rows:
        if r["split"] != "train" or r["source"] != "strong":
            continue
        if r["id"] in seen_ids:
            continue
        seen_ids.add(r["id"])
        clean_pool.append(
            {
                **r,
                "clean_source": "india_a_strong_train",
                "clean_group": r["group"],
                "orig_split": "train",
            }
        )

    # Partition clean_pool into strictly disjoint clean_train vs clean_cal by clean_group:
    # - Keep ALL orig_split == "validation" groups in clean_cal (so zero leakage with original
    #   trained heads!), PLUS hold out 30% of india_a_strong_train groups deterministically into
    #   clean_cal so clean_cal has rich, balanced, timing-verified known + unfamiliar + noise!
    val_groups = {r["clean_group"] for r in clean_pool if r["orig_split"] == "validation"}
    india_groups = sorted(
        {
            r["clean_group"]
            for r in clean_pool
            if r["clean_source"] == "india_a_strong_train" and r["clean_group"] not in val_groups
        }
    )
    # Deterministic every-3rd group from sorted India strong training sessions (~33%)
    cal_india_groups = {g for i, g in enumerate(india_groups) if i % 3 == 0}
    cal_groups = val_groups | cal_india_groups

    for r in clean_pool:
        r["clean_split"] = "clean_cal" if r["clean_group"] in cal_groups else "clean_train"

    # Verify ZERO group overlap between clean_train, clean_cal, and heldout_pairs!
    tr_g = {r["clean_group"] for r in clean_pool if r["clean_split"] == "clean_train"}
    ca_g = {r["clean_group"] for r in clean_pool if r["clean_split"] == "clean_cal"}
    ev_g = {r["group"] for r in paired_aligned_rows}
    if (tr_g & ca_g) or (tr_g & ev_g) or (ca_g & ev_g):
        raise ValueError("Group leakage detected across clean splits")

    return {
        "clean_pool": clean_pool,
        "paired_raw": paired_raw_rows,
        "paired_aligned": paired_aligned_rows,
        "split_counts": {
            "clean_train": dict(
                Counter(r["kind"] for r in clean_pool if r["clean_split"] == "clean_train")
            ),
            "clean_cal": dict(
                Counter(r["kind"] for r in clean_pool if r["clean_split"] == "clean_cal")
            ),
            "clean_train_groups": len(tr_g),
            "clean_cal_groups": len(ca_g),
            "paired_heldout_files": len(heldout_pairs),
            "paired_heldout_windows": dict(Counter(r["kind"] for r in paired_aligned_rows)),
            "paired_heldout_by_role": dict(Counter(r["role"] for r in heldout_pairs)),
            "paired_heldout_by_tier": dict(Counter(r["tier"] for r in heldout_pairs)),
            "paired_heldout_actions": dict(Counter(r["action"] for r in heldout_pairs)),
        },
    }


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, classes = load_inputs()
    pairs = load_verified_inventory()
    audit = run_exhaustive_timing(pairs, device)
    manifests = build_clean_manifests(audit, classes)

    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "scope": "Exhaustive zero-leakage Western Ghats <-> India Ecoacoustics Type A pairing and timing audit. Original benchmark untouched.",
        "audit": audit,
        "clean_splits": manifests["split_counts"],
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name in ("clean_pool", "paired_raw", "paired_aligned"):
        path = OUT / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r, allow_nan=False) for r in manifests[name]) + "\n")
    print("EXHAUSTIVE AUDIT SUMMARY:", json.dumps(audit["summary"], indent=2), flush=True)
    print("NEGATIVE CONTROL (ge5):", audit["negative_control_ge5"], flush=True)
    print("CLEAN SPLITS:", json.dumps(manifests["split_counts"], indent=2), flush=True)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
