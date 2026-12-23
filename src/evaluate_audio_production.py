"""Select the audio policy on validation, then replay fixed evaluation inputs."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import product

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .audio_expansion import EXPERIMENT
from .audio_production import SpeciesPolicy, apply_policy
from .audio_rank import digest, load_references, reference_votes
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files, windows
from .clean_pipeline import CLEAN_HYBRID_BN, clean_hybrid_decisions
from .config import DATA, MODELS, PRODUCTION_AUDIO
from .evaluate_acoustic import interval
from .evaluate_audio_review import verified_rows
from .evaluate_monotonic import encode_clips, encode_rows, recording_decision
from .evaluate_noise import background_rows
from .evaluate_warblr import recordings as warblr_recordings
from .train_calls import load_inputs, session, session_splits

OUT = DATA / "expansion/experiments/audio_production"
REPORT_DIR = MODELS / "audio_production"


def targets(rows, classes):
    return np.array([[name in r["labels"] for name in classes] for r in rows], dtype=bool)


def masks(y, kinds, scores, decisions):
    statuses = np.asarray(decisions)
    known, unknown, noise = (kinds == k for k in ("known", "unknown", "noise"))
    lead = scores.argmax(1)
    top = y[np.arange(len(y)), lead] & known
    named = (statuses == "known") & (scores.max(1) >= 0.025)
    unknown_alert = statuses == "unknown"
    mixed = unknown & y.any(1)
    review = np.argsort(-scores, axis=1, kind="stable")[:, :4]
    return {
        "known": known,
        "unknown": unknown,
        "noise": noise,
        "mixed": mixed,
        "known_top1": top,
        "correct_named": named & top,
        "wrong_named": named & ~top,
        "unknown_flagged": unknown & unknown_alert,
        "unknown_as_known": unknown & (statuses == "known"),
        "unknown_named": unknown & named,
        "mixed_retained": mixed & unknown_alert & np.take_along_axis(y, review, axis=1).any(1),
        "background_alert": noise & unknown_alert,
        "background_named": noise & named,
        "noise_rejected": noise & (statuses == "noise"),
    }


def metrics(y, kinds, scores, decisions):
    result = {key: int(value.sum()) for key, value in masks(y, kinds, scores, decisions).items()}
    result["decisions"] = dict(Counter(decisions))
    result["macro_f1_at_0_15"] = (
        float(
            f1_score(
                y[kinds == "known"],
                scores[kinds == "known"] >= 0.15,
                average="macro",
                zero_division=0,
            )
        )
        if result["known"]
        else None
    )
    return result


def select(rows, classes, ev, votes):
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Only validation rows may select the production policy")
    kinds = np.array([r["kind"] for r in rows])
    y = targets(rows, classes)
    baseline = metrics(y, kinds, ev["scores"], ev["base"])
    groups = np.array([session(r) for r in rows])
    partitions = [np.flatnonzero(groups == g) for g in np.unique(groups[kinds == "known"])]
    partitions = [ix[kinds[ix] == "known"] for ix in partitions]
    feasible = []
    for (w, gain), gate in product(
        product((0.0, 0.15, 0.35, 0.55, 0.8, 1.0), (0.0, 0.5, 1.0, 2.0)),
        [(None, None), *product((0.005, 0.02, 0.05, 0.10), (0.0, 1.0, 2.0, 4.0))],
    ):
        policy = SpeciesPolicy(w, gain, *gate)
        scores, outcomes = apply_policy(
            ev["scores"], ev["prior"], ev["context"], votes, ev["base"], policy
        )
        candidate = metrics(y, kinds, scores, outcomes)
        if any(
            candidate[k] < baseline[k]
            for k in (
                "known_top1",
                "correct_named",
                "mixed_retained",
                "unknown_flagged",
                "noise_rejected",
            )
        ) or any(
            candidate[k] > baseline[k]
            for k in ("wrong_named", "unknown_as_known", "background_alert", "background_named")
        ):
            continue
        paired = masks(y, kinds, scores, outcomes)
        group_correct = float(np.mean([paired["correct_named"][ix].mean() for ix in partitions]))
        feasible.append((policy, candidate, group_correct))
    policy, candidate, group_correct = max(
        feasible,
        key=lambda item: (
            item[1]["correct_named"],
            item[2],
            item[1]["known_top1"],
            -item[1]["unknown_as_known"],
            -item[1]["wrong_named"],
        ),
    )
    return policy, {
        "baseline": baseline,
        "guarded": candidate,
        "feasible": len(feasible),
        "equal_session_correct_accept_rate": group_correct,
    }


def compare(rows, classes, ev, bank, policy, noise_t=None):
    y = targets(rows, classes)
    kinds = np.array([r["kind"] for r in rows])
    groups = np.array([r.get("group") or session(r) for r in rows])
    scores, outcomes = apply_policy(
        ev["scores"],
        ev["prior"],
        ev["context"],
        reference_votes(ev["embedding"], *bank),
        ev["base"],
        policy,
    )
    ch_scores = ev["prior"]
    ch_outcomes = None
    if noise_t is not None:
        ch_raw = clean_hybrid_decisions(
            ev["prior"],
            ev["prior"],
            ev["context"],
            ev["base"],
            ev["noise"],
            noise_t,
            CLEAN_HYBRID_BN,
        )
        ch_outcomes = np.where(ev["silent"], "noise", np.asarray(ch_raw, dtype="U10")).tolist()
    before = masks(y, kinds, ev["scores"], ev["base"])
    after = masks(y, kinds, scores, outcomes)
    uncertainty = {}
    for key, group in (
        ("known_top1", "known"),
        ("correct_named", "known"),
        ("unknown_flagged", "unknown"),
        ("unknown_as_known", "unknown"),
    ):
        keep = before[group]
        if len(set(groups[keep])) >= 2:
            uncertainty[key] = interval(
                after[key][keep].astype(float) - before[key][keep], groups[keep]
            )
    res = {
        "baseline": metrics(y, kinds, ev["scores"], ev["base"]),
        "guarded": metrics(y, kinds, scores, outcomes),
        "paired_rate_change_95pct": uncertainty,
    }
    if ch_outcomes is not None:
        res["clean_hybrid"] = metrics(y, kinds, ch_scores, ch_outcomes)
        ch_after = masks(y, kinds, ch_scores, ch_outcomes)
        res["clean_hybrid_paired_rate_change_95pct"] = {
            key: interval(
                ch_after[key][before[group]].astype(float) - before[key][before[group]],
                groups[before[group]],
            )
            for key, group in (
                ("known_top1", "known"),
                ("correct_named", "known"),
                ("unknown_flagged", "unknown"),
                ("unknown_as_known", "unknown"),
            )
            if len(set(groups[before[group]])) >= 2
        }
    return (
        res,
        (ch_scores if PRODUCTION_AUDIO == "clean_hybrid" and ch_outcomes is not None else scores),
        (
            ch_outcomes
            if PRODUCTION_AUDIO == "clean_hybrid" and ch_outcomes is not None
            else outcomes
        ),
    )


def paired_application():
    from .evaluate import fusion_evaluation, robustness_evaluation
    from .inference import WildlifeModels

    result = {}
    for name, variant in (
        ("baseline", "baseline"),
        ("guarded", "guarded_birdnet"),
        ("clean_hybrid", "clean_hybrid"),
    ):
        model = WildlifeModels(variant)
        result[name] = {
            "fusion": fusion_evaluation(model, live_audio=True),
            "robustness": robustness_evaluation(model, live_audio=True),
        }
        print(
            name,
            result[name]["fusion"]["same_species_top1"],
            result[name]["fusion"]["conflict_abstention_rate"],
            result[name]["robustness"]["overlap_candidate_recall"],
            flush=True,
        )
    (REPORT_DIR / "application.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def background_summary(ev, scores, outcomes, groups):
    reports = {}
    for method, decisions, values in (
        ("baseline", ev["base"], ev["scores"]),
        ("guarded", outcomes, scores),
    ):
        windows = events = long_events = named = 0
        for members in groups.values():
            status = np.asarray(decisions)[members]
            flag = status == "unknown"
            change = np.diff(np.r_[False, flag, False].astype(int))
            runs = np.flatnonzero(change == -1) - np.flatnonzero(change == 1)
            windows += int(flag.sum())
            events += len(runs)
            long_events += int((runs >= 3).sum())
            named += int(((status == "known") & (values[members].max(1) >= 0.025)).sum())
        hours = sum(map(len, groups.values())) * 4 / 3600
        reports[method] = {
            "alert_windows": windows,
            "alert_events": events,
            "long_events": long_events,
            "events_per_hour": events / hours,
            "hours": hours,
            "named_windows": named,
        }
    return reports


def checkpoints():
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = BirdnetEncoder(device, bundle["classes"], BIRDNET_ALIASES, separate_human=True)
    if not encoder.matched.all() or bundle.get("aliases") or not bundle.get("use_global_context"):
        raise ValueError("Expected an original checkpoint with the complete mapped vocabulary")
    bank = load_references(bundle["classes"], encoder.model_path)
    return bundle, encoder, bank


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--select-only", action="store_true")
    args.add_argument("--application-only", action="store_true")
    args = args.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if args.application_only:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        paired_application()
        return
    rows, classes = load_inputs()
    roles = session_splits(rows)
    bundle, encoder, bank = checkpoints()
    if bundle["classes"] != classes:
        raise ValueError("Checkpoint and index vocabularies differ")
    validation = [rows[i] for i in np.flatnonzero(roles == "validation")]
    val = encode_rows(validation, encoder, bundle)
    policy, stats = select(validation, classes, val, reference_votes(val["embedding"], *bank))
    OUT.mkdir(parents=True, exist_ok=True)
    selection = {"policy": policy._asdict(), **stats}
    (OUT / "validation.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    print("Validation", policy, stats, flush=True)
    if args.select_only:
        return

    # Import the frozen policy only after selection. Held-out rows cannot influence it.
    from .audio_production import POLICY

    if policy != POLICY:
        raise ValueError(f"Validation selected {policy}, not the frozen production policy {POLICY}")
    report = {
        "selection": selection,
        "fingerprints": {
            "head": digest(MODELS / "birdnet_transfer.joblib"),
            "encoder": digest(encoder.model_path),
            "references": digest(MODELS / "audio_rank/references.npz"),
        },
    }
    extra = [json.loads(line) for line in (EXPERIMENT / "manifest.jsonl").read_text().splitlines()]
    paths, _, _ = checked_files()
    original = [rows[i] for i in np.flatnonzero(roles == "test")]
    cohorts = {
        "original": original,
        "reserved_western_ghats": windows(paths, classes),
        "timed_india": [r for r in extra if r["split"] == "holdout" and r["source"] == "strong"],
        "verified_unfamiliar": verified_rows(classes, paths),
    }
    noise_t = bundle["calibration"]["noise_threshold"]
    for name, cohort in cohorts.items():
        evidence = encode_rows(cohort, encoder, bundle)
        measurement, scores, decisions = compare(cohort, classes, evidence, bank, policy, noise_t)
        report[name] = measurement
        print(name, measurement, flush=True)
        if name == "original":
            with np.load(MODELS / "birdnet_test.npz", allow_pickle=False) as cached:
                metadata = [
                    json.loads(line)
                    for line in (DATA / "processed/audio_index.jsonl").read_text().splitlines()
                ]
                index = {r["id"]: i for i, r in enumerate(cohort)}
                cached_order = [index[metadata[i]["id"]] for i in cached["indices"]]
                np.savez_compressed(
                    OUT / "original_scores.npz",
                    probabilities=scores[cached_order],
                    outcomes=np.asarray(decisions)[cached_order],
                    indices=cached["indices"],
                    novelty=evidence["novelty"][cached_order],
                    noise=evidence["noise"][cached_order],
                    embeddings=evidence["embedding"][cached_order],
                )
    # The separate source experiment is optional on a fresh installation.
    paired_dir = DATA / "expansion/experiments/ghats_repair"
    if (paired_dir / "alignment.json").is_file():
        from experiments.ghats_repair.repair import checked_inventory, overlay

        pairs = checked_inventory()
        sample = windows(list(pairs), classes)
        ranks = json.loads((paired_dir / "alignment.json").read_text())["files"]
        alternate, changes = overlay(sample, pairs, {r["western"]: r for r in ranks})
        report["paired_recordings"] = {
            "proposed_substitutions": len(changes),
            "original_audio": compare(
                sample, classes, encode_rows(sample, encoder, bundle), bank, policy, noise_t
            )[0],
            "diagnostic_substitutions": compare(
                alternate, classes, encode_rows(alternate, encoder, bundle), bank, policy, noise_t
            )[0],
        }
    dem = list(background_rows())
    evidence = encode_rows(dem, encoder, bundle)
    scores, outcomes = apply_policy(
        evidence["scores"],
        evidence["prior"],
        evidence["context"],
        reference_votes(evidence["embedding"], *bank),
        evidence["base"],
        policy,
    )
    for setting in ("indoor", "outdoor"):
        by_path = defaultdict(list)
        for i, row in enumerate(dem):
            if row["kind"] == setting:
                by_path[row["path"]].append(i)
        report["demand_" + setting] = background_summary(evidence, scores, outcomes, by_path)
    clips, records = [], {}
    for i, (label, audio) in enumerate(warblr_recordings()):
        start = len(clips)
        for left in range(0, len(audio), 128000):
            part = audio[left : left + 128000]
            clips.append(np.pad(part, (0, 128000 - len(part))))
        records[i] = label, slice(start, len(clips))
    ev = encode_clips(clips, encoder, bundle)
    _, decision = apply_policy(
        ev["scores"],
        ev["prior"],
        ev["context"],
        reference_votes(ev["embedding"], *bank),
        ev["base"],
        policy,
    )
    report["warblr"] = {
        label: {
            arm: dict(
                Counter(
                    recording_decision(out[ix]) for mark, ix in records.values() if label == mark
                )
            )
            for arm, out in (("baseline", ev["base"]), ("guarded", decision))
        }
        for label in ("absence", "presence")
    }
    print(
        "Background checks",
        {k: v for k, v in report.items() if k.startswith(("demand", "warblr"))},
        flush=True,
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
