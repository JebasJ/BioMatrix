"""Rebuild the focal reference bank and replay the frozen ranking on local recordings."""

import argparse
import hashlib
import json
from collections import defaultdict

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audio_expansion import EXPERIMENT
from .audio_integrity import audit, quarantine
from .audio_rank import (
    OUT,
    RADIUS,
    TEMPERATURE,
    digest,
    neighborhood,
    rank_scores,
    reference_votes,
    rerank_known,
)
from .audio_transfer import Samples, inputs, training_features
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files, windows
from .config import MODELS, ROOT
from .evaluate_acoustic import interval
from .evaluate_audio_review import evidence
from .evaluate_call_views import hits, known
from .features import decode_audio
from .perch import datasets
from .train_acoustic import species_summary
from .train_calls import session, session_splits
from .train_screened import fit_ridge_classifier
from .validate_targeted import site, site_folds

HEAD = MODELS / "birdnet_screened" / "birdnet_transfer.joblib"
RATE = 32000
STEP = 4


def training_pools(external):
    roles = [r["split"] for r in external.rows]
    train = external.subset([i for i, role in enumerate(roles) if role == "train"])
    for key in ("group", "recording", "path"):
        held = {r[key] for r in external.rows if r["split"] != "train"}
        if any(r[key] in held for r in train.rows):
            raise ValueError(f"External training overlap by {key}")
    return training_features(train)


def build_bank(classes, extra, encoder):
    x, y = extra["focal"]
    if not y.any(0).all() or len(classes) != y.shape[1]:
        raise ValueError("Incomplete focal reference coverage")
    meta = {"encoder_sha256": digest(encoder.model_path)}
    if HEAD.is_file():
        meta["head_sha256"] = digest(HEAD)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "references.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, classes=classes, embeddings=x, targets=y, **meta)
    tmp.replace(path)
    return {**meta, "reference_recordings": len(x), "classes": classes}


def stream_indices(rows):
    """Enumerate the full audio grid before selecting targets. Keep stride phases separate."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["offset"] < 0 or r["offset"] % 2:
            raise ValueError("Expected a two-second evaluation grid")
        groups[r["path"], int(r["offset"] % STEP)].append(i)
    return groups


def recording_grid(path, encoder, cache, weights):
    """Cache both stride phases together, keyed by audio bytes, encoder and grid version."""
    if cache is not None:
        key = hashlib.sha256(
            f"mono32k-v1:{STEP}:{weights}:{digest(ROOT / path)}".encode()
        ).hexdigest()
        entry = cache / f"{key}.npz"
        if entry.is_file():
            with np.load(entry, allow_pickle=False) as data:
                return data["prior"], data["features"], data["outside"]
    wave = decode_audio(ROOT / path, sample_rate_target=RATE, local_only=True)
    hop = STEP * RATE // 2
    padded = np.pad(wave, (0, hop + (-len(wave) % hop)))
    clips = np.lib.stride_tricks.sliding_window_view(padded, 2 * hop)[::hop]
    parts = [
        encoder.encode(clips[j : j + 12], RATE, return_context=True)
        for j in range(0, len(clips), 12)
    ]
    prior, features, outside = map(np.concatenate, zip(*parts))
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = entry.with_suffix(".tmp.npz")
        np.savez(tmp, prior=prior, features=features, outside=outside)
        tmp.replace(entry)
    return prior, features, outside


def dense_streams(rows, encoder, bank, *, weights=None):
    """Decode one file at a time. Only paths and offsets reach the encoder."""
    groups = stream_indices(rows)
    files = dict.fromkeys(row["path"] for row in rows)
    x = np.empty((len(rows), bank[0].shape[1]), np.float32)
    p = np.empty((len(rows), bank[1].shape[1]), np.float32)
    context = np.empty((len(rows), 2), np.float32)
    support = np.empty_like(p)
    for path in files:
        grid = recording_grid(path, encoder, OUT / "grid" if weights else None, weights)
        for phase in (0, 2):
            ids = groups.get((path, phase))
            if not ids:
                continue
            prior, features, outside = (a[phase // 2 :: 2] for a in grid)
            positions = [int(rows[i]["offset"] // STEP) for i in ids]
            if max(positions) >= len(prior):
                raise ValueError("Target starts after the recording ends")
            votes = reference_votes(features, *bank)
            support[ids] = neighborhood(votes)[positions]
            p[ids], x[ids], context[ids] = prior[positions], features[positions], outside[positions]
    return x, p, context, support


def site_check(train, pools, support):
    """Only the ridge classifier needs refitting. Focal clips come from independent sources."""
    sites = np.array([site(row) for row in train.rows])
    mask = np.char.startswith(sites, "ghats:")
    if any(r["split"] != "train" for r in train.rows):
        raise ValueError("Non-training row passed to site evaluation")
    ridge = np.zeros_like(train.prior)
    seen = np.zeros(len(train.rows), int)
    for fit, held in site_folds(sites, mask):
        if np.intersect1d(sites[fit], sites[held]).size:
            raise ValueError("Overlapping sites")
        model = fit_ridge_classifier(train.x[fit], train.y[fit], list(pools.values()))
        ridge[held] = model.predict_proba(train.x[held])
        seen[held] += 1
    if not np.array_equal(mask.astype(int), seen):
        raise ValueError("Missing or repeated site predictions")
    prior = train.prior[mask]
    reference = 0.65 * prior + 0.35 * ridge[mask]
    candidate = rank_scores(prior, ridge[mask], support)
    y, groups = train.y[mask], sites[mask]
    delta = hits(y, candidate).astype(int) - hits(y, reference)
    changes = np.array([delta[groups == group].sum() for group in np.unique(groups)])
    return {
        "windows": len(delta),
        "sites": len(changes),
        "screened": int(hits(y, reference).sum()),
        "reference_context": int(hits(y, candidate).sum()),
        "mean_site_delta": float(np.mean([delta[groups == g].mean() for g in np.unique(groups)])),
        "improved": int((changes > 0).sum()),
        "regressed": int((changes < 0).sum()),
        "largest_site_gain": int(changes.max()),
        "delta_95pct": interval(delta, groups),
    }


def compare(samples, support, production, screened, bank):
    p, _, _, outcomes = evidence(samples, production)
    known_windows = np.array([r["kind"] == "known" for r in samples.rows])
    unfamiliar = np.array([r["kind"] == "unknown" for r in samples.rows])
    accepted = np.asarray(outcomes) == "known"
    groups = np.array([r["group"] if "group" in r else session(r) for r in samples.rows])[
        known_windows
    ]
    y = samples.y[known_windows]
    ridge = screened["classifier"].predict_proba(samples.x)
    raw = rank_scores(samples.prior, ridge, support)
    single = rank_scores(samples.prior, ridge, reference_votes(samples.x, *bank))
    scores = {
        "default": p,
        "screened_rank": 0.65 * samples.prior + 0.35 * ridge,
        "ungated_context": raw,
        "clip": rerank_known(p, single, outcomes),
        "reference_rank": rerank_known(p, raw, outcomes),
    }
    report = {
        "known": len(y),
        "groups": len(set(groups)),
        "accepted_known_windows": int(accepted[known_windows].sum()),
        "unfamiliar": int(unfamiliar.sum()),
        "unfamiliar_accepted": int(accepted[unfamiliar].sum()),
        "unfamiliar_flagged": int((np.asarray(outcomes)[unfamiliar] == "unknown").sum()),
    }
    threshold = production["calibration"]["species_threshold"]
    for name, values in scores.items():
        if name in ("reference_rank", "clip") and not np.array_equal(
            values[~accepted], p[~accepted]
        ):
            raise ValueError("Changed a rejected ranking")
        ranked = values[known_windows]
        correct = hits(y, ranked)
        delta = correct.astype(int) - hits(y, p[known_windows])
        top3 = np.argsort(-ranked, axis=1)[:, :3]
        arm = {
            "top1": int(correct.sum()),
            "top3": int(np.take_along_axis(y, top3, axis=1).any(axis=1).sum()),
            "mean_group_top1": float(
                np.mean([correct[groups == g].mean() for g in np.unique(groups)])
            ),
            "delta_vs_default_95pct": interval(delta, groups),
            "correct_with_default_gate": int(correct[accepted[known_windows]].sum()),
        }
        if name in ("default", "clip", "reference_rank"):
            arm["macro_f1"] = species_summary(ranked, y, groups, threshold)["macro_f1"]
        report[name] = arm
    return report


def focal_check():
    """Compare the live classifiers once per complete independent recording."""
    from .check_focal_calls import AUDIO, recordings, summarize
    from .inference import WildlifeModels

    records = recordings()
    models = {arm: WildlifeModels(arm) for arm in ("baseline", "reference_rank")}
    predictions = {arm: [] for arm in models}
    for record in records:
        wave = decode_audio(AUDIO / record["id"], sample_rate_target=RATE, local_only=True)
        results = {arm: model.analyze_audio(wave) for arm, model in models.items()}
        before, after = results["baseline"], results["reference_rank"]
        if before.classification != after.classification:
            raise ValueError("Reranking changed recording acceptance")
        for a, b in zip(before.segments, after.segments, strict=True):
            if a.classification != b.classification or (a.classification != "known" and a != b):
                raise ValueError("Reranking changed a decision or rejected segment")
        for name, result in results.items():
            names = [c.species for c in result.candidates[:3]]
            predictions[name].append(
                {
                    "first": names[0] if names else "",
                    "top3": names,
                    "decision": result.classification,
                }
            )
    return {
        name: summarize(records, values, predictions["baseline"])
        for name, values in predictions.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--focal", action="store_true", help="Also check the independent focal recordings"
    )
    parser.add_argument(
        "--bank-only", action="store_true", help="Build the reference bank from training features"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if args.bank_only:
        from .train_calls import load_inputs

        _, classes = load_inputs()
        external_rows = [
            json.loads(line) for line in (EXPERIMENT / "manifest.jsonl").read_text().splitlines()
        ]
        external = inputs(external_rows, classes, EXPERIMENT / "features.npz")
        encoder = BirdnetEncoder("cpu", classes, BIRDNET_ALIASES)
        if not encoder.matched.all():
            raise ValueError("Incomplete BirdNET mapping")
        print(build_bank(classes, training_pools(external), encoder), flush=True)
        return
    classes, parts = datasets()
    rows = parts["original"]
    split = session_splits(rows)
    blocked, _ = audit(rows, split, parts["additional"])
    split = quarantine(rows, split, blocked)
    original = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz")
    external = inputs(parts["expansion"], classes, EXPERIMENT / "features.npz")
    pools = training_pools(external)
    production = joblib.load(MODELS / "birdnet_transfer.joblib")
    screened = joblib.load(HEAD)
    if (
        production["classes"] != classes
        or production.get("aliases")
        or screened["classes"] != classes
        or screened.get("aliases") != BIRDNET_ALIASES
        or screened.get("selected_candidate") != "ridge_expanded"
    ):
        raise ValueError("Unexpected BirdNET heads")
    encoder = BirdnetEncoder(
        "cuda" if torch.cuda.is_available() else "cpu", classes, BIRDNET_ALIASES
    )
    if not encoder.matched.all():
        raise ValueError("Incomplete BirdNET mapping")
    bank = pools["focal"]
    report = build_bank(classes, pools, encoder)
    report.update(
        temperature=TEMPERATURE,
        radius_seconds=RADIUS * STEP,
        default_sha256=digest(MODELS / "birdnet_transfer.joblib"),
    )
    train = known(original.subset(np.flatnonzero(split == "train")))
    train_rows = [r for r in train.rows if r["source"].startswith("Western Ghats")]
    support = dense_streams(train_rows, encoder, bank, weights=report["encoder_sha256"])[-1]
    report["site_cv"] = site_check(train, pools, support)
    print("Site CV before gating", report["site_cv"], flush=True)

    def evaluate(key, cohort, cached=None):
        # Use all biological windows, including mixed and unfamiliar calls. Keep the
        # original saved target features where available for exact historical comparisons.
        ix = [i for i, r in enumerate(cohort) if r["kind"] in ("known", "unknown")]
        selected = [cohort[i] for i in ix]
        x, p, context, support = dense_streams(
            selected, encoder, bank, weights=report["encoder_sha256"]
        )
        if cached is None:
            y = np.array([[c in row["labels"] for c in classes] for row in selected])
            samples = Samples(selected, x, p, context, y)
        else:
            samples = cached.subset(ix)
            if [r["id"] for r in samples.rows] != [r["id"] for r in selected]:
                raise ValueError("Misaligned target windows")
            norm = np.linalg.norm(x, axis=1) * np.linalg.norm(samples.x, axis=1)
            if not (np.sum(x * samples.x, axis=1) >= 0.99 * norm).all():
                raise ValueError("Cached target embeddings differ from source audio")
        result = compare(samples, support, production, screened, bank)
        report[key] = result
        print(
            key,
            {arm: result[arm]["top1"] for arm in ("default", "clip", "reference_rank")},
            flush=True,
        )

    for name in ("validation", "test"):
        sample = original.subset(np.flatnonzero(split == name))
        evaluate(name, sample.rows, sample)
    additional = inputs(parts["additional"], classes, EXPERIMENT / "additional.npz")
    evaluate("additional", additional.rows, additional)
    paths, _, _ = checked_files()
    evaluate("reserved", windows(paths, classes))
    timed = external.subset(
        [
            i
            for i, r in enumerate(external.rows)
            if r["source"] == "strong" and r["split"] == "holdout"
        ]
    )
    evaluate("timed", timed.rows, timed)
    if args.focal:
        report["focal"] = focal_check()
        print("Focal", report["focal"], flush=True)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1), torch.jit.optimized_execution(False):
        main()
