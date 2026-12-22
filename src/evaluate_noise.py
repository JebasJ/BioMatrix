"""Select wildlife recovery on validation, then replay frozen policies offline."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import product

import joblib
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from scripts.collect_backgrounds import INDOOR, OUTDOOR
from scripts.collect_backgrounds import OUT as DEMAND

from .acoustic import legacy_inputs, score_windows, window_batches
from .audio_review import NOISE_REVIEW, NoisePolicy, recover_unknowns, wildlife_evidence
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .check_audio_sessions import checked_files
from .config import MODELS, ROOT, WINDOW_SECONDS
from .evaluate_acoustic import interval
from .evaluate_audio_review import OUT, verified_rows
from .features import audio_quality
from .train_calls import load_inputs, session, session_splits


class AuditEncoder(BirdnetEncoder):
    """Trace the source of a flag without adding species to the prediction vocabulary."""

    def context_scores(self, scores):
        context = super().context_scores(scores)
        winner = scores[:, self.outside_indices].argmax(axis=1)
        return np.column_stack([context, winner.astype(context.dtype)])


@dataclass
class Trial:
    rows: list
    status: np.ndarray
    novelty: np.ndarray
    noise: np.ndarray
    evidence: tuple
    human_wins: np.ndarray
    silent: np.ndarray
    outside_species: np.ndarray | None = None

    @property
    def kinds(self):
        return np.array([r["kind"] for r in self.rows])

    def apply(self, calibration, policy=NOISE_REVIEW):
        new = recover_unknowns(self.status, self.novelty, calibration, self.evidence, policy)
        return np.where(self.silent, "noise", new)


def replay(rows, encoder, bundle):
    """One forward pass for both arms. Reconstruct the original context before scoring."""
    batches, order, quality = [], [], []
    for ids, clips in window_batches(rows):
        order.extend(ids)
        batches.append(encoder.encode(clips, 32000, return_context=True))
        reduced = resample_poly(np.stack(clips), 1, 2, axis=1)
        quality.extend(map(audio_quality, reduced))
    if not rows or sorted(order) != list(range(len(rows))):
        raise ValueError("Missing or repeated windows")
    index = np.argsort(order)
    p, x, c = [np.concatenate(values)[index] for values in zip(*batches)]
    winners = np.array([encoder.outside_species[i] for i in c[:, 4].astype(int)])
    evidence = wildlife_evidence(p, c[:, :4])
    prior, context = legacy_inputs(p, c[:, :2], encoder.exact_matched)
    _, noise, novelty, status = score_windows(bundle, prior, x, context, encoder.exact_matched)
    return Trial(
        rows,
        np.asarray(status),
        novelty,
        noise,
        evidence,
        c[:, 3] > c[:, 2],
        np.asarray(quality)[index] < 0.025,
        winners,
    )


def select_policy(trial, calibration):
    """Maximize real recoveries subject to zero additional noise or known flags."""
    if not trial.rows or any(r["split"] != "validation" for r in trial.rows):
        raise ValueError("Validation only")
    kinds = trial.kinds
    if set(kinds) != {"unknown", "known", "noise"}:
        raise ValueError("Incomplete validation references")
    options = []
    for score, gap in product(
        (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7),
        (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    ):
        policy = NoisePolicy(score, gap)
        change = (trial.status == "noise") & (trial.apply(calibration, policy) == "unknown")
        if not change[kinds != "unknown"].any():
            options.append((int(change.sum()), policy))
    if not options or max(options)[0] == 0:
        raise ValueError("No safe recoveries on validation")
    return max(options)[1], len(options)


def paired_change(before, after, groups):
    """Resample whole sessions and give each session one vote in a sensitivity check."""
    delta = after.astype(int) - before.astype(int)
    keys, ids = np.unique(groups, return_inverse=True)
    sums = np.bincount(ids, weights=delta)
    return {
        "groups": len(keys),
        "improved_groups": int((sums > 0).sum()),
        "mean_group_gain": float(np.mean(sums / np.bincount(ids))),
        "window_gain_95pct": interval(delta, groups),
    }


def report(trial, calibration):
    before = np.where(trial.silent, "noise", trial.status)
    after = trial.apply(calibration)
    kinds = trial.kinds
    groups = np.array([r.get("group") or session(r) for r in trial.rows])
    change = after != before
    if np.any(change & ((before != "noise") | (after != "unknown"))):
        raise ValueError("Unexpected change to a non-noise outcome")
    result = {
        "windows": len(before),
        "groups": len(np.unique(groups)),
        "silent": int(trial.silent.sum()),
        "added_reviews": int(change.sum()),
        "by_kind": {},
    }
    for kind in sorted(set(kinds.tolist())):
        mask = kinds == kind
        rejected = mask & (trial.status == "noise")
        result["by_kind"][kind] = {
            "count": int(mask.sum()),
            "default": dict(Counter(before[mask].tolist())),
            "noise_review": dict(Counter(after[mask].tolist())),
            "rejected_by_classifier": int(rejected.sum()),
            "human_above_outside_animals_on_rejected": int((rejected & trial.human_wins).sum()),
            "additional_flags": int(change[mask].sum()),
        }
        if kind == "unknown":
            result["recall_change"] = paired_change(
                before[mask] == "unknown", after[mask] == "unknown", groups[mask]
            )
        if kind == "noise":
            result["noise_f1"] = [float(f1_score(mask, x == "noise")) for x in (before, after)]
        if trial.outside_species is not None:
            result["by_kind"][kind]["flag_sources"] = dict(
                Counter(trial.outside_species[change & mask].tolist()).most_common(5)
            )
    sources = np.array([r["source"] for r in trial.rows])
    if "unknown" in kinds:
        result["unknown_by_source"] = {}
        for source in np.unique(sources[kinds == "unknown"]).tolist():
            subset = (sources == source) & (kinds == "unknown")
            result["unknown_by_source"][source] = {
                "n": int(subset.sum()),
                "rejected": int((subset & (before == "noise")).sum()),
                "recovered": int(change[subset].sum()),
            }
    if set(kinds) == {"indoor", "outdoor"}:
        result["per_scene"] = {}
        for scene in sorted(set(groups.tolist())):
            mask = (groups == scene) & change
            result["per_scene"][scene] = {
                "additional_flags": int(mask.sum()),
                "flag_sources": dict(Counter(trial.outside_species[mask].tolist()).most_common(3)),
            }
    if set(kinds) == {"unknown"}:
        if trial.outside_species is not None:
            result["recovered_species_matches"] = sum(
                trial.outside_species[i] in trial.rows[i]["labels"] for i in np.flatnonzero(change)
            )
        result["per_group"] = {}
        for i, group in enumerate(sorted(set(groups))):
            subset = groups == group
            result["per_group"][str(i)] = {
                "n": int(subset.sum()),
                "noise": int((subset & (before == "noise")).sum()),
                "recovered": int(change[subset].sum()),
            }
        even = np.array([r["offset"] % WINDOW_SECONDS == 0 for r in trial.rows])
        result["nonoverlap"] = {
            "n": int(even.sum()),
            "recovered": int(change[even].sum()),
            "default_unknown": int((before[even] == "unknown").sum()),
            "policy_unknown": int((after[even] == "unknown").sum()),
        }
    return result


def background_rows(directory=DEMAND):
    inventory = json.loads((directory / "inventory.json").read_text())["recordings"]
    if [r["scene"] for r in inventory] != list(INDOOR + OUTDOOR):
        raise ValueError("Changed DEMAND scene selection")
    if len({r["sha256"] for r in inventory}) != len(inventory):
        raise ValueError("Repeated DEMAND recording")
    for row in inventory:
        scene = row["scene"]
        path = directory / f"{scene}.wav"
        info = sf.info(str(path))
        if (
            hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
            or info.frames != row["frames"]
            or info.samplerate != 16000
            or info.channels != 1
        ):
            raise ValueError("DEMAND recording changed")
        for frame in range(
            0, info.frames - int(WINDOW_SECONDS * 16000) + 1, int(WINDOW_SECONDS * 16000)
        ):
            yield {
                "source": "DEMAND",
                "kind": "indoor" if scene in INDOOR else "outdoor",
                "group": scene,
                "offset": frame / 16000,
                "path": str(path.relative_to(ROOT)),
                "split": "test",
            }


def validation_controls(trial):
    """How many true calls could a noise threshold alone recover with no new false alarms?"""
    rejected = (trial.status == "noise") & ~trial.silent
    negative = rejected & (trial.kinds == "noise")
    target = rejected & (trial.kinds == "unknown")
    if not negative.any():
        raise ValueError("No rejected noise controls")
    boundary = float(trial.noise[negative].min())
    return {
        "noise_threshold": boundary,
        "threshold_only_recovered": int((target & (trial.noise < boundary)).sum()),
    }


def main():
    torch.set_num_threads(4)
    rows, classes = load_inputs()
    session_splits(rows)
    path = MODELS / "birdnet_transfer.joblib"
    bundle = joblib.load(path)
    if bundle["classes"] != classes or bundle.get("aliases"):
        raise ValueError("Expected original production vocabulary")
    calibration = bundle["calibration"]
    encoder = AuditEncoder(
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        classes,
        BIRDNET_ALIASES,
        separate_human=True,
    )
    if not encoder.matched.all():
        raise ValueError("Incomplete mapped vocabulary")
    val = replay([r for r in rows if r["split"] == "validation"], encoder, bundle)
    best, feasible = select_policy(val, calibration)
    if best != NOISE_REVIEW:
        raise ValueError(f"Validation policy changed to {best}. Stopping before test.")
    results = {
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "policy": best._asdict(),
        "feasible": feasible,
        "selection": "validation only",
        "validation_controls": validation_controls(val),
        "validation": report(val, calibration),
    }
    print(
        "Frozen",
        best,
        "feasible",
        feasible,
        "validation",
        results["validation"]["added_reviews"],
        flush=True,
    )

    def evaluate(key, rows):
        trial = replay(rows, encoder, bundle)
        results[key] = report(trial, calibration)
        print(key, results[key]["by_kind"], flush=True)

    evaluate("test", [r for r in rows if r["split"] == "test"])
    evaluate("backgrounds", list(background_rows()))
    paths, _, _ = checked_files()
    evaluate("verified", verified_rows(classes, paths))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "noise.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
