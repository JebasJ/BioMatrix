"""Compare two audio releases at identical Western Ghats annotations without fitting models."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from scripts.collect_paired_audio import GHATS, OUT, local_files, selection, western_paths

from .acoustic import score_windows
from .audio_integrity import CONFIRM, SCREEN, scan
from .audit_timing import (
    CUTOFF,
    RATE,
    annotation_boxes,
    annotation_mask,
    timing_percentile,
    waveform_peaks,
)
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .call_views import encoder_digest
from .check_audio_sessions import windows
from .config import MODELS, ROOT
from .evaluate_acoustic import interval
from .evaluate_audio_review import encode, evidence
from .features import decode_audio
from .train_acoustic import species_summary
from .train_calls import load_inputs, session

REPORT = MODELS / "audio_review/paired_audio.json"
DURATION = 240


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_pairs(unseen):
    """Check plans, annotations, and the bytes of both releases before scoring."""
    prefix = "unseen_" if unseen else ""
    plan = selection(unseen)
    if plan != json.loads((OUT / f"{prefix}plan.json").read_text()):
        raise ValueError("Published annotations or local selection changed")
    inventory = json.loads((OUT / f"{prefix}inventory.json").read_text())
    if inventory.keys() != plan.keys():
        raise ValueError("Incomplete pairing inventory")
    paths = western_paths(plan, unseen)
    pairs = {}
    for name, item in sorted(plan.items()):
        stored = inventory[name]
        if any(stored[k] != v for k, v in item.items()) or item["split"] != "audit_only":
            raise ValueError("Pairing metadata changed")
        western = paths[item["western_ghats"]]
        india = OUT / name
        for path, rate, key in [(western, RATE, "western_sha256"), (india, 48000, "sha256")]:
            info = sf.info(path)
            if (info.samplerate, info.channels, info.frames) != (rate, 1, rate * DURATION):
                raise ValueError(f"Unexpected audio format for {path.name}")
            if sha256(path) != stored[key]:
                raise ValueError(f"Changed paired audio for {path.name}")
        pairs[western] = india
    return pairs


def paired_rows(rows, pairs):
    """Change only the audio path. Never regenerate windows or labels from the other release."""
    changed = []
    for row in rows:
        if row["split"] != "test":
            raise ValueError("Only diagnostic windows are permitted")
        path = pairs[ROOT / row["path"]]
        changed.append(dict(row, path=str(path.relative_to(ROOT))))
    return changed


def waveform_correlation(first, second):
    if first.shape != second.shape or first.ndim != 1 or not len(first):
        raise ValueError("Expected aligned, nonempty mono signals")
    if (
        not np.isfinite(first).all()
        or not np.isfinite(second).all()
        or min(first.std(), second.std()) <= 0
    ):
        raise ValueError("Invalid or constant signal")
    return float(np.corrcoef(first, second)[0, 1])


def peak_similarity(first, second):
    """Maximum normalized time-frequency correlation over all circular lags."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("Expected matching time-frequency grids")
    x = first - first.mean(axis=1, keepdims=True)
    y = second - second.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Degenerate spectrogram")
    values = np.fft.irfft((np.fft.rfft(x) * np.fft.rfft(y).conj()).sum(axis=0), n=x.shape[1])
    return float(np.clip(values.max() / norm, -1, 1))


def waveform_index(paths):
    """Compare common low frequencies to avoid matching differences in resampling filters."""
    index = {}
    for path in sorted(paths):
        with sf.SoundFile(path) as audio:
            if (audio.samplerate, len(audio), audio.channels) == (RATE, RATE * DURATION, 1):
                blocks = []
                for start in np.linspace(0, len(audio) - 4096, 6, dtype=int):
                    audio.seek(start)
                    blocks.append(audio.read(4096))
                index[path] = signature(blocks)
    return list(index), np.stack(list(index.values()))


def signature(blocks):
    vector = resample_poly(np.asarray(blocks, dtype=float), 1, 4, axis=1).ravel()
    vector -= vector.mean()
    return vector / max(np.linalg.norm(vector), 1e-12)


def read(path):
    return decode_audio(path, sample_rate_target=RATE, local_only=True)


def matching_audio(y, index):
    paths, matrix = index
    offsets = np.linspace(0, len(y) - 4096, 6, dtype=int)
    vector = signature([y[start : start + 4096] for start in offsets])
    candidates = np.flatnonzero(np.abs(matrix @ vector) >= SCREEN)
    low = resample_poly(y, 1, 4)
    return [
        paths[i].name
        for i in candidates
        if abs(waveform_correlation(resample_poly(read(paths[i]), 1, 4), low)) >= CONFIRM
    ]


def timing(pairs, boxes, index, device):
    """Use every valid Western Ghats box on each waveform. Rotate files for a negative control."""
    results = []
    masks, alternative = [], []
    for path, other in pairs.items():
        x, y = read(path), read(other)
        corr = waveform_correlation(x, y)
        first, seconds = waveform_peaks(x, device)
        second, _ = waveform_peaks(y, device)
        mask = annotation_mask(boxes[path.name], seconds)
        ranks = [timing_percentile(peaks, mask) for peaks in (first, second)]
        if None in ranks:
            raise ValueError(f"Unscorable annotation pattern for {path.name}")
        results.append(
            {
                "western": path.name,
                "type_a": other.name,
                "waveform_correlation": corr,
                "correlation_8khz": waveform_correlation(
                    resample_poly(x, 1, 4), resample_poly(y, 1, 4)
                ),
                "peak_similarity_any_lag": peak_similarity(first, second),
                "type_a_matches": matching_audio(y, index),
                "western_rank": ranks[0],
                "type_a_rank": ranks[1],
            }
        )
        masks.append(mask)
        alternative.append(second)

    # Each control keeps the complete annotation pattern but changes the recording.
    control = [
        timing_percentile(alt, mask)
        for i, mask in enumerate(masks)
        for j, alt in enumerate(alternative)
        if i != j
    ]
    groups = np.array([p.name.split("_")[3] for p in pairs])
    w, a = [
        np.array([r[key] for r in results]) >= CUTOFF for key in ("western_rank", "type_a_rank")
    ]
    return {
        "recordings": len(results),
        "dates": len(np.unique(groups)),
        "western_strong": int(w.sum()),
        "type_a_strong": int(a.sum()),
        "strong_delta_95pct_by_date": interval(a.astype(int) - w, groups),
        "both_strong": int((w & a).sum()),
        "other_type_a_comparisons": len(control),
        "other_type_a_strong": int((np.array(control) >= CUTOFF).sum()),
        "files": results,
    }


def measures(truth, known, scores, decisions, groups, threshold):
    if (
        not len(truth)
        or scores.shape != truth.shape
        or not np.isfinite(scores).all()
        or any(x.shape != (len(truth),) for x in (known, decisions, groups))
    ):
        raise ValueError("Misaligned species scores")
    hits = truth[np.arange(len(truth)), scores.argmax(axis=1)] & known
    accepted = decisions == "known"
    summary = {
        "known": int(known.sum()),
        "correct": int(hits.sum()),
        "correct_accepted": int((hits & accepted).sum()),
        "wrong_known_accepted": int((known & ~hits & accepted).sum()),
        "unfamiliar": int((~known).sum()),
        "flagged_unfamiliar": int((~known & (decisions == "unknown")).sum()),
        "false_known": int((~known & accepted).sum()),
    }
    if known.any():
        summary.update(species_summary(scores[known], truth[known], groups[known], threshold))
    return summary, hits


def recognition(pairs, encoder, models):
    classes = models["default"]["classes"]
    rows = windows(list(pairs), classes)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or {ROOT / r["path"] for r in rows} != set(pairs):
        raise ValueError("Missing or repeated diagnostic windows")
    filenames = np.array([Path(r["path"]).name for r in rows])
    groups = np.array([name.split("_")[3] for name in filenames])
    known = np.array([r["kind"] == "known" for r in rows])
    results = {}
    original_hits = {}
    for source, samples in (("western", rows), ("type_a", paired_rows(rows, pairs))):
        data = encode(samples, classes, encoder)
        predictions = {
            "default": evidence(data, models["default"]),
            "screened_full": score_windows(
                models["screened_full"], data.prior, data.x, data.context, encoder.matched
            ),
        }
        for key, (p, _, _, decisions) in predictions.items():
            cutoff = models[key]["calibration"]["species_threshold"]
            summary, hits = measures(data.y, known, p, np.asarray(decisions), groups, cutoff)
            summary["known_per_file"] = {
                name: {
                    "known": int((known & (filenames == name)).sum()),
                    "correct": int((hits & (filenames == name)).sum()),
                }
                for name in np.unique(filenames).tolist()
            }
            results.setdefault(key, {})[source] = summary
            if source == "western":
                original_hits[key] = hits
            elif known.any():
                diff = hits.astype(int) - original_hits[key]
                results[key]["top1_delta_95pct_by_date"] = interval(diff[known], groups[known])
    return results


def previous_evaluation_pairs(existing, rows):
    """Use previously reserved comparison folders and check for training-session overlap."""
    subset = {
        p: q for p, q in existing.items() if p.parent.name in {"external_test", "session_check"}
    }
    training = {session(row) for row in rows if row["split"] == "train"}
    if any(session({"source": "Western Ghats", "path": p.name}) in training for p in subset):
        raise ValueError("Prior evaluation session overlaps training")
    return subset


def main():
    torch.set_num_threads(4)
    existing, unseen = checked_pairs(False), checked_pairs(True)
    if existing.keys() & unseen.keys() or set(existing.values()) & set(unseen.values()):
        raise ValueError("Pairs overlap between cohorts")
    paths = [
        *local_files().values(),
        *unseen,
        *(GHATS / "unlabelled").glob("*.flac"),
        *(OUT.parent / "ghats_pilot").glob("*.flac"),
    ]
    reserved = previous_evaluation_pairs(existing, load_inputs()[0])
    protected = {p.name for p in [*unseen, *reserved]}
    if scan([*existing.values(), *unseen.values()]):
        raise ValueError("Repeated Type A waveforms")
    if any(protected.intersection(pair["files"]) for pair in scan(paths)):
        raise ValueError("Evaluation session repeats prior audio")
    index = waveform_index(paths)
    boxes = annotation_boxes()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = {
        "default": MODELS / "birdnet_transfer.joblib",
        "screened_full": MODELS / "birdnet_screened/birdnet_transfer.joblib",
    }
    models = {key: joblib.load(path) for key, path in checkpoints.items()}
    classes = models["default"]["classes"]
    if (
        classes != models["screened_full"]["classes"]
        or models["default"].get("aliases")
        or models["screened_full"]["aliases"] != BIRDNET_ALIASES
    ):
        raise ValueError("Unexpected classifier or taxonomy")
    encoder = BirdnetEncoder(device, classes, BIRDNET_ALIASES)
    report = {
        "purpose": "Diagnostic comparison only. Both releases may share annotation sources.",
        "threshold": CUTOFF,
        "encoder_sha256": encoder_digest(encoder),
        "model_sha256": {key: sha256(path) for key, path in checkpoints.items()},
        "screened_waveforms": len(index[0]),
    }
    for role, pairs in [("existing", existing), ("new_sessions", unseen)]:
        result = timing(pairs, boxes, index, device)
        if any(
            r["western"] in protected and set(r["type_a_matches"]) - {r["western"]}
            for r in result["files"]
        ):
            raise ValueError("Type A check overlaps other Western Ghats audio")
        result["models"] = recognition(pairs, encoder, models)
        report[role] = result
        print(role, json.dumps({key: v for key, v in result.items() if key != "files"}), flush=True)
    if reserved:
        report["previous_evaluation_subset"] = {
            "recordings": len(reserved),
            "models": recognition(reserved, encoder, models),
        }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
