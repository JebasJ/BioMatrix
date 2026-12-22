"""Use the same background excerpts to test frozen species rankings at three noise levels."""

import hashlib
import json
from collections import Counter

import joblib
import numpy as np
import torch
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from scripts.collect_backgrounds import INDOOR

from .acoustic import legacy_inputs, score_windows
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .call_views import RATE, encoder_digest, extract
from .check_focal_calls import AUDIO, recordings
from .config import MODELS, ROOT, SEED, WINDOW_SECONDS
from .evaluate_acoustic import interval
from .evaluate_call_views import OUT, rank
from .evaluate_noise import background_rows
from .features import audio_quality, decode_audio
from .inference import WildlifeModels


def mix(signal, background, db):
    """Set the whole-file RMS ratio and attenuate both sources equally to prevent clipping."""
    if signal.shape != background.shape or signal.ndim != 1 or not len(signal):
        raise ValueError("Need two equal length mono signals")
    levels = np.sqrt(np.mean(np.square([signal, background], dtype=float), axis=1))
    if not np.isfinite(levels).all() or levels.min() <= 0 or not np.isfinite(db):
        raise ValueError("Cannot mix silent or invalid audio")
    gain = levels[0] / levels[1] * 10 ** (-db / 20)
    mixture = signal + gain * background
    return (mixture / max(1.0, np.max(np.abs(mixture)) / 0.99)).astype(np.float32)


def clips_for(audio):
    width = int(RATE * WINDOW_SECONDS)
    padded = np.pad(audio, (0, (-len(audio)) % width))
    clips = padded.reshape(-1, width)
    reduced = resample_poly(padded, 1, 2).reshape(len(clips), -1)
    return clips, np.array([audio_quality(clip) >= 0.025 for clip in reduced])


def recording_metrics(hits, accepted, reference, labels, scenes):
    """One decision per recording. Resample shared background scenes as blocks."""
    delta = hits.astype(int) - reference.astype(int)
    return {
        "correct": int(hits.sum()),
        "accepted": int(accepted.sum()),
        "correct_accepted": int((hits & accepted).sum()),
        "wrong_accepted": int((~hits & accepted).sum()),
        "equal_species_top1": float(np.mean([hits[labels == i].mean() for i in np.unique(labels)])),
        "delta_vs_default_95pct": interval(delta, scenes),
    }


def recognize(audio, encoder, production, heads):
    clips, audible = clips_for(audio)
    p, x, c = encoder.encode(clips, RATE, return_context=True)
    native, context = legacy_inputs(p, c, encoder.exact_matched)
    default, _, _, status = score_windows(production, native, x, context, encoder.exact_matched)
    status = np.where(audible, status, "noise")
    keep = status != "noise"
    accepted = (status == "known").sum() >= max(1, 2 * (status == "unknown").sum())
    short = [extract(encoder, clips[start : start + 8]) for start in range(0, len(clips), 8)]
    short_p, short_x = [np.concatenate(v) for v in zip(*short)]
    scores = rank(heads, x, p, short_p, short_x)
    scores["default"] = default
    return (
        {name: values[keep].max(0, initial=0) for name, values in scores.items()},
        bool(accepted),
        not keep.any(),
    )


def main():
    torch.set_num_threads(4)
    trained = joblib.load(OUT / "heads.joblib")
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    classes = trained["classes"]
    if classes != bundle["classes"] or bundle.get("aliases"):
        raise ValueError("Unexpected production vocabulary")
    encoder = BirdnetEncoder(
        torch.device("cuda" if torch.cuda.is_available() else "cpu"), classes, BIRDNET_ALIASES
    )
    if encoder_digest(encoder) != trained["weights_sha256"]:
        raise ValueError("Mismatched feature encoder")
    records = sorted(recordings(), key=lambda row: row["id"])
    scenes = {r["group"]: ROOT / r["path"] for r in background_rows() if r["group"] in INDOOR}
    rng = np.random.default_rng(SEED)
    assigned = rng.permutation(np.resize(sorted(scenes), len(records)))
    labels = np.array([classes.index(r["species"]) for r in records])
    result = {
        "recordings": len(records),
        "scenes": dict(Counter(assigned.tolist())),
        "seed": SEED,
        "selected_before_stress": trained["selected"],
        "conditions": {},
    }
    screened = WildlifeModels(audio_variant="screened_full")
    plan = []
    offsets = []
    for row, scene in zip(records, assigned, strict=True):
        x = decode_audio(AUDIO / row["id"], sample_rate_target=RATE, local_only=True)
        background = decode_audio(scenes[scene], sample_rate_target=RATE, local_only=True)
        start = rng.integers(0, len(background) - len(x) + 1)
        offsets.append((row["id"], str(scene), int(start)))
        plan.append((x, background[start : start + len(x)].copy()))
    result["assignment_sha256"] = hashlib.sha256(json.dumps(offsets).encode()).hexdigest()
    for db in (None, 5, 0, -5):
        key = "clean" if db is None else str(db)
        predictions = []
        full_hits, full_accepts = [], []
        for row, (x, b) in zip(records, plan, strict=True):
            audio = x if db is None else mix(x, b, db)
            predictions.append(recognize(audio, encoder, bundle, trained["heads"]))
            live = screened.analyze_audio(audio)
            full_hits.append(bool(live.candidates) and live.candidates[0].species == row["species"])
            full_accepts.append(live.classification == "known")
        names = sorted(predictions[0][0])
        accepted = np.array([k for _, k, _ in predictions])
        summary = {
            "accepted": int(accepted.sum()),
            "all_noise": sum(rejected for _, _, rejected in predictions),
            "models": {},
        }
        all_hits = {}
        for name in names:
            values = np.stack([s[name] for s, _, _ in predictions])
            all_hits[name] = (values.argmax(1) == labels) & (values.max(1) >= 0.025)
        blocks = assigned if db is not None else np.arange(len(labels))
        for name, hit in all_hits.items():
            summary["models"][name] = recording_metrics(
                hit, accepted, all_hits["default"], labels, blocks
            )
        summary["screened_full"] = recording_metrics(
            np.array(full_hits), np.array(full_accepts), all_hits["default"], labels, blocks
        )
        result["conditions"][key] = summary
        print(
            key,
            summary["accepted"],
            summary["all_noise"],
            {k: v["correct"] for k, v in summary["models"].items()},
            flush=True,
        )
    (OUT / "stress.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
