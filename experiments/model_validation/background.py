"""Compare frozen audio policies on manually labeled bird-presence clips."""

import hashlib
import json
from collections import Counter

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.ghats_repair.recognition import methods
from src.audio_rank import load_references
from src.batch import offline
from src.birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from src.config import MODELS
from src.evaluate_monotonic import encode_clips, recording_decision
from src.features import decode_audio

from .alerts import OUT, RATE

FREEFIELD = OUT / "freefield"


def summarize(cases):
    out = {}
    for label in (0, 1):
        rows = [r for r in cases if r["hasbird"] == label]
        summary = {}
        for method in rows[0]["methods"]:
            decisions = [r["methods"][method] for r in rows]
            counts = Counter(d["classification"] for d in decisions)
            flags = sum(d["unknown_segments"] for d in decisions)
            events = sum(d["unknown_event_runs"] for d in decisions)
            summary[method] = {
                "recording_decisions": dict(counts),
                "clips_with_unfamiliar_alert": sum(d["unknown_segments"] > 0 for d in decisions),
                "clips_with_named_known": sum(d["named_segments"] > 0 for d in decisions),
                "unknown_windows": flags,
                "unknown_event_runs": events,
                "events_per_hour_of_excerpts": events * 3600.0 / (10 * len(rows)),
            }
        out["bird_present" if label else "bird_absent"] = {"files": len(rows), "methods": summary}
    return out


def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    classes = bundle["classes"]
    encoder = BirdnetEncoder(
        "cuda" if torch.cuda.is_available() else "cpu",
        classes,
        BIRDNET_ALIASES,
        separate_human=True,
    )
    bank = load_references(classes, encoder.model_path)
    rows = json.loads((FREEFIELD / "inventory.json").read_text())
    seen = set()
    clips = []
    for r in rows:
        path = FREEFIELD / (r["id"] + ".wav")
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != r["sha256"] or sha in seen or r["hasbird"] not in (0, 1):
            raise ValueError("Duplicate WAV or changed frozen cohort")
        seen.add(sha)
        audio = decode_audio(path, sample_rate_target=RATE, local_only=True)
        if len(audio) != 10 * RATE:
            raise ValueError("Expected a 10-second excerpt")
        for start in (0, 4, 8):
            chunk = audio[start * RATE : (start + 4) * RATE]
            clips.append(np.pad(chunk, (0, 4 * RATE - len(chunk))))
    info = encode_clips(clips, encoder, bundle)
    results = methods(info, bank, bundle["calibration"]["noise_threshold"])
    cases = []
    for i, row in enumerate(rows):
        record = {}
        for method, (scores, outcomes) in results.items():
            index = slice(i * 3, i * 3 + 3)
            scores, states = scores[index], outcomes[index]
            unknown = states == "unknown"
            record[method] = {
                "classification": recording_decision(states),
                "unknown_segments": int(unknown.sum()),
                "unknown_event_runs": int((unknown & ~np.r_[False, unknown[:-1]]).sum()),
                "named_segments": int(((states == "known") & (scores.max(axis=1) >= 0.025)).sum()),
            }
        cases.append({"id": row["id"], "hasbird": row["hasbird"], "methods": record})
    summary = summarize(cases)
    print(summary, flush=True)
    (OUT / "background.json").write_text(
        json.dumps({"summary": summary, "cases": cases}, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
