"""Replay fixed simulated pairs with production audio, without writing v1 benchmarks."""

import json
import os
from pathlib import Path

from .config import ROOT
from .evaluate import clip, pairs
from .inference import WildlifeModels
from .schemas import ModalityEvidence

OUT = Path(os.getenv("BIOMATRIX_BASE") or ROOT) / "experiments/fusion_v2"


def replay(split):
    same, different = pairs(split)
    path = OUT / f"{split}_clean_hybrid.json"
    if not path.exists():
        models = WildlifeModels("clean_hybrid")
        rows = {a[0]["id"]: a[0] for _, a, _ in same + different}
        audio = {
            key: models.analyze_audio(clip(row), 32000).model_dump() for key, row in rows.items()
        }
        path.write_text(json.dumps(audio))
    audio = json.loads(path.read_text())
    return [
        [(name, ModalityEvidence(**audio[a[0]["id"]]), i[1]) for name, a, i in cases]
        for cases in (same, different)
    ]


def validation_weight():
    from sklearn.metrics import f1_score

    from .evaluate import split_evidence

    models = WildlifeModels("clean_hybrid", device="cpu")
    truth, predicted = [], []
    for row, _ in split_evidence("audio", "validation"):
        if row["kind"] != "known":
            continue
        ev = models.analyze_audio(clip(row), 32000)
        names = {c.species for c in ev.candidates if c.confidence >= 0.15}
        truth.append([s in row["labels"] for s in models.audio_classes])
        predicted.append([s in names for s in models.audio_classes])
    return float(f1_score(truth, predicted, average="macro", zero_division=0))


def measure(data, weight, floor):
    from .fusion import GATE, decisive, fuse

    same, different = data

    def predict(a, i):
        return fuse([a, i], audio_weight=weight, disagreement_floor=floor)

    correct = accepted = accepted_hits = deferred = strong = strong_deferred = 0
    for name, a, i in same:
        p = predict(a, i)
        hit = bool(p.candidates and p.candidates[0].species == name)
        correct += hit
        accepted += p.classification == "known"
        accepted_hits += hit and p.classification == "known"
    for _, a, i in different:
        abstain = predict(a, i).classification == "ambiguous"
        deferred += abstain
        if (
            decisive(a, *GATE[:2])
            and decisive(i, *GATE[2:])
            and a.candidates[0].species != i.candidates[0].species
        ):
            strong += 1
            strong_deferred += abstain
    return dict(
        weight=weight,
        floor=floor,
        same=len(same),
        correct=correct,
        accepted=accepted,
        accepted_hits=accepted_hits,
        mismatch=len(different),
        deferred=deferred,
        strong=strong,
        strong_deferred=strong_deferred,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "weight.json"
    if not path.exists():
        path.write_text(json.dumps(validation_weight()))
    weight = json.loads(path.read_text())
    grid = [(None, None)] + [
        (weight, t) for t in (None, 0.35, 0.25, 0.15, 0.10, 0.075, 0.05, 0.025)
    ]
    validation = replay("validation")
    rows = [measure(validation, *settings) for settings in grid]
    eligible = [
        r
        for r in rows
        if r["correct"] >= 0.95 * r["same"]
        and r["accepted"] >= 0.70 * rows[0]["accepted"]
        and r["strong_deferred"] == r["strong"] > 0
        and r["deferred"] >= 0.65 * r["mismatch"]
        and r["deferred"] >= rows[0]["deferred"] + 0.10 * r["mismatch"]
    ]
    selected = max(eligible, key=lambda r: (r["accepted"], r["deferred"]), default=rows[0])
    report = dict(validation=rows, selected=selected)
    (OUT / "selection.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    test = replay("test")
    report["test"] = [measure(test, *settings) for settings in grid]
    (OUT / "fusion.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
