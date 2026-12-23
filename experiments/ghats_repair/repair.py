"""Build a non-destructive audio overlay from metadata and spectral timing only."""

import json

import soundfile as sf
import torch

from scripts.collect_paired_audio import GHATS, local_files
from scripts.collect_paired_audio import OUT as PRIOR
from scripts.collect_verified_calls import lock
from src.audio_integrity import scan
from src.audit_audio_pairs import (
    checked_pairs,
    sha256,
    timing,
    waveform_index,
)
from src.audit_timing import CUTOFF, annotation_boxes
from src.batch import offline
from src.config import MODELS, ROOT
from src.train_calls import load_inputs, session

from .collect import MEDIA, OUT, plan


def disposition(western, alternate=None):
    """Require positive evidence for a change, leaving unresolved cases in evaluation."""
    for rank in (western, alternate):
        if rank is not None and not 0 <= rank <= 1:
            raise ValueError("Invalid timing rank")
    if western is not None and western >= CUTOFF:
        return "retain"
    if alternate is not None and alternate >= CUTOFF:
        return "replace"
    return "unresolved"


def checked_inventory(training=False):
    directory = OUT / "training" if training else OUT
    media = directory / "media"
    items = json.loads((directory / "inventory.json").read_text())
    expected = plan(training)
    if expected.keys() != items.keys():
        raise ValueError("Incomplete pairs")
    pairs = {}
    for key, record in expected.items():
        item = items[key]
        if any(item[k] != v for k, v in record.items()):
            raise ValueError("Manifest changed")
        for name, digest, rate in [
            (key, item["sha256"], 48000),
            (record["western"], item["western_sha256"], 32000),
        ]:
            path = media / name
            info = sf.info(path)
            if (info.samplerate, info.channels, info.frames) != (rate, 1, 240 * rate):
                raise ValueError(f"Unexpected format for {name}")
            if sha256(path) != digest:
                raise ValueError(f"Changed audio for {name}")
        pairs[media / record["western"]] = media / key
    return pairs


def overlay(rows, pairs, ranks):
    """Keep exactly the same evaluation IDs, offsets, grouping, kinds and labels."""
    changes, result = {}, []
    for row in rows:
        if row["split"] != "test":
            raise ValueError("Overlay only supports evaluation")
        original = ROOT / row["path"]
        updated = dict(row)
        if original in pairs:
            other = pairs[original]
            info = ranks[original.name]
            if info["type_a"] != other.name:
                raise ValueError("Timing evidence paired to a different file")
            if disposition(info["western_rank"], info["type_a_rank"]) == "replace":
                updated["path"] = str(other.relative_to(ROOT))
                changes[row["path"]] = updated["path"]
        result.append(updated)
    return result, changes


def original_check():
    rows, _ = load_inputs()
    existing = checked_pairs(False)
    protected = {session(r) for r in rows if r["split"] in ("train", "validation")}
    test = [r for r in rows if r["split"] == "test"]
    paths = {ROOT / r["path"] for r in test if r["source"].startswith("Western")}
    pairs = {p: q for p, q in existing.items() if p in paths}
    if any(session(r) in protected for r in test if ROOT / r["path"] in pairs):
        raise ValueError("Alternate overlaps training or calibration")
    prior = json.loads((MODELS / "audio_review/paired_audio.json").read_text())
    if prior["threshold"] != CUTOFF:
        raise ValueError("Unexpected timing cutoff")
    ranks = {r["western"]: r for r in prior["existing"]["files"]}
    if any(set(ranks[p.name]["type_a_matches"]) - {p.name} for p in pairs):
        raise ValueError("Alternate repeats a previous recording")
    return test, pairs, ranks


def align(pairs, device, training=False):
    directory = OUT / "training" if training else OUT
    previous = [
        *local_files().values(),
        *(GHATS / "unlabelled").glob("*.flac"),
        *(PRIOR / "unseen").glob("*.flac"),
        *(PRIOR.parent / "ghats_pilot").glob("*.flac"),
    ]
    if training:
        previous.extend(MEDIA.glob("*.flac"))
    new_files = [*pairs, *pairs.values()]
    prior_alternates = list(PRIOR.glob("tamilNadu_*"))
    if training:
        prior_alternates.extend(MEDIA.glob("tamilNadu_*"))
    names = {p.name for p in new_files}
    conflicts = [
        x
        for x in scan([*previous, *prior_alternates, *new_files])
        if names.intersection(x["files"])
    ]
    if conflicts and not training:
        raise ValueError("Duplicate recording in new pairs")
    if training:
        lock(directory / "duplicates.json", conflicts)
        blocked = {name for x in conflicts for name in x["files"]}
        pairs = {p: q for p, q in pairs.items() if not {p.name, q.name} & blocked}
        if not pairs:
            raise ValueError("All new training files were duplicate recordings")
    index = waveform_index(previous + list(pairs))
    report = timing(pairs, annotation_boxes(), index, device)
    for row in report["files"]:
        if set(row["type_a_matches"]) - {row["western"]}:
            raise ValueError("New audio overlaps a different Western Ghats recording")
        row["action"] = disposition(row["western_rank"], row["type_a_rank"])
    report["cutoff"] = CUTOFF
    report["inventory_sha256"] = sha256(directory / "inventory.json")
    report["annotations_sha256"] = sha256(GHATS / "annotation.csv")
    report["screened_four_minute_files"] = len(index[0])
    report["purpose"] = (
        "Separate paired diagnostic. Changes are hypotheses, not label verification."
    )
    lock(directory / "alignment.json", report)
    return report


def main():
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = checked_inventory()
    report = align(pairs, device)
    test, prior_pairs, ranks = original_check()
    _, changes = overlay(test, prior_pairs, ranks)
    lock(OUT / "original_overlay.json", changes)
    print("New pairs", len(pairs), "strong", report["western_strong"], report["type_a_strong"])
    print("Original test files with replacements", len(changes))


if __name__ == "__main__":
    with offline():
        main()
