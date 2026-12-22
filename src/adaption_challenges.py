"""Link audited Adaption examples to labelled training records for offline experiments."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .adaption_audit import checks, decode
from .config import MODELS, PROCESSED, SEED


@dataclass(frozen=True)
class Anchor:
    sample_id: str
    original: float
    enhanced: float


def training_lookup():
    """The instruction export used the legacy CNN/ResNet scores, without sample IDs."""
    lookup = defaultdict(list)
    for stem, modality in (("audio", "audio"), ("vision", "image")):
        rows = list(map(json.loads, (PROCESSED / f"{stem}_index.jsonl").read_text().splitlines()))
        with np.load(MODELS / f"{stem}_train.npz") as archive:
            for index, confidence, novelty, noise, outcome in zip(
                archive["indices"],
                archive["probabilities"].max(axis=1),
                archive["novelty"],
                archive["noise"],
                archive["outcomes"],
                strict=True,
            ):
                row = rows[index]
                if row["split"] != "train" or row["modality"] != modality:
                    raise ValueError("Invalid legacy training index")
                key = (modality, float(confidence), float(novelty), float(noise), str(outcome))
                lookup[key].append(row["id"])
    return lookup


def priority(value):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= 1


def verified_anchors(source, export, lookup):
    """Use only audited priorities. Generated words and decisions never supply labels."""
    by_prompt = defaultdict(list)
    for row in export:
        by_prompt[row.get("original_prompt") or row.get("prompt")].append(row)
    counts = Counter()
    anchors = {}
    for row in source:
        counts["source"] += 1
        if row.get("scenario") != "observed":
            counts["simulated_excluded"] += 1
            continue
        prompt = row["prompt"]
        matches = by_prompt.get(prompt, [])
        if len(matches) != 1:
            counts["unresolved_prompt"] += 1
            continue
        evidence = json.loads(prompt.partition("Evidence: ")[2])
        if (
            evidence["scenario"] != "observed recognition evidence"
            or len(evidence["modalities"]) != 1
        ):
            raise ValueError("Expected one observed modality")
        item = evidence["modalities"][0]
        ids = lookup.get(
            tuple(
                item[k]
                for k in (
                    "modality",
                    "confidence",
                    "novelty_score",
                    "noise_score",
                    "classification",
                )
            ),
            [],
        )
        if len(ids) != 1:
            counts["unresolved_training_id"] += 1
            continue
        ref = json.loads(row["completion"])
        text = matches[0].get("enhanced_completion")
        if isinstance(text, str):
            text = text.strip().removeprefix("```json").removesuffix("```").strip()
        enhanced = decode(text) or {}
        outcome = ref["classification"]
        fields = checks(
            enhanced,
            outcome,
            ref["candidates"],
            missing=True,
            uncertain=outcome in ("unknown", "ambiguous"),
            require_list=True,
        )
        if fields.pop("unsupported_claim") or not all(fields.values()):
            counts["failed_content"] += 1
            continue
        before = ref.get("investigation_priority")
        after = enhanced.get("investigation_priority")
        if not priority(before) or not priority(after):
            counts["invalid_priority"] += 1
            continue
        if ids[0] in anchors:
            raise ValueError("Duplicate anchor ID")
        anchors[ids[0]] = Anchor(ids[0], before, after)
    counts["verified"] = len(anchors)
    return list(anchors.values()), dict(counts)


def load_anchors():
    with (
        (MODELS / "adaption_source.jsonl").open() as source,
        (MODELS / "adapted_dataset.jsonl").open() as export,
    ):
        return verified_anchors(map(json.loads, source), map(json.loads, export), training_lookup())


def challenges(anchors, training):
    """Generate single-sensor, shared-species and disjoint pairs from real training scores."""
    by_id = {}
    pools = defaultdict(list)
    for row, evidence in training:
        if row["split"] != "train" or row["id"] in by_id:
            raise ValueError("Expected unique training IDs")
        by_id[row["id"]] = (row, evidence)
        if row["kind"] == "known" and evidence.classification == "known":
            pools[evidence.modality].append((row, evidence))
    rng = np.random.default_rng(SEED)
    for anchor in anchors:
        entry = by_id[anchor.sample_id]
        row, item = entry
        yield anchor, "single", [entry]
        if row["kind"] != "known":
            continue
        partners = pools["image" if item.modality == "audio" else "audio"]
        labels = set(row["labels"])
        buckets = defaultdict(list)
        for other in partners:
            shared = labels.intersection(other[0]["labels"])
            buckets["shared" if shared else "disjoint"].append(other)
        for kind, bucket in buckets.items():
            for index in rng.choice(len(bucket), min(4, len(bucket)), replace=False):
                partner = bucket[index]
                pair = [entry, partner] if item.modality == "audio" else [partner, entry]
                yield anchor, kind, pair
