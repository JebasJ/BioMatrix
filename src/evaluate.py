"""Evaluate multimodal fusion and degraded inputs using held-out evidence."""

import json
from collections import Counter, defaultdict

import numpy as np

from .config import MODELS, PROCESSED, ROOT, SEED
from .features import augment_image, decode_audio, open_image
from .fusion import GATE, decisive, fuse
from .inference import WildlifeModels, candidates_from
from .schemas import ModalityEvidence
from .vision_model import embed_images


def split_evidence(modality, split="test"):
    prefix = (
        "birdnet"
        if modality == "audio"
        else json.loads((MODELS / "vision_selection.json").read_text())["prefix"]
    )
    index = "audio_index.jsonl" if modality == "audio" else f"{prefix}_index.jsonl"
    rows = [json.loads(line) for line in (PROCESSED / index).read_text().splitlines()]
    # NPZ members are decompressed on each access. Read each array once per split.
    with np.load(MODELS / f"{prefix}_{split}.npz") as archive:
        results = {
            key: archive[key]
            for key in ("indices", "probabilities", "outcomes", "novelty", "noise")
        }
    classes = json.loads((MODELS / f"{prefix}_metrics.json").read_text())["classes"]
    entries = []
    for position, index in enumerate(results["indices"]):
        row = rows[int(index)]
        if row["split"] != split:
            raise ValueError("Split mismatch")
        p = results["probabilities"][position]
        kind = str(results["outcomes"][position])
        ev = ModalityEvidence(
            modality=modality,
            classification=kind,
            candidates=[] if kind == "noise" else candidates_from(p, classes, modality),
            confidence=float(p.max()),
            novelty_score=float(results["novelty"][position]),
            noise_score=float(results["noise"][position]),
            quality=0.8,
        )
        entries.append((row, ev))
    return entries


def test_evidence(modality):
    return split_evidence(modality)


def top_hit(prediction, species):
    return bool(prediction.candidates and prediction.candidates[0].species in species)


def pairs(split):
    audio = split_evidence("audio", split)
    image = split_evidence("image", split)
    return sample_pairs(audio, image)


def sample_pairs(audio, image):
    rng = np.random.default_rng(SEED)
    known_audio = defaultdict(list)
    known_image = defaultdict(list)
    for entries, target in [(audio, known_audio), (image, known_image)]:
        for row, ev in entries:
            if row["kind"] == "known":
                for name in row["labels"]:
                    target[name].append((row, ev))
    same = []
    for species in sorted(known_audio.keys() & known_image.keys()):
        a_list = known_audio[species]
        i_list = known_image[species]
        for index in range(min(5, len(a_list), len(i_list))):
            a = a_list[int(rng.integers(len(a_list)))]
            i = i_list[int(rng.integers(len(i_list)))]
            same.append((species, a, i))
    different = []
    a_known = [
        entry
        for entry in audio
        if entry[0]["kind"] == "known" and entry[1].classification == "known"
    ]
    i_known = [
        entry
        for entry in image
        if entry[0]["kind"] == "known" and entry[1].classification == "known"
    ]
    for _ in range(60):
        a = a_known[int(rng.integers(len(a_known)))]
        i = i_known[int(rng.integers(len(i_known)))]
        if set(a[0]["labels"]) & set(i[0]["labels"]):
            continue
        different.append((None, a, i))
    return same, different


def matched_pairs(audio, image, split):
    """Replay the exact historical pairs regardless of the new model's acceptances."""
    by_audio = {row["id"]: (row, evidence) for row, evidence in audio}
    by_image = {row["id"]: (row, evidence) for row, evidence in image}
    if len(by_audio) != len(audio) or len(by_image) != len(image):
        raise ValueError("Duplicate observation ID")
    return tuple(
        [(label, by_audio[a[0]["id"]], by_image[i[0]["id"]]) for label, a, i in cases]
        for cases in pairs(split)
    )


def compare(entries, method, gate=GATE):
    outcomes = Counter()
    hits = accepted = errors = abstain = conflicts = 0
    for name, a, i in entries:
        items = [
            x[1]
            for x in (a, i)
            if x and (method not in ("audio", "image") or x[1].modality == method)
        ]
        if not items:
            continue
        result = fuse(
            items,
            policy=method if method in ("legacy", "unweighted", "gated") else "legacy",
            gate=gate,
        )
        outcomes[result.classification] += 1
        # On mismatches require a common reference for a joint identification.
        truth = [name] if name else []
        if name is None and len(items) == 1:
            truth = (a if items[0].modality == "audio" else i)[0]["labels"]
        hit = top_hit(result, truth)
        hits += hit
        if result.classification == "known":
            accepted += 1
            errors += not hit
        abstain += result.classification == "ambiguous"
        conflicts += result.conflict
    n = sum(outcomes.values())
    if not n:
        return None
    return {
        "count": n,
        "top1": hits / n,
        "accepted_known_coverage": accepted / n,
        "accepted_error": errors / accepted if accepted else None,
        "accepted_correct": accepted - errors,
        "abstention": abstain / n,
        "conflicts": conflicts,
        "outcomes": dict(outcomes),
    }


def select_gate():
    from itertools import product

    same, different = pairs("validation")
    trials = []
    for gate in product((0.35, 0.5, 0.65), (0.1, 0.25, 0.4), (0.55, 0.7), (0.3, 0.5)):
        clean = compare(same, "gated", gate)
        mismatch = compare(different, "gated", gate)
        score = (
            clean["top1"]
            + (
                clean["accepted_correct"]
                - (clean["outcomes"].get("known", 0) - clean["accepted_correct"])
            )
            / len(same)
            + 0.5 * mismatch["abstention"]
        )
        trials.append({"score": score, "gate": gate, "clean": clean, "mismatch": mismatch})
    return max(trials, key=lambda t: t["score"])


def fusion_evaluation(models=None, *, live_audio=False):
    validation = select_gate()
    vision_choice = (
        json.loads((MODELS / "vision_selection.json").read_text()).get("prefix", "vision")
        if (MODELS / "vision_selection.json").exists()
        else "vision"
    )
    if vision_choice == "dino" and validation["gate"] != GATE:
        raise ValueError("Frozen policy differs from validation search")
    validation["frozen_gate"] = GATE
    same, different = pairs("test")
    models = models or WildlifeModels("baseline")
    rng = np.random.default_rng(SEED)
    noises = [r for r, _ in split_evidence("audio") if r["kind"] == "noise"]
    noisy, blurred = [], []
    reasons = Counter()
    if live_audio:
        live = {}

        def predict(entry):
            row, _ = entry
            if row["id"] not in live:
                live[row["id"]] = models.analyze_audio(clip(row), 32000)
            return row, live[row["id"]]

        same = [(name, predict(a), i) for name, a, i in same]
        different = [(name, predict(a), i) for name, a, i in different]
    for name, a, i in same:
        old = fuse([a[1], i[1]], policy="legacy")
        if old.classification == "ambiguous":
            reasons[
                "conflict" if old.conflict else f"{a[1].classification} + {i[1].classification}"
            ] += 1
        x = clip(a[0])
        bg = clip(noises[int(rng.integers(len(noises)))])
        x = x + bg * np.sqrt((np.mean(x * x) + 1e-9) / (np.mean(bg * bg) + 1e-9)) * 10 ** (-5 / 20)
        degraded_audio = models.analyze_audio(x / max(1, np.abs(x).max()), 32000)
        degraded_image = models.analyze_image(augment_image(open_image(ROOT / i[0]["path"]), rng))
        noisy.append((name, (a[0], degraded_audio), i))
        blurred.append((name, a, (i[0], degraded_image)))
    strong = [
        (n, a, i)
        for n, a, i in different
        if decisive(a[1], *GATE[:2])
        and decisive(i[1], *GATE[2:])
        and a[1].candidates[0].species != i[1].candidates[0].species
    ]
    scenarios = {
        "clean": same,
        "noise_5db": noisy,
        "degraded_image": blurred,
        "missing_audio": [(n, None, i) for n, a, i in same],
        "missing_image": [(n, a, None) for n, a, i in same],
        "mismatch": different,
        "decisive_disagreement": strong,
    }
    scores = {
        k: {
            method: compare(rows, method)
            for method in ("audio", "image", "unweighted", "legacy", "gated")
        }
        for k, rows in scenarios.items()
    }
    clean = scores["clean"]
    return {
        "validation": validation,
        "legacy_ambiguity": dict(reasons),
        "scenarios": scores,
        "same_species_simulations": len(same),
        "same_species_top1": {
            "audio": clean["audio"]["top1"],
            "image": clean["image"]["top1"],
            "fusion": clean["gated"]["top1"],
        },
        "same_species_outcomes": clean["gated"]["outcomes"],
        "different_species_simulations": len(different),
        "conflict_abstention_rate": scores["mismatch"]["gated"]["abstention"],
        "scope": "Simulated independent observations. Mismatches have no common correct class. Single modalities use their own references. Missing streams are unavailable.",
    }


def unique_groups(entries, count, rng):
    result = []
    seen = set()
    for index in rng.permutation(len(entries)):
        row, ev = entries[index]
        if row["group_id"] not in seen:
            seen.add(row["group_id"])
            result.append((row, ev))
        if len(result) >= count:
            break
    return result


def clip(row):
    signal = decode_audio(
        ROOT / row["path"], max_seconds=row["offset"] + 4.1, sample_rate_target=32000
    )
    offset = int(row["offset"] * 32000)
    piece = signal[offset : offset + 128000]
    return np.pad(piece, (0, max(0, 128000 - len(piece))))


def robustness_evaluation(models=None, *, live_audio=False):
    rng = np.random.default_rng(SEED)
    models = models or WildlifeModels("baseline")
    audio = split_evidence("audio")
    image = split_evidence("image")
    a = unique_groups([entry for entry in audio if entry[0]["kind"] == "known"], 25, rng)
    noise = unique_groups([entry for entry in audio if entry[0]["kind"] == "noise"], len(a), rng)
    clean = noisy = 0
    overlap_recall = []
    for index, (row, ev) in enumerate(a):
        signal = clip(row)
        background = clip(noise[index][0])
        gain = (
            np.sqrt(np.mean(signal**2) + 1e-9)
            / np.sqrt(np.mean(background**2) + 1e-9)
            * 10 ** (-5 / 20)
        )
        mixed = signal + gain * background
        mixed = mixed / max(1, np.abs(mixed).max())
        clean += top_hit(
            models.analyze_audio(signal, 32000) if live_audio else ev,
            row["labels"],
        )
        result = models.analyze_audio(mixed, 32000)
        noisy += top_hit(result, row["labels"])
        other = a[(index + 1) % len(a)][0]
        if set(row["labels"]) != set(other["labels"]):
            other_signal = clip(other)
            ratio = np.sqrt(np.mean(signal**2) + 1e-9) / np.sqrt(np.mean(other_signal**2) + 1e-9)
            overlap = signal + 0.7 * ratio * other_signal
            overlap = overlap / max(1, np.abs(overlap).max())
            output = models.analyze_audio(overlap, 32000)
            target = set(row["labels"]) | set(other["labels"])
            overlap_recall.append(
                len(target & {c.species for c in output.candidates}) / len(target)
            )
    images = unique_groups([entry for entry in image if entry[0]["kind"] == "known"], 60, rng)
    original = degraded = 0
    for row, ev in images:
        original += top_hit(ev, row["labels"])
        picture = augment_image(open_image(ROOT / row["path"]), rng)
        if getattr(models, "_vision_backbone", None) == "bioclip2" or (
            (MODELS / "vision_selection.json").exists()
            and json.loads((MODELS / "vision_selection.json").read_text()).get("prefix")
            == "bioclip2"
        ):
            degraded_ev = models.analyze_image(picture)
            degraded += top_hit(degraded_ev, row["labels"])
        else:
            features = embed_images(models.vision_encoder, [picture], models.device)
            fitted = list(models.vision_classifier.classes_)
            scores = models.vision_classifier.predict_proba(features)[0]
            name = models.vision_classes[
                int(np.argmax(scores[[fitted.index(c) for c in models.vision_classes]]))
            ]
            degraded += name in row["labels"]
    return {
        "audio_samples": len(a),
        "audio_clean_top1": clean / max(1, len(a)),
        "audio_5db_noise_top1": noisy / max(1, len(a)),
        "synthetic_overlap_pairs": len(overlap_recall),
        "overlap_candidate_recall": float(np.mean(overlap_recall)) if overlap_recall else None,
        "image_samples": len(images),
        "image_clean_top1": original / max(1, len(images)),
        "image_degraded_top1": degraded / max(1, len(images)),
        "scope": "Controlled test-only 5 dB noise mixtures, overlapping calls, and deterministic image degradation; no evaluation examples added to training.",
    }


if __name__ == "__main__":
    report = {"fusion": fusion_evaluation(), "robustness": robustness_evaluation()}
    (MODELS / "application_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
