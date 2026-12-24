"""Fuse modality evidence, preserve uncertainty, and explain supported outcomes."""

import json
from collections import defaultdict
from functools import lru_cache

from .config import MODELS, vision_metrics_path
from .ecology import context_for
from .schemas import Candidate, ModalityEvidence, Prediction


@lru_cache(maxsize=1)
def modality_reliability():
    values = {"audio": 0.35, "image": 0.65}
    choice_path = MODELS / "vision_selection.json"
    choice = (
        json.loads(choice_path.read_text()).get("prefix", "vision")
        if choice_path.exists()
        else "vision"
    )
    for modality, prefix in [("audio", "birdnet"), ("image", choice)]:
        path = vision_metrics_path(prefix) if modality == "image" else MODELS / f"{prefix}_metrics.json"
        if path.exists():
            score = json.loads(path.read_text()).get("validation_macro_f1")
            if score is not None:
                values[modality] = max(0.15, float(score))
    return values


AUDIO_DECISIVE_QUALITY = 0.025
IMAGE_DECISIVE_QUALITY = 0.2


def decisive(item, minimum, margin):
    if item.classification != "known" or not item.candidates:
        return False
    top = item.candidates[0].confidence
    second = item.candidates[1].confidence if len(item.candidates) > 1 else 0
    gap = item.decision_margin if item.decision_margin is not None else (top - second)
    min_quality = AUDIO_DECISIVE_QUALITY if item.modality == "audio" else IMAGE_DECISIVE_QUALITY
    return top >= minimum and gap >= margin and item.quality >= min_quality


# Frozen by the validation-only search in evaluate.select_gate.
GATE = (0.35, 0.1, 0.55, 0.3)


def priority_terms(outcome, novelty, quality, conflict, unknown):
    """Return the actual additive terms used to rank scientific review."""
    if outcome == "noise":
        return {"noise_floor": 0.05}
    return {
        "base": 0.1,
        "novelty": 0.55 * novelty,
        "quality": 0.15 * quality,
        "conflict": 0.12 if conflict else 0.0,
        "unfamiliar_sensor": 0.08 if unknown else 0.0,
    }


def fuse(
    evidence: list[ModalityEvidence],
    latitude=None,
    longitude=None,
    timestamp=None,
    *,
    policy="gated",
    gate=GATE,
    trace=None,
    audio_weight=None,
    disagreement_floor=None,
) -> Prediction:
    if not evidence:
        raise ValueError("At least one observation is required")
    reliability = modality_reliability()
    if audio_weight is not None:
        reliability = {**reliability, "audio": audio_weight}
    if policy not in ("legacy", "unweighted", "gated"):
        raise ValueError("Invalid fusion policy")
    biological = [item for item in evidence if item.classification != "noise"]
    weights = {
        item.modality: reliability[item.modality] * max(0.15, item.quality) for item in biological
    }
    if policy == "unweighted":
        weights = dict.fromkeys(weights, 1.0)
    max_weight = max(weights.values(), default=1.0)
    totals = defaultdict(list)
    for item in evidence:
        if item.classification == "noise":
            continue
        for candidate in item.candidates:
            totals[candidate.species].append(
                (candidate.confidence, weights[item.modality], item.modality)
            )
    candidates = []
    for name, values in totals.items():
        confidence = sum(score * quality for score, quality, _ in values) / sum(
            quality for _, quality, _ in values
        )
        if len(values) > 1:
            confidence = min(1, confidence + 0.10 * (1 - confidence))
        elif len(biological) > 1:
            confidence *= max(0.35, values[0][1] / max_weight)
        candidates.append(
            Candidate(
                species=name,
                confidence=confidence,
                modalities=sorted({modality for _, _, modality in values}),
            )
        )
    candidates = sorted(candidates, key=lambda item: -item.confidence)[:5]
    known = [item for item in biological if item.classification == "known"]
    unknown = [item for item in biological if item.classification == "unknown"]
    conflict = False
    if len(known) > 1:
        credible_sets = [
            {
                candidate.species
                for candidate in item.candidates
                if candidate.confidence >= max(0.25, item.confidence * 0.65)
            }
            for item in known
        ]
        conflict = bool(all(credible_sets) and not set.intersection(*credible_sets))
    resolved = False
    if not biological:
        outcome = "noise"
    elif conflict:
        outcome = "ambiguous"
    elif known and unknown:
        stronger = max(known, key=lambda item: weights[item.modality] * item.confidence)
        if stronger.confidence >= 0.72 and weights[stronger.modality] >= 1.6 * max(
            weights[item.modality] for item in unknown
        ):
            outcome = "known"
            resolved = True
        else:
            outcome = "ambiguous"
    elif known:
        outcome = "known"
    elif unknown and all(
        item.classification == "unknown"
        or item.quality
        < (AUDIO_DECISIVE_QUALITY if item.modality == "audio" else IMAGE_DECISIVE_QUALITY)
        for item in biological
    ):
        outcome = "unknown"
    else:
        outcome = "ambiguous"
    vision_led = False
    image_ranked = False
    weak_known = False
    if policy == "gated" and len(biological) == 2:
        by_type = {e.modality: e for e in biological}
        audio, image = by_type.get("audio"), by_type.get("image")
        if audio and image and image.candidates and reliability["image"] >= reliability["audio"]:
            trusted_audio = decisive(audio, *gate[:2])
            trusted_image = decisive(image, *gate[2:])
            disagree = bool(
                audio.candidates and audio.candidates[0].species != image.candidates[0].species
            )
            # Opt-in review of non-noise disagreement, even below the decisive gate.
            review = (
                disagreement_floor is not None
                and disagree
                and audio.candidates[0].confidence >= disagreement_floor
                and audio.quality >= AUDIO_DECISIVE_QUALITY
                and image.classification == "known"
            )
            if review or (trusted_audio and trusted_image and disagree):
                conflict = True
                outcome = "ambiguous"
                resolved = False
            if not review and not trusted_audio and trusted_image:
                conflict = False
                outcome = "known"
                resolved = False
                vision_led = True
            if image.classification != "known" and not trusted_audio and outcome == "known":
                outcome = "ambiguous"
                resolved = False
                weak_known = True
            # Rank even abstained hypotheses by validation reliability. Never convert
            # an unfamiliar image into a known result merely by reranking.
            prefer_vision = trusted_image or (
                weights["image"] >= weights["audio"]
                and (outcome != "known" or image.classification == "known")
            )
            if prefer_vision and (disagree or not audio.candidates):
                image_ranked = True
                # Preserve image ranking without mutating the evidence used for review.
                ranked = [c.model_copy(deep=True) for c in image.candidates]
                image_names = {c.species for c in ranked}
                candidates = (ranked + [c for c in candidates if c.species not in image_names])[:5]
    novelty = max((item.novelty_score for item in biological), default=0.0)
    noise = sum(item.noise_score for item in evidence) / len(evidence)
    confidence = max(
        (item.confidence for item in biological),
        default=max(item.noise_score for item in evidence),
    )
    if vision_led:
        confidence = image.confidence
    cap = {"unknown": 0.6, "ambiguous": 0.45}.get(outcome)
    if cap is not None:
        confidence = min(confidence, cap)
    if trace is not None:
        trace.update(
            vision_led=vision_led,
            image_ranked=image_ranked,
            weak_known=weak_known,
            resolved=resolved,
            weights=weights,
            before_geography=[(c.species, c.confidence) for c in candidates],
        )
    ecological = context_for(
        [candidate.species for candidate in candidates], latitude, longitude, timestamp
    )
    nearby = {
        item["species"]
        for item in ecological
        if item.get("type") == "occurrence" and (item.get("within_100km") or 0) > 0
    }
    if nearby:
        for candidate in candidates:
            if candidate.species in nearby:
                candidate.confidence = min(
                    1, candidate.confidence + 0.025 * (1 - candidate.confidence)
                )
        candidates.sort(key=lambda item: -item.confidence)
    quality = max(item.quality for item in evidence)
    terms = priority_terms(outcome, novelty, quality, conflict, unknown)
    # Preserve the original left-to-right additions for reproducible JSON scores.
    priority = 0.0
    for value in terms.values():
        priority += value
    priority = min(1.0, priority)
    if trace is not None:
        trace["priority_terms"] = terms
    leader = candidates[0].species if candidates else None
    if outcome == "noise":
        explanation = "The available observations show strong background or environmental interference evidence. Review is low priority."
    elif outcome == "unknown":
        explanation = "The biological signal differs from the reference patterns used by the trained models. Retain the observation as an unfamiliar pattern for scientific review."
    elif conflict:
        explanation = "Audio and image recognition produced different candidate sets. Additional corroborating observation is needed to resolve the conflicting species evidence."
    elif outcome == "ambiguous":
        explanation = "Available evidence is uncertain or inconsistent. Additional clear imagery, recordings or field context may help resolve this observation."
    else:
        explanation = (
            f"The trained recognition model identifies {leader} as the leading candidate based on available evidence."
            if leader
            else "The available biological evidence is consistent with a known class."
        )
    if vision_led:
        explanation += " Image evidence leads. Audio remains available for review."
    if resolved:
        explanation += " Stronger validated recognition evidence supports this candidate; the unfamiliar signal from the other modality remains available for review."
    if len(evidence) == 1:
        explanation += f" Only {evidence[0].modality} evidence is available for this observation."
    if ecological and any(item.get("reference_records", 0) > 0 for item in ecological):
        explanation += (
            " Regional occurrence records are available as supporting ecological context."
        )
    return Prediction(
        classification=outcome,
        candidates=candidates,
        confidence=confidence,
        confidence_cap=cap,
        novelty_score=novelty,
        noise_score=noise,
        investigation_priority=priority,
        modalities=evidence,
        ecological_context=ecological,
        explanation=explanation,
        conflict=conflict,
    )
