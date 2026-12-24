"""Pool independently analyzed files from a single wildlife encounter."""

from collections import defaultdict
from math import fsum
from typing import Literal, TypedDict, TypeVar

from .fusion import GATE, decisive
from .schemas import Candidate, Classification, GlobalMatch, Modality, ModalityEvidence, VisualHint

MAX_MULTI_FILES = 12
FILE_CONFLICT_NOTE = "Conflicting species evidence across uploaded files; review per-file results."
AgreementStatus = Literal["agree", "partial", "conflict", "unfamiliar", "noise"]
Match = TypeVar("Match", bound=GlobalMatch)


class FileEvidence(TypedDict):
    filename: str
    modality: Modality
    classification: Classification
    confidence: float
    novelty_score: float
    noise_score: float
    quality: float
    weight_share: float
    excluded_as_noise: bool
    top_candidate: Candidate | None
    global_top_match: GlobalMatch | None
    region_box: list[float] | None


def counted(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def known_species_conflict(items: list[ModalityEvidence]) -> bool:
    known = [item for item in items if item.classification == "known"]
    credible_sets = [
        {
            candidate.species
            for candidate in item.candidates
            if candidate.confidence >= max(0.25, item.confidence * 0.65)
        }
        for item in known
    ]
    if len(known) > 1 and all(credible_sets) and not set.intersection(*credible_sets):
        return True
    decisive_leads = {
        item.candidates[0].species
        for item in known
        if decisive(item, *(GATE[:2] if item.modality == "audio" else GATE[2:]))
    }
    return len(decisive_leads) > 1


def _mean(values: list[tuple[float, float]]) -> float:
    return fsum(value * weight for value, weight in values) / fsum(weight for _, weight in values)


def _pool_matches(
    weighted_matches: list[tuple[list[Match], float]],
) -> list[Match]:
    groups: dict[str, list[tuple[Match, float]]] = defaultdict(list)
    for matches, weight in weighted_matches:
        best_per_species: dict[str, Match] = {}
        for match in sorted(matches, key=lambda match: -match.score):
            best_per_species.setdefault(match.scientific_name, match)
        for name, match in best_per_species.items():
            groups[name].append((match, weight))

    leaders = [
        max(matches, key=lambda match: match.score).scientific_name
        for matches, _ in weighted_matches
        if matches
    ]
    pooled = []
    for name, matches in groups.items():
        best = max((match for match, _ in matches), key=lambda match: match.score)
        consistently_leads = len(leaders) == len(weighted_matches) and all(
            leader == name for leader in leaders
        )
        score = max(-1.0, min(1.0, _mean([(match.score, weight) for match, weight in matches])))
        updates = {
            "score": score,
            "strong_match": sum(match.strong_match for match, _ in matches) > len(weighted_matches) / 2
            or (best.score >= 0.73 and consistently_leads),
        }
        if isinstance(best, VisualHint):
            updates["similarity"] = max(-1.0, min(1.0, _mean([
                (match.similarity, weight) for match, weight in matches
            ])))
        pooled.append(best.model_copy(update=updates))
    return sorted(pooled, key=lambda match: -match.score)[:3]


def pool_modality_evidence(
    modality: Modality, labeled_items: list[tuple[str, ModalityEvidence]]
) -> tuple[ModalityEvidence, dict[int, float], bool, str]:
    """Return one sensor's evidence and file weights indexed within that sensor."""
    if not labeled_items or any(item.modality != modality for _, item in labeled_items):
        raise ValueError("Pooling requires at least one file of the specified modality")
    items = [item for _, item in labeled_items]
    biological = [
        (index, item, max(0.15, item.quality))
        for index, item in enumerate(items)
        if item.classification != "noise"
    ]
    weights_by_index = dict.fromkeys(range(len(items)), 0.0)
    noise_score = fsum(item.noise_score for item in items) / len(items)
    image_metadata = {}
    if modality == "image":
        image_metadata = {
            "vision_version": items[0].vision_version,
            "vision_class_count": items[0].vision_class_count,
            "regions": max(items, key=lambda item: item.quality).regions,
        }
    if not biological:
        note = (
            "The uploaded file was classified as background or noise."
            if len(items) == 1
            else f"All {counted(len(items), 'file')} were classified as background or noise."
        )
        return ModalityEvidence(
            modality=modality, classification="noise", confidence=noise_score,
            novelty_score=0, noise_score=noise_score, quality=0, notes=[note], **image_metadata,
        ), weights_by_index, False, note

    total_weight = fsum(weight for _, _, weight in biological)
    scores: dict[str, list[float]] = defaultdict(list)
    for index, item, weight in biological:
        weights_by_index[index] = weight / total_weight
        for candidate in item.candidates:
            scores[candidate.species].append(weight * candidate.confidence)
    candidates = [
        Candidate(species=name, confidence=min(1.0, score), modalities=[modality])
        for name, score in sorted(
            ((name, fsum(parts) / total_weight) for name, parts in scores.items()),
            key=lambda entry: -entry[1],
        )[:5]
    ]
    top = candidates[0].confidence if candidates else 0.0
    conflict = known_species_conflict([item for _, item, _ in biological])
    known_weight = fsum(weight for _, item, weight in biological if item.classification == "known")
    unknown_count = sum(item.classification == "unknown" for _, item, _ in biological)
    notes = []
    if conflict:
        classification = "ambiguous"
        notes.append(FILE_CONFLICT_NOTE)
    elif known_weight and unknown_count:
        classification = "known" if known_weight / total_weight >= 0.65 and top >= 0.60 else "ambiguous"
        notes.append("Uploaded files include both known and unfamiliar signals.")
    elif known_weight:
        classification = "known"
    elif unknown_count == len(biological):
        classification = "unknown"
    else:
        classification = "ambiguous"

    noise_count = len(items) - len(biological)
    if noise_count:
        notes.append(f"Excluded {counted(noise_count, 'background/noise file')} from species pooling.")
    pooled = ModalityEvidence(
        modality=modality,
        classification=classification,
        candidates=candidates,
        confidence=min(top, {"unknown": 0.60, "ambiguous": 0.45}.get(classification, 1.0)),
        novelty_score=min(1.0, _mean([(item.novelty_score, weight) for _, item, weight in biological])),
        noise_score=noise_score,
        quality=max(item.quality for _, item, _ in biological),
        global_matches=_pool_matches([(item.global_matches, weight) for _, item, weight in biological]),
        zero_shot_hints=_pool_matches([(item.zero_shot_hints, weight) for _, item, weight in biological]),
        notes=notes,
        **image_metadata,
    )
    return pooled, weights_by_index, conflict, " ".join(notes)


def file_breakdown(filename: str, item: ModalityEvidence, weight_share: float) -> FileEvidence:
    region = max(item.regions, key=lambda region: region.confidence, default=None)
    return {
        "filename": filename,
        "modality": item.modality,
        "classification": item.classification,
        "confidence": item.confidence,
        "novelty_score": item.novelty_score,
        "noise_score": item.noise_score,
        "quality": item.quality,
        "weight_share": weight_share,
        "excluded_as_noise": item.classification == "noise",
        "top_candidate": item.candidates[0] if item.candidates else None,
        "global_top_match": max(item.global_matches or item.zero_shot_hints, key=lambda match: match.score, default=None),
        "region_box": region.box if region else None,
    }


def build_multi_summary(
    per_file: list[FileEvidence],
    within_conflicts: dict[Modality, bool],
    cross_conflict: bool,
    noise_filtered_count: int,
) -> dict:
    biological = [item for item in per_file if not item["excluded_as_noise"]]
    leads = {candidate.species for item in biological if (candidate := item["top_candidate"])}
    within_conflict = any(within_conflicts.values())
    status: AgreementStatus
    if not biological:
        status, note = "noise", "Every uploaded file was classified as background or noise."
    elif within_conflict or cross_conflict:
        status = "conflict"
        if within_conflict and cross_conflict:
            note = "Species evidence conflicts both within a modality and between audio and images."
        elif within_conflict:
            note = FILE_CONFLICT_NOTE
        else:
            note = "Audio and image evidence support different species; review per-file results."
    elif all(item["classification"] == "unknown" for item in biological):
        status, note = "unfamiliar", "The biological files produced unfamiliar signals without a confirmed species."
    elif (
        len(biological) > 1 and len(leads) == 1
        and all(item["classification"] == "known" and item["top_candidate"] for item in biological)
    ):
        status, note = "agree", "The contributing files rank the same local species first."
    else:
        status = "partial"
        note = (
            "Only one file contributed biological evidence."
            if len(biological) == 1
            else "Some files support a candidate, while others differ or remain uncertain."
        )
    return {
        "image_count": sum(item["modality"] == "image" for item in per_file),
        "audio_count": sum(item["modality"] == "audio" for item in per_file),
        "noise_filtered_count": noise_filtered_count,
        "within_modality_conflict": within_conflict,
        "cross_modality_conflict": cross_conflict,
        "agreement_status": status,
        "agreement_note": note,
        "per_file": [
            {
                **item,
                "top_candidate": item["top_candidate"].model_dump() if item["top_candidate"] else None,
                "global_top_match": item["global_top_match"].model_dump() if item["global_top_match"] else None,
            }
            for item in per_file
        ],
    }
