"""Explain the actual fusion decision and replay alternatives without a second model pass."""

from collections import Counter

from .confidence import calibrated_lead
from .config import PRODUCTION_AUDIO
from .context_checks import evaluate_context_checks
from .fusion import GATE, decisive, fuse


def lead(item):
    return item.candidates[0].species if item.candidates else None


def sensor_reason(item, models):
    """Describe thresholds only when the active classifier actually used them."""
    if models is None:
        return None
    if item.modality == "audio":
        if len(item.segments) > 1:
            counts = Counter(s.classification for s in item.segments)
            return (
                "Window decisions include "
                + ", ".join(f"{n} {kind}" for kind, n in sorted(counts.items()))
                + "."
            )
        if item.quality < 0.025:
            return "Very low signal quality triggered the silence check."
        if models.audio_variant == "reference_review":
            return next((n for n in item.notes if n.startswith("Reference review ")), None)
        if models.audio_variant == "clean_hybrid":
            cal = models.transfer["calibration"]
            threshold = cal["noise_threshold"]
            if item.noise_score >= threshold:
                return f"The background score of {item.noise_score:.3f} reached the {threshold:.3f} cutoff."
            return "Mapped BirdNET species score and outside-animal margin guided the clean hybrid open-set decision."
        if models.audio_variant not in ("baseline", "guarded_birdnet", PRODUCTION_AUDIO):
            return None
        cal = (
            models.transfer["calibration"]
            if models.birdnet is not None
            else models.audio_calibration
        )
    else:
        cal = models.vision_calibration
    threshold = cal["noise_threshold"]
    if item.noise_score >= threshold:
        if item.regions and item.classification == "ambiguous":
            return "Animal regions were detected despite the empty-frame score. Inspect the boxes."
        return f"The background score of {item.noise_score:.3f} reached the {threshold:.3f} cutoff."
    low = cal["novelty_threshold"] - cal["ambiguous_margin"]
    high = cal["novelty_threshold"] + cal["ambiguous_margin"]
    if item.modality == "image" and item.quality < 0.08 and item.novelty_score <= low:
        return "Image quality fell below the identification threshold."
    return f"Novelty was {item.novelty_score:.3f}. The uncertain range is {low:.3f} to {high:.3f}."


def sensor_report(item, models):
    top = item.candidates[0].confidence if item.candidates else None
    second = item.candidates[1].confidence if len(item.candidates) > 1 else None
    displayed_gap = top - second if second is not None else None
    minimum, margin = GATE[:2] if item.modality == "audio" else GATE[2:]
    result = {
        "modality": item.modality,
        "classification": item.classification,
        "candidate": lead(item),
        "score": top,
        "gap": displayed_gap,
        "passes_gate": decisive(item, minimum, margin),
        "decision_evidence": sensor_reason(item, models),
        "calibration": calibrated_lead(item, models),
    }
    if item.decision_margin is not None:
        result["decision_margin"] = item.decision_margin
    # Point to evidence that can be inspected directly. A high score alone cannot
    # establish which frequency or pixel caused the network's prediction.
    if item.segments:

        def relevance(segment):
            if item.classification == "noise":
                return segment.noise_score
            if item.classification == "unknown":
                return segment.novelty_score
            return max(
                (c.confidence for c in segment.candidates if c.species == lead(item)), default=0
            )

        matching = [s for s in item.segments if s.classification == item.classification]
        if item.classification == "ambiguous":
            matching = matching or [s for s in item.segments if s.classification != "noise"]
        best = max(matching or item.segments, key=relevance)
        result["inspect_window"] = {
            "start": best.start,
            "end": best.end,
            "classification": best.classification,
        }
    if item.regions:
        result["region_count"] = len(item.regions)
    return result


def decision(prediction, trace):
    kind = prediction.classification
    if kind == "noise":
        return (
            "Every available sensor flagged background noise or an empty frame.",
            "Check the microphone or camera and collect another observation.",
        )
    if prediction.conflict:
        return (
            "The sensors disagree on the species. The system withheld identification.",
            "Verify that the recording and photo came from the same event, then review each separately.",
        )
    if kind == "unknown":
        return (
            "The available evidence triggered the unfamiliarity check. A proposed name is only a comparison.",
            "Compare this observation with other surveys and ask a specialist to review recurring matches.",
        )
    if trace["weak_known"]:
        return (
            "Audio evidence was too weak to resolve the uncertain image.",
            "Obtain a clearer recording or a second camera view.",
        )
    if kind == "ambiguous":
        return (
            "The evidence is inconclusive. No species was accepted.",
            "Inspect competing candidates and collect another observation before assigning a species.",
        )
    if trace["vision_led"]:
        return (
            "The image led because it passed the fusion checks for identification, score, margin and quality. The audio fell short.",
            "Verify the leading image candidate and review the audio separately for other calls.",
        )
    if trace["resolved"]:
        return (
            "A confident species match carried substantially more weight than the unfamiliar signal.",
            "Review the unfamiliar signal separately for a possible second animal.",
        )
    voters = [m for m in prediction.modalities if m.classification == "known"]
    if len(voters) > 1 and len({lead(m) for m in voters}) == 1 and lead(voters[0]):
        return (
            "Both sensors ranked the same species first before location adjustment.",
            "Check the call and image against a reference for the leading species.",
        )
    if not prediction.candidates:
        return (
            "The sensor passed the known-class check but no species cleared the display threshold.",
            "Collect a better sample before naming a species.",
        )
    if len(voters) == 1:
        name = "audio" if voters[0].modality == "audio" else "image"
        return (
            f"The {name} passed the known-class check.",
            "Compare the leading candidate with a trusted reference before confirming the record.",
        )
    return (
        "The combined evidence passed the known-class check with different leading candidates.",
        "Check both candidate lists for overlapping calls or multiple animals.",
    )


def investigate(evidence, latitude=None, longitude=None, timestamp=None, *, models=None, weather=None):
    trace = {}
    prediction = fuse(evidence, latitude, longitude, timestamp, trace=trace)
    reason, follow_up = decision(prediction, trace)
    sensors = [sensor_report(item, models) for item in evidence]
    for sensor in sensors:
        sensor["initial_weight"] = trace["weights"].get(sensor["modality"], 0)
    alternatives = []
    if len(evidence) == 2:
        for item in evidence:
            single = fuse([item], latitude, longitude, timestamp)
            alternatives.append(
                {
                    "using": item.modality,
                    "classification": single.classification,
                    "candidate": lead(single),
                    "decision_changed": single.classification != prediction.classification,
                    "leader_changed": lead(single) != lead(prediction),
                }
            )
    before = trace["before_geography"]
    previous = before[0][0] if before else None
    geographic = {
        "leader_without_location": previous,
        "leader_changed": previous != lead(prediction),
        "adjustments": [
            {"species": c.species, "before": score, "after": c.confidence}
            for c in prediction.candidates
            for name, score in before
            if c.species == name and c.confidence != score
        ],
    }
    limits = []
    if len(evidence) == 1:
        missing = "image" if evidence[0].modality == "audio" else "audio"
        limits.append(f"No {missing} evidence was provided.")
    if any(item.classification == "unknown" for item in evidence):
        limits.append(
            "An unfamiliar signal can come from background interference or a species outside the local reference set."
        )
    if any(item.quality < 0.2 for item in evidence):
        limits.append("At least one sensor has low signal quality.")
    if any(sensor["calibration"] for sensor in sensors):
        limits.append("Verify the audio candidate independently before recording its presence.")
    if any(len(item.regions) > 1 for item in evidence):
        limits.append("Multiple regions were detected. Inspect each crop separately.")
    if lead(prediction):
        location = next(
            (r for r in prediction.ecological_context if r.get("species") == lead(prediction)), {}
        )
        nearby = location.get("within_100km")
        if nearby is None:
            limits.append("Coordinates were unavailable for a local occurrence check.")
        elif nearby:
            unit = "record" if nearby == 1 else "records"
            limits.append(
                f"The regional sample includes {nearby} {unit} within 100 km for the lead. Presence at this site remains unconfirmed."
            )
        else:
            limits.append(
                "The regional sample has no records for the lead within 100 km. Local presence is still possible."
            )
    if any(r.get("type") == "weather" for r in prediction.ecological_context):
        limits.append("Regional weather is shown for context only.")
    return prediction, {
        "reason": reason,
        "next_check": follow_up,
        "limitations": limits,
        "sensors": sensors,
        "image_ranking_preferred": trace["image_ranked"],
        "single_sensor_replays": alternatives,
        "geography": geographic,
        "context_checks": evaluate_context_checks(prediction, latitude, longitude, timestamp, weather=weather),
        "priority_terms": trace["priority_terms"],
    }
