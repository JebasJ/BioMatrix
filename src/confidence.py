"""Offline calibration of a single sensor's accepted, displayed first choice."""

import hashlib
import json
import math
from functools import lru_cache

from .config import MODELS

HEADS = {"audio": "birdnet_transfer.joblib", "image": "dino.joblib"}
CALIBRATION = MODELS / "species_confidence.json"


def logit(score):
    value = min(max(float(score), 1e-6), 1 - 1e-6)
    return math.log(value / (1 - value))


def estimate(score, mapping):
    value = mapping["slope"] * logit(score) + mapping["intercept"]
    return 1 / (1 + math.exp(-max(-60, min(value, 60))))


def fingerprint(modality):
    return hashlib.sha256((MODELS / HEADS[modality]).read_bytes()).hexdigest()


@lru_cache(maxsize=4)
def load_mapping(modality, variant="baseline"):
    if not CALIBRATION.is_file() or not (MODELS / HEADS[modality]).is_file():
        return None
    try:
        key = "clean_hybrid" if (modality == "audio" and variant == "clean_hybrid") else modality
        data = json.loads(CALIBRATION.read_text())
        if key not in data:
            return None
        entry = data[key]
        if (
            entry["passed_validation"] is True
            and entry["head_sha256"] == fingerprint(modality)
            and all(math.isfinite(entry[k]) for k in ("slope", "intercept"))
            and entry["slope"] > 0
            and 0 < entry["groups"] <= entry["examples"]
        ):
            if key == "clean_hybrid":
                from .clean_pipeline import CLEAN_HYBRID_BN

                expected_pol = hashlib.sha256(
                    json.dumps(CLEAN_HYBRID_BN._asdict(), sort_keys=True).encode()
                ).hexdigest()
                if entry.get("policy_sha256") != expected_pol:
                    return None
            return entry
    except (KeyError, TypeError, ValueError, OSError):
        # Optional calibration must never block an otherwise usable prediction.
        return None
    return None


def calibrated_lead(item, models):
    """Only show the estimate for the same type of decision used during fitting."""
    if (
        item.modality != "audio"
        or item.classification != "known"
        or not item.candidates
        or models is None
    ):
        return None
    variant = getattr(models, "audio_variant", None)
    if (
        variant not in ("baseline", "clean_hybrid")
        or models.birdnet is None
        or len(item.segments) != 1
        or item.segments[0].classification != "known"
    ):
        return None
    first = item.candidates[0]
    if first.confidence != item.confidence:
        return None
    mapping = load_mapping(item.modality, variant=variant)
    if mapping is None:
        return None
    out = {
        "species": first.species,
        "estimated_correct": estimate(first.confidence, mapping),
        "validation_examples": mapping["examples"],
        "validation_groups": mapping["groups"],
    }
    if variant == "clean_hybrid":
        out["method"] = mapping.get("method", "temperature")
        out["site_shift_warning"] = (
            "Fitted strictly on clean_cal timing-verified recordings via zero-intercept temperature "
            "scaling; accuracy can still shift at unseen sites with different unfamiliar-species prevalence."
        )
    return out
