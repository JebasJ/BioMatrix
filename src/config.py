"""Paths and shared runtime settings."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
DASHBOARD = ROOT / "dashboard"
SAMPLE_RATE = 16_000
WINDOW_SECONDS = 4.0
SEED = 2026
PRODUCTION_AUDIO = "clean_hybrid"

EXT_MODELS = Path(os.getenv("BIOMATRIX_EXT_MODELS") or "/mnt/hdd2/BioMatrix/models")
_local_v2 = MODELS / "bioclip2_v2"
VISION_V2 = Path(os.environ["BIOMATRIX_VISION_V2"]) if os.getenv("BIOMATRIX_VISION_V2") else (
    _local_v2 if (_local_v2 / "classifier.joblib").is_file() else EXT_MODELS / "bioclip2_v2"
)


def vision_version():
    """Select once at process startup in production. Allow portable v1 deployments."""
    import os

    version = os.getenv("BIOMATRIX_VISION_VERSION", "v2")
    if version not in ("v1", "v2"):
        raise ValueError("BIOMATRIX_VISION_VERSION must be v1 or v2")
    if version == "v2" and all(
        (VISION_V2 / f).is_file() for f in ("classifier.joblib", "metrics.json")
    ):
        return "v2"
    return "v1"


def vision_metrics_path(prefix="bioclip2"):
    if prefix == "bioclip2" and vision_version() == "v2":
        return VISION_V2 / "metrics.json"
    return MODELS / f"{prefix}_metrics.json"
