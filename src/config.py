"""Paths and shared runtime settings."""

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
