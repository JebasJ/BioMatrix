"""Deterministic ecological checks for an already evaluated observation."""

import json
import re
from datetime import datetime, time
from functools import lru_cache
from math import isfinite

from .config import ROOT
from .schemas import Prediction

WEATHER_BOUNDS = {
    "temperature_c": (-100, 70),
    "humidity_pct": (0, 100),
    "wind_speed_kmh": (0, 500),
    "precipitation_mm": (0, 3000),
    "cloud_cover_pct": (0, 100),
    "rain_mm": (0, 3000),
    "surface_pressure_hpa": (200, 1200),
    "uv_index_max": (0, 30),
    "elevation_m": (-500, 9000),
}

ERA5_FIELDS = {
    "temperature_c": "temperature_2m_mean",
    "humidity_pct": "relative_humidity_2m_mean",
    "wind_speed_kmh": "wind_speed_10m_max",
    "precipitation_mm": "precipitation_sum",
}


def _name_key(name):
    return " ".join(name.lower().split())


@lru_cache(maxsize=1)
def _species_activity():
    path = ROOT / "frontend/public/data/species_atlas.json"
    try:
        atlas = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        _name_key(item["scientific_name"]): {
            "activity": (item.get("field_signs") or {}).get("activity"),
            "common_name": item.get("common_name"),
        }
        for item in atlas["species"]
    }


def _check(id, label, status, summary, source, detail=None):
    return dict(id=id, label=label, status=status, summary=summary, detail=detail, source=source)


def _geography(occurrence, latitude, longitude):
    key = ("geography", "Regional range")
    source = "GBIF sample"
    if latitude is None or longitude is None:
        return _check(*key, "unknown", "Observation coordinates unavailable", source)
    nearby = occurrence.get("within_100km")
    if nearby is None or occurrence.get("reference_records") == 0:
        return _check(*key, "unknown", "No regional reference records for the lead species", source)
    if nearby > 0:
        unit = "record" if nearby == 1 else "records"
        return _check(*key, "supported", f"{nearby:,} regional {unit} within 100 km", source)
    return _check(
        *key, "caution", "No regional records within 100 km", source,
        "Out-of-range sighting or lookalike candidate — verify manually.",
    )


def _observation_time(timestamp):
    if not timestamp:
        return None
    try:
        if re.match(r"^\d{2}:\d{2}", timestamp):
            return time.fromisoformat(timestamp)
        if re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", timestamp):
            return datetime.fromisoformat(timestamp).time()
    except ValueError:
        pass
    return None


def _activity_time(species, timestamp):
    key = ("activity_time", "Time & activity")
    source = "Species atlas"
    observed = _observation_time(timestamp)
    if observed is None:
        return _check(*key, "unknown", "Observation time unavailable", source)
    activity = (_species_activity().get(species, {}).get("activity") or "").strip()
    if not activity:
        return _check(*key, "unknown", "No activity pattern recorded for the lead species", source)
    patterns = set(re.findall(r"\b(?:nocturnal|diurnal|crepuscular|cathemeral)\b", activity.lower()))
    if not patterns:
        return _check(*key, "unknown", "Activity timing unspecified in the atlas", source, activity)

    hour = observed.hour
    twilight = 5 <= hour < 7 or 17 <= hour < 20
    if "cathemeral" in patterns or {"diurnal", "nocturnal"} <= patterns:
        description = "cathemeral" if "cathemeral" in patterns else "active by day and night"
        aligned = True
    elif "diurnal" in patterns:
        description, aligned = "primarily diurnal", 5 <= hour < 20
    elif "nocturnal" in patterns:
        description, aligned = "nocturnal", not 8 <= hour < 17
    else:
        description, aligned = "crepuscular", twilight
    summary = f"Recorded as {description}; sighting logged at {observed:%H:%M}"
    return _check(*key, "supported" if aligned else "caution", summary, source, activity)


def _number(value):
    # ERA5 CSV values arrive as strings. Missing values stay missing.
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _weather_checks(prediction, weather, regional):
    key = ("weather_signal", "Weather & acoustics")
    if weather:
        source = weather.get("source") or "Provided weather"
    else:
        weather = {field: regional.get(column) for field, column in ERA5_FIELDS.items()}
        source = regional.get("source", "ERA5 regional reanalysis")
    values = {
        field: number
        for field in WEATHER_BOUNDS
        if (number := _number(weather.get(field))) is not None
    }
    current = [
        f"{values[field]:g}{unit}"
        for field, unit in (
            ("temperature_c", "°C"), ("humidity_pct", "% humidity"),
            ("wind_speed_kmh", " km/h wind"), ("precipitation_mm", " mm precip"),
        )
        if field in values
    ]
    extra = [
        f"{values[field]:g}{unit}"
        for field, unit in (
            ("cloud_cover_pct", "% cloud cover"), ("rain_mm", " mm rain"),
            ("surface_pressure_hpa", " hPa pressure"), ("uv_index_max", "\u00a0UV\u00a0max"),
        )
        if field in values
    ]
    audio = next((item for item in prediction.modalities if item.modality == "audio"), None)
    interference = (
        values.get("wind_speed_kmh", 0) >= 20
        or values.get("precipitation_mm", 0) > 0
        or values.get("rain_mm", 0) > 0
    )
    metrics = current + extra
    if audio and interference:
        if audio.classification == "noise":
            metrics.insert(0, "Wind or rain is a likely contributor to the background noise.")
        signal = _check(
            *key, "caution", "High wind or rain may mask acoustic calls", source, " · ".join(metrics),
        )
    elif not metrics:
        signal = _check(
            *key, "unknown", "Weather data unavailable", source if regional or values else "Weather data",
        )
    else:
        signal = _check(
            *key, "supported", " · ".join(current or extra), source,
            " · ".join(extra) if current and extra else None,
        )
    checks = [signal]
    if "elevation_m" in values:
        checks.append(_check(
            "elevation", "Site elevation", "supported",
            f"Site elevation {values['elevation_m']:,.0f} m",
            "Open-Meteo" if source == "Open-Meteo current conditions" else source,
        ))
    return checks


def evaluate_context_checks(prediction: Prediction, latitude=None, longitude=None, timestamp=None, weather=None) -> list[dict]:
    """Describe relevant field context without modifying model evidence or verdicts."""
    species = _name_key(prediction.candidates[0].species) if prediction.candidates else None
    occurrence = next(
        (row for row in prediction.ecological_context
         if row.get("type") == "occurrence" and _name_key(row.get("species", "")) == species),
        {},
    )
    regional = next((row for row in prediction.ecological_context if row.get("type") == "weather"), {})
    return [
        _geography(occurrence, latitude, longitude),
        _activity_time(species, timestamp),
        *_weather_checks(prediction, weather, regional),
    ]
