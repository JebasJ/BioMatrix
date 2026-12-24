"""Occurrence and regional weather context from collected public data."""

import csv
from collections import Counter, defaultdict
from functools import lru_cache
from math import asin, cos, radians, sin, sqrt

import numpy as np

from .config import DATA
from .prepare import as_float, canonical


def distance_km(lat1, lon1, lat2, lon2):
    a = (
        sin(radians(lat2 - lat1) / 2) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(radians(lon2 - lon1) / 2) ** 2
    )
    return 6371 * 2 * asin(sqrt(min(1, a)))


@lru_cache(maxsize=1)
def occurrence_index():
    results = defaultdict(list)
    source = DATA / "GBIF/occurrences.csv"
    if not source.exists():
        return results
    with source.open(newline="") as handle:
        for row in csv.DictReader(handle):
            lat, lon = (
                as_float(row["decimalLatitude"]),
                as_float(row["decimalLongitude"]),
            )
            if row["species"] and lat is not None and lon is not None:
                results[canonical(row["species"])].append(
                    {
                        "latitude": lat,
                        "longitude": lon,
                        "date": row["eventDate"][:10],
                        "id": row["key"],
                    }
                )
    return results


@lru_cache(maxsize=1)
def weather_index():
    source = DATA / "Weather/western_ghats_weather.csv"
    if not source.exists():
        return {}
    with source.open(newline="") as handle:
        return {row["time"]: row for row in csv.DictReader(handle)}


def context_for(species, latitude=None, longitude=None, timestamp=None):
    index = occurrence_index()
    context = []
    for name in species[:5]:
        records = index.get(name, [])
        nearby = None
        if latitude is not None and longitude is not None:
            nearby = sum(
                distance_km(latitude, longitude, r["latitude"], r["longitude"]) <= 100
                for r in records
            )
        context.append(
            {
                "type": "occurrence",
                "species": name,
                "reference_records": len(records),
                "within_100km": nearby,
                "source": "GBIF regional occurrence sample",
                "interpretation": (
                    "Nearby occurrence records provide supporting geographic evidence."
                    if nearby
                    else "Regional reference records exist; precise geographic plausibility remains uncertain."
                    if records
                    else "No matching records in the collected regional reference sample; geographic plausibility is undetermined."
                ),
            }
        )
    if (
        timestamp
        and latitude is not None
        and longitude is not None
        and distance_km(latitude, longitude, 10.3, 77.2) < 100
    ):
        row = weather_index().get(timestamp[:10])
        if row:
            context.append(
                {
                    "type": "weather",
                    "source": "ERA5 regional reanalysis",
                    "location_precision": "regional (10.3, 77.2)",
                    **row,
                }
            )
    return context


def overview():
    index = occurrence_index()
    all_records = [
        (name, record) for name, records in index.items() for record in records
    ]
    years = Counter(record["date"][:4] for _, record in all_records if record["date"])
    grid = defaultdict(Counter)
    for name, r in all_records:
        grid[(round(r["latitude"], 1), round(r["longitude"], 1))][name] += 1
    points = [
        {
            "latitude": lat,
            "longitude": lon,
            "count": sum(species.values()),
            "richness": len(species),
        }
        for (lat, lon), species in grid.items()
    ]
    weather = list(weather_index().values())
    # Regional acoustic detection richness per day; this is a descriptive association, not an abundance proxy.
    daily = defaultdict(set)
    source_path = DATA / "Western_Ghats/collected_annotations.csv"
    if source_path.exists():
        with source_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                raw = row["Filename"].split("_")[-2]
                day = raw[:4] + "-" + raw[4:6] + "-" + raw[6:8]
                daily[day].add(row["Species eBird Code"])
    matched = [
        (len(species), weather_index()[day])
        for day, species in daily.items()
        if day in weather_index()
    ]
    correlations = []
    for variable in (
        "temperature_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_max",
        "relative_humidity_2m_mean",
    ):
        pairs = [(richness, as_float(row.get(variable))) for richness, row in matched]
        pairs = [pair for pair in pairs if pair[1] is not None]
        if (
            len(pairs) > 4
            and np.std([pair[0] for pair in pairs]) > 0
            and np.std([pair[1] for pair in pairs]) > 0
        ):
            correlations.append(
                {
                    "weather_variable": variable,
                    "pearson_r": float(np.corrcoef(np.array(pairs).T)[0, 1]),
                    "recording_days": len(pairs),
                }
            )
    return {
        "occurrences": len(all_records),
        "species": len(index),
        "points": points,
        "species_counts": [
            {"species": name, "count": len(records)}
            for name, records in sorted(index.items(), key=lambda pair: -len(pair[1]))
        ],
        "years": [
            {"year": year, "count": count} for year, count in sorted(years.items())
        ],
        "weather": weather[::7],
        "weather_days": len(weather),
        "acoustic_weather_correlations": correlations,
        "scope": "Public occurrence sample in western and southern India; counts reflect records, with variable survey effort.",
    }
