"""Context checks explain field conditions without touching model decisions."""

import json
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import api
from src.context_checks import evaluate_context_checks
from src.investigation import investigate
from src.schemas import Candidate, ModalityEvidence, Prediction


def evidence(modality="image", classification="known"):
    return ModalityEvidence(
        modality=modality,
        classification=classification,
        candidates=[Candidate(species="Pavo cristatus", confidence=0.87, modalities=[modality])],
        confidence=0.87,
        novelty_score=0.1,
        noise_score=0.1,
        quality=0.9,
    )


def prediction(species="Pavo cristatus", *, modality="image", classification="known", context=()):
    sensor = evidence(modality, classification)
    return Prediction(
        classification=classification,
        candidates=[sensor.candidates[0].model_copy(update={"species": species})],
        confidence=0.87,
        novelty_score=0.1,
        noise_score=0.1,
        investigation_priority=0.1,
        modalities=[sensor],
        ecological_context=list(context),
        explanation="Test observation",
    )


def checks(report, *args, **kwargs):
    return {item["id"]: item for item in evaluate_context_checks(report, *args, **kwargs)}


@pytest.mark.parametrize(
    ("nearby", "total", "coords", "status", "summary"),
    [
        (14, 20, (11.41, 76.695), "supported", "14 regional records within 100 km"),
        (0, 20, (11.41, 76.695), "caution", "No regional records within 100 km"),
        (0, 0, (11.41, 76.695), "unknown", "No regional reference records"),
        (14, 20, (None, 76.695), "unknown", "Observation coordinates unavailable"),
    ],
)
def test_regional_range(nearby, total, coords, status, summary):
    occurrence = {
        "type": "occurrence", "species": "Pavo cristatus",
        "within_100km": nearby, "reference_records": total,
    }
    result = checks(prediction(context=[occurrence]), *coords)["geography"]
    assert result["status"] == status
    assert result["summary"].startswith(summary)


@pytest.mark.parametrize(
    ("species", "clock", "status"),
    [
        ("Hystrix brachyura", "12:00", "caution"),
        ("Hystrix brachyura", "22:00", "supported"),
        ("Hystrix brachyura", "07:59", "supported"),
        ("Pavo cristatus", "23:00", "caution"),
        ("Pavo cristatus", "09:00", "supported"),
        ("Pavo cristatus", "19:59", "supported"),
        ("Pavo cristatus", "20:00", "caution"),
        ("Elephas maximus", "23:00", "supported"),
        ("Pavo cristatus", "25:00", "unknown"),
        ("Pavo cristatus", None, "unknown"),
        ("Unlisted species", "12:00", "unknown"),
    ],
)
def test_activity_time(species, clock, status):
    timestamp = f"2026-12-24T{clock}" if clock else None
    result = checks(prediction(species), timestamp=timestamp)["activity_time"]
    assert result["status"] == status
    if status != "unknown":
        assert clock in result["summary"]


@pytest.mark.parametrize(
    ("weather", "modality", "status"),
    [
        ({"wind_speed_kmh": 20}, "audio", "caution"),
        ({"wind_speed_kmh": 20}, "image", "supported"),
        ({"precipitation_mm": 0.1}, "audio", "caution"),
        ({"rain_mm": 0.1}, "audio", "caution"),
        ({"wind_speed_kmh": 5.2, "precipitation_mm": 0}, "audio", "supported"),
        (None, "audio", "unknown"),
    ],
)
def test_weather_and_acoustics(weather, modality, status):
    result = checks(prediction(modality=modality), weather=weather)
    assert result["weather_signal"]["status"] == status
    assert "elevation" not in result


def test_regional_weather_fallback_and_manual_override():
    regional = {
        "type": "weather", "source": "ERA5 regional reanalysis",
        "temperature_2m_mean": "19.3", "relative_humidity_2m_mean": "62",
        "wind_speed_10m_max": "22.5", "precipitation_sum": "0",
    }
    report = prediction(modality="audio", classification="noise", context=[regional])
    regional_result = checks(report)["weather_signal"]
    assert regional_result["status"] == "caution"
    assert "likely contributor" in regional_result["detail"]
    assert regional_result["source"] == "ERA5 regional reanalysis"
    assert "22.5 km/h wind" in regional_result["detail"]

    supplied = checks(report, weather={
        "wind_speed_kmh": 5.2, "elevation_m": 2235, "cloud_cover_pct": 85,
        "surface_pressure_hpa": 775, "uv_index_max": 7.2, "source": "Open-Meteo",
    })
    assert supplied["weather_signal"]["status"] == "supported"
    assert supplied["weather_signal"]["detail"] == "85% cloud cover · 775 hPa pressure · 7.2\u00a0UV\u00a0max"
    assert supplied["elevation"]["summary"] == "Site elevation 2,235 m"
    assert supplied["elevation"]["source"] == "Open-Meteo"


def test_weather_preserves_serialized_prediction():
    sensors = [evidence("image"), evidence("audio")]
    baseline, old_review = investigate(sensors)
    annotated, new_review = investigate(sensors, weather={"wind_speed_kmh": 25})
    assert annotated.model_dump_json().encode() == baseline.model_dump_json().encode()
    assert old_review["limitations"] == new_review["limitations"]
    assert new_review["context_checks"][2]["status"] == "caution"


@pytest.fixture
def client(monkeypatch):
    class Models:
        vision_calibration = {"noise_threshold": 0.8, "novelty_threshold": 0.65, "ambiguous_margin": 0.1}

        def analyze_image(self, image, **kwargs):
            return evidence()

    monkeypatch.setattr(api, "get_models", Models)
    return TestClient(api.app)


def image_upload(field):
    image = BytesIO()
    Image.new("RGB", (4, 4)).save(image, format="PNG")
    return {field: ("peafowl.png", image.getvalue(), "image/png")}


@pytest.mark.parametrize(("suffix", "field"), [("", "image"), ("/multi", "images")])
def test_analyze_accepts_context_weather(client, suffix, field):
    data = {
        "context_weather": json.dumps({
            "elevation_m": 2235, "wind_speed_kmh": 7, "rain_mm": 0, "extra": "discard",
        }),
        "use_adaption": "false",
    }
    response = client.post(f"/api/analyze{suffix}", files=image_upload(field), data=data)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["investigation"]["context_checks"][-1]["summary"] == "Site elevation 2,235 m"
    assert api._parse_context_weather(data["context_weather"]) == {
        "elevation_m": 2235, "wind_speed_kmh": 7, "rain_mm": 0,
    }
    if suffix:
        assert "1 image and 0 audio clips" in report["prediction"]["explanation"]


@pytest.mark.parametrize("raw", ["{", "[]", "null", '{"wind_speed_kmh": NaN}', '{"humidity_pct": 120}', '{"rain_mm": true}'])
def test_analyze_rejects_invalid_context_weather(client, raw):
    response = client.post(
        "/api/analyze", files=image_upload("image"), data={"context_weather": raw},
    )
    assert response.status_code == 422, response.text
    assert "context_weather" in response.json()["detail"]
