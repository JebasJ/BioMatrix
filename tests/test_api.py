"""API checks; model tests skip when trained artifacts are missing."""

import pytest
from fastapi.testclient import TestClient

from src.config import MODELS, PROCESSED

pytestmark = pytest.mark.skipif(
    not (PROCESSED / "manifest.jsonl").exists(), reason="Prepare datasets first"
)


def test_catalog_and_empty_request():
    from src.api import app

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/summary").status_code == 200
    assert client.get("/api/discovery").status_code == 200
    assert client.get("/api/ecology").json()["occurrences"] == 3000
    assert client.post("/api/analyze", data={"use_adaption": "false"}).status_code == 400
    assert client.get("/api/sample/nonexistent").status_code == 404


@pytest.mark.skipif(
    not (MODELS / "audio.pt").exists() or not (MODELS / "vision.joblib").exists(),
    reason="Train models first",
)
def test_real_audio_image_and_combined():
    from urllib.parse import quote

    from src.api import app

    client = TestClient(app)
    a = client.get(
        "/api/samples", params={"modality": "audio", "kind": "known", "limit": 1}
    ).json()[0]
    i = client.get(
        "/api/samples", params={"modality": "image", "kind": "known", "limit": 1}
    ).json()[0]
    assert (
        client.get("/api/media/" + quote(a["id"], safe=""))
        .headers["content-type"]
        .startswith("audio/wav")
    )
    assert client.get("/api/media/" + quote(i["id"], safe="")).status_code == 200
    for data in (
        {"audio_sample": a["id"]},
        {"image_sample": i["id"]},
        {"audio_sample": a["id"], "image_sample": i["id"]},
    ):
        r = client.post(
            "/api/analyze",
            data={**data, "use_adaption": "false", "sensitivity": str(len(data) == 2)},
        )
        assert r.status_code == 200, r.text
        payload = r.json()
        assert payload["prediction"]["classification"] in {
            "known",
            "unknown",
            "noise",
            "ambiguous",
        }
        assert len(payload["prediction"]["modalities"]) == len(data)
        report = payload["investigation"]
        assert len(report["sensors"]) == len(data)
        assert report["next_check"] and report["reason"]
        assert len(report["single_sensor_replays"]) == (2 if len(data) == 2 else 0)
        assert sum(report["priority_terms"].values()) == pytest.approx(
            payload["prediction"]["investigation_priority"]
        )
        if len(data) == 2:
            assert any("simulated" in note for note in report["limitations"])
            assert len(report["sensors"][0]["sensitivity"]["drops"]) == 8
            assert len(report["sensors"][1]["sensitivity"]["drops"]) == 16
        else:
            assert "sensitivity" not in report["sensors"][0]
        if "audio_sample" in data:
            assert payload["visualization"]["spectrogram"]
    invalid = client.post(
        "/api/analyze",
        files={"audio": ("bad.wav", b"not audio", "audio/wav")},
        data={"use_adaption": "false"},
    )
    assert invalid.status_code in (400, 422), invalid.text
