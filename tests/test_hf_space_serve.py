"""Exercise Space routing and dataset-free API behavior."""

import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from src import api, ecology, prepare


@pytest.fixture
def space(tmp_path, monkeypatch):
    monkeypatch.delenv("BIOMATRIX_MEDIA_ROOT", raising=False)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "PROCESSED", tmp_path / "data/processed")
    monkeypatch.setattr(prepare, "PROCESSED", api.PROCESSED)
    monkeypatch.setattr(ecology, "DATA", tmp_path / "data")
    monkeypatch.setenv("BIOMATRIX_SERVE_FRONTEND_DIST", "1")
    for lookup in (api.manifest_map, ecology.occurrence_index, ecology.weather_index):
        lookup.cache_clear()
    with TestClient(api.app) as client:
        yield client
    for lookup in (api.manifest_map, ecology.occurrence_index, ecology.weather_index):
        lookup.cache_clear()


def test_space_frontend_routing(space, tmp_path, monkeypatch):
    dist = tmp_path / "frontend/dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>Vite application</html>")
    (dist / "assets/app.js").write_text("console.log('BioMatrix');")
    (tmp_path / "private.txt").write_text("private")
    (dist / "escape.txt").symlink_to(tmp_path / "private.txt")

    assert space.get("/").text == "<html>Vite application</html>"
    assert space.head("/").status_code == 200
    assert space.get("/assets/app.js").text == "console.log('BioMatrix');"
    assert space.get("/atlas/peafowl/").text == "<html>Vite application</html>"
    for route in ("/missing.js", "/%2e%2e/%2e%2e/private.txt", "/escape.txt"):
        assert space.get(route).status_code == 404
    assert space.get("/api/health").json()["status"] == "ok"
    assert space.get("/api/missing").status_code == 404
    assert space.get("/static/missing").status_code == 404
    assert space.get("/openapi.json").json()["info"]["title"] == api.app.title
    assert "Swagger UI" in space.get("/docs").text
    assert "ReDoc" in space.get("/redoc").text

    monkeypatch.delenv("BIOMATRIX_SERVE_FRONTEND_DIST")
    assert space.get("/").text == (api.DASHBOARD / "index.html").read_text()
    assert space.get("/atlas/peafowl/").status_code == 404


def test_missing_dataset(space):
    assert api.manifest_map() == {}
    assert space.get("/").text == (api.DASHBOARD / "index.html").read_text()
    assert space.get("/api/samples").json() == []
    assert space.get("/api/sample/unavailable").status_code == 404
    assert space.get("/api/summary").json()["audit"] == {}
    assert space.get("/api/ecology").json()["occurrences"] == 0


def test_media_root_fallback(space, tmp_path, monkeypatch):
    media_root = tmp_path / "external"
    media_root.mkdir()
    monkeypatch.setenv("BIOMATRIX_MEDIA_ROOT", str(media_root))
    Image.new("RGB", (2, 2), "green").save(media_root / "image.jpg")
    sf.write(media_root / "audio.wav", np.zeros(3200), 32000, subtype="PCM_16")
    records = [
        {"id": identifier, "modality": modality, "source": "test", "path": path,
         "group_id": identifier, "split": "test", "kind": "known"}
        for identifier, modality, path in (
            ("image", "image", "image.jpg"),
            ("audio", "audio", "audio.wav"),
            ("escape", "image", "../escape.jpg"),
        )
    ]
    (media_root / "manifest.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    (tmp_path / "escape.jpg").write_bytes(b"outside")

    samples = space.get("/api/samples").json()
    assert {item["id"] for item in samples} >= {"image", "audio"}
    for identifier in ("image", "audio"):
        response = space.get(f"/api/sample/{identifier}")
        assert response.status_code == 200
        assert "path" not in response.json()
    image = space.get("/api/media/image")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert image.content == (media_root / "image.jpg").read_bytes()
    audio = space.get("/api/media/audio")
    assert audio.status_code == 200
    assert audio.headers["content-type"] == "audio/wav"
    assert audio.content.startswith(b"RIFF") and audio.content[8:12] == b"WAVE"
    assert space.get("/api/media/escape").status_code == 404


def test_invalid_manifest_still_raises(space):
    api.PROCESSED.mkdir(parents=True)
    (api.PROCESSED / "manifest.jsonl").write_text("invalid JSON")
    with pytest.raises(ValidationError):
        api.manifest_map()
