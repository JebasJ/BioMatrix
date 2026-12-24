"""Exercise Space routing and dataset-free API behavior."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src import api, ecology, prepare


@pytest.fixture
def space(tmp_path, monkeypatch):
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


def test_invalid_manifest_still_raises(space):
    api.PROCESSED.mkdir(parents=True)
    (api.PROCESSED / "manifest.jsonl").write_text("invalid JSON")
    with pytest.raises(ValidationError):
        api.manifest_map()
