from io import BytesIO

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src import lab


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "KEY", tmp_path / "trainer.key")
    monkeypatch.setattr(lab, "vocabulary", lambda: {"image": ["Tiger"]})
    app = FastAPI()
    lab.attach(app)

    @app.middleware("http")
    async def member(request, call_next):
        request.state.member = "tester"
        return await call_next(request)

    return TestClient(app)


def test_sample_split_guard(client):
    buf = BytesIO()
    Image.new("RGB", (40, 40)).save(buf, "PNG")
    files = {"file": ("sample.png", buf.getvalue())}
    data = {"dataset": "field", "modality": "image", "expected": "Tiger", "purpose": "train"}
    assert client.post("/lab/sample", data=data, files=files).status_code == 200
    data["purpose"] = "test"
    assert client.post("/lab/sample", data=data, files=files).status_code == 409
    state = client.get("/lab/state").json()
    assert state["groups"][0]["scored"] == 0
    assert state["rows"][0]["member"] == "tester"


def test_training_access_and_validation(client):
    data = {"modality": "image", "epochs": 2}
    assert client.post("/lab/start", data=data).status_code == 403
    lab.KEY.write_text("test-key")
    assert client.post("/lab/start", data=data).status_code == 403
    headers = {"x-trainer": "test-key"}
    assert (
        client.post("/lab/start", data={**data, "dataset": "missing"}, headers=headers).status_code
        == 422
    )
    assert (
        client.post("/lab/start", data={**data, "epochs": 51}, headers=headers).status_code == 422
    )


def test_invalid_upload(client):
    data = {"dataset": "field", "modality": "image", "expected": "Tiger", "purpose": "train"}
    r = client.post("/lab/sample", data=data, files={"file": ("bad.jpg", b"bad")})
    assert r.status_code == 422
    assert client.get("/lab/state").json()["rows"] == []
