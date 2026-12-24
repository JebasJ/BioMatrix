"""Version switching, observer isolation and unfamiliar-species invariants."""

import json

import numpy as np
import pytest

from src import config
from src.curate_vision_v2 import DATA, SPECIES
from src.vision_bioclip import load_vision_bundle
from src.vision_zero_shot import load_index


@pytest.mark.parametrize("version,count", [("v1", 40), ("v2", 50)])
def test_version_and_vocabulary(monkeypatch, version, count):
    monkeypatch.setenv("BIOMATRIX_VISION_VERSION", version)
    if not config.vision_metrics_path().exists() or config.vision_version() != version:
        pytest.skip("Requires local trained artifacts")
    b = load_vision_bundle()
    assert len(b["classes"]) == count
    assert set(b["classifier"].classes_) == set(b["classes"]) | {"__empty__"}
    assert {"Panthera pardus", "Panthera leo"}.isdisjoint(b["classes"])
    assert b["known_text"].shape == (count, 768)
    np.testing.assert_allclose(np.linalg.norm(b["known_text"], axis=1), 1, atol=1e-5)
    if version == "v2":
        assert set(SPECIES) <= set(b["classes"])
        assert b["calibration"]["novelty_method"] == "eb_knn_hybrid"
    species, _, _ = load_index()
    flags = {r["scientific_name"]: r["in_trained_vision_vocab"] for r in species}
    assert flags["Axis axis"] == (version == "v2")
    assert not flags["Panthera pardus"]


def test_missing_v2_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VISION_V2", tmp_path)
    monkeypatch.setenv("BIOMATRIX_VISION_VERSION", "v2")
    assert config.vision_version() == "v1"
    assert config.vision_metrics_path() == config.MODELS / "bioclip2_metrics.json"


def test_observer_holdout():
    path = DATA / "manifest.jsonl"
    if not path.exists():
        pytest.skip("Requires downloaded extension")
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == len({r["obs_id"] for r in rows}) == len({r["sha256"] for r in rows})
    assert len({(r["user_id"], r["split"]) for r in rows}) == len({r["user_id"] for r in rows})
    for name in SPECIES:
        for split in ("validation", "test"):
            assert (
                len(
                    {
                        r["user_id"]
                        for r in rows
                        if r["scientific_name"] == name and r["split"] == split
                    }
                )
                >= 12
            )


def test_frozen_leopard_decisions():
    root = config.VISION_V2
    if not (root / "test.npz").exists():
        pytest.skip("Requires v2 scored splits")
    rows = list(
        map(json.loads, (config.PROCESSED / "bioclip2_index.jsonl").read_text().splitlines())
    )
    for split, count in (("validation", 10), ("test", 4)):
        with np.load(root / f"{split}.npz") as results:
            leopard = [
                i
                for i, idx in enumerate(results["indices"])
                if idx < len(rows) and "Panthera pardus" in rows[idx]["labels"]
            ]
            assert len(leopard) == count
            assert np.all(results["outcomes"][leopard] == "unknown")
