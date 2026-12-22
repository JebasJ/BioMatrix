"""Exercise the released synthetic mission without loading wildlife models."""

import csv
import shutil
from collections import Counter
from itertools import product

import numpy as np
import pytest
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from src import ghost_population as gp


@pytest.fixture(scope="module")
def release():
    if not gp.ROOT.exists():
        pytest.skip("Add the six organizer CSVs under data/ghost_population/")
    return gp.ROOT


@pytest.fixture(scope="module")
def dataset(release):
    return gp.load_data(release)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory, release):
    directory = tmp_path_factory.mktemp("ghost_population")
    summary, plans = gp.run(root=release, out=directory)
    return directory, summary, plans


def test_normalized_duplicates_and_conflicts(tmp_path):
    path = tmp_path / "mini.csv"
    path.write_text("site_id,reported_detection,model_score\n abc , True ,7.16%\nABC,1,7.16%\n")
    rows, q = gp.read_table(path, ("site_id",))
    assert q["duplicates"] == 1
    assert rows["ABC",]["model_score"] == pytest.approx(0.0716)
    assert [gp.parse("reported_detection", x) for x in ("0", "1", "false", "true")] == [0, 1, 0, 1]
    assert all(gp.parse("model_score", s) is None for s in ("", " na ", "NULL"))
    with path.open("a") as f:
        f.write("abc,0,7.16%\n")
    with pytest.raises(ValueError, match="Conflicting"):
        gp.read_table(path, ("site_id",))


def test_quality_and_coverage(dataset):
    tables, q, cal, blind, y = dataset
    assert [q[k]["unique"] for k in gp.KEYS] == [120, 10, 480, 5760, 57600, 2400]
    assert [q[k]["duplicates"] for k in gp.KEYS] == [0, 0, 12, 104, 1037, 0]
    assert q["surveys"]["flags"]["outage"] == 443
    assert q["surveys"]["flags"]["invalid_effort"] == 34
    assert q["detector_outputs"]["flags"]["invalid_event_count"] == 135
    assert all(gp.clean({k: 1.4})[k] is None for k in gp.UNIT)
    assert gp.clean({"event_count": -1})["event_count"] is None
    assert "reference_occupancy" not in tables and y.shape == (60, 10, 4)
    assert len(cal) == len(blind) == 60 and not set(cal) & set(blind)


@pytest.mark.parametrize(
    "minutes,flag",
    [(0, "outage"), (-1, "invalid_effort"), (61, "invalid_effort"), (None, "unknown_effort")],
)
def test_effort_mask(minutes, flag):
    v = gp.clean({"active_minutes": minutes, "scheduled_minutes": 60})
    assert v["effort"] is None and flag in v["flags"]


def test_no_absence_evidence_or_held_label_use(dataset):
    tables, _, cal, blind, y = dataset
    data = gp.features(tables, cal + blind)
    train, test = np.arange(48), np.arange(48, 60)
    data[2][test] = -1
    data[4][test] = 0
    corrupted = y.copy()
    corrupted[test] = 1 - y[test]
    with threadpool_limits(limits=1):
        a, b, _ = gp.components(data, y, train, test)
        c, d, _ = gp.components(data, corrupted, train, test)
    assert np.array_equal(a, c) and not b.any() and not d.any()
    assert all(np.all(v[test] == 0.5) for v in gp.baselines(data))
    with pytest.raises(ValueError, match="CAL"):
        gp.predict(data, np.concatenate([y, y]))


def test_reject_blind_labels(tmp_path, release):
    root = shutil.copytree(release, tmp_path / "input")
    with (root / "reference_occupancy.csv").open("a") as f:
        f.write("\nSITE-001,SP01,W0,1\n")
    with pytest.raises(ValueError, match="non-CAL"):
        gp.load_data(root)


def test_grouped_results_and_csv(artifacts, dataset):
    folder, s, _ = artifacts
    _, _, cal, blind, _ = dataset
    assert len(s["folds"]) == 5
    assert sorted(site for f in s["folds"] for site in f["sites"]) == cal
    raw, eff, dyn = [s["metrics"][k] for k in ("Raw", "Effort", "Dynamic")]
    assert dyn["brier"] < eff["brier"] < raw["brier"]
    for k in ("log_loss", "ece"):
        assert dyn[k] < raw[k]
    for k in ("loss_auc", "loss_ap"):
        assert dyn[k] > raw[k]
    for group, sites in (("cal", cal), ("blind", blind)):
        with (folder / f"predictions_{group}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2400
        assert [(r["site_id"], r["species_id"], r["wave"]) for r in rows] == list(
            product(sites, gp.SPECIES, gp.WAVES)
        )
        for r in rows:
            assert (
                0
                <= float(r["lower_95"])
                <= float(r["presence_probability"])
                <= float(r["upper_95"])
                <= 1
            )
            assert 0 <= float(r["loss_probability"]) <= 1
        assert len(s["trends"][group]["region_species"]) == 30


def test_exact_plan(artifacts, dataset):
    folder, _, plans = artifacts
    tables, _, cal, blind, _ = dataset
    for group, sites in (("cal", cal), ("blind", blind), ("combined", cal + blind)):
        plan = plans[group]
        assert plan["mip_gap"] == 0
        assert plan["optimal"]["value"] >= plan["greedy"]["value"] - 1e-9
        for method in ("optimal", "greedy"):
            rows = plan[method]["sites"]
            ids = {r["site_id"] for r in rows}
            assert ids <= set(sites) and len(ids) == len(rows)
            assert sum(tables["sites"][i,]["audit_cost"] for i in ids) == plan[method]["cost"] <= 30
            counts = Counter(tables["sites"][i,]["region"] for i in ids)
            assert all(counts[k] >= 2 for k in gp.REGIONS)
    with (folder / "field_plan.csv").open() as f:
        assert [r["site_id"] for r in csv.DictReader(f)] == [
            r["site_id"] for r in plans["blind"]["optimal"]["sites"]
        ]


def test_api(artifacts, monkeypatch, tmp_path):
    from src import api

    folder, s, p = artifacts
    client = TestClient(api.app)
    monkeypatch.setattr(api, "MODELS", tmp_path)
    assert client.get("/api/ghost-population").status_code == 503
    (tmp_path / "ghost_population").symlink_to(folder, target_is_directory=True)
    assert client.get("/api/ghost-population").json() == {**s, "field_plan": p}
    assert client.get("/api/summary").json()["ghost_population_ready"]
    assert 'data-view="ghost"' in client.get("/").text


def test_outer_fold_is_invariant_to_its_own_labels(dataset, artifacts):
    """Even the calibrator and model spread must be independent of held labels."""
    tables, _, cal, blind, y = dataset
    directory, report, _ = artifacts
    held = report["folds"][0]["sites"]
    altered = y.copy()
    idx = [cal.index(s) for s in held]
    altered[idx] = 1 - altered[idx]
    with threadpool_limits(limits=1):
        samples, loss, _, folds = gp.predict(gp.features(tables, cal + blind), altered)
    assert np.array_equal(folds[0][0], idx)
    with (directory / "predictions_cal.csv").open() as f:
        check = [r for r in csv.DictReader(f) if r["site_id"] in held]
    for row in check:
        i, j, k = (
            cal.index(row["site_id"]),
            gp.SPECIES.index(row["species_id"]),
            gp.WAVES.index(row["wave"]),
        )
        assert float(row["presence_probability"]) == pytest.approx(samples[i, j, k].mean())
        assert float(row["std"]) == pytest.approx(samples[i, j, k].std(ddof=1))
        assert float(row["loss_probability"]) == pytest.approx(loss[i, j].mean())


def test_outages_cannot_provide_positive_or_negative_reports(dataset):
    tables, _, cal, _, _ = dataset
    _, _, r, _, effort = gp.features(tables, cal)
    for i, s in enumerate(cal):
        for k, w in enumerate(gp.WAVES):
            for j in range(12):
                survey = tables["surveys"][f"{s}-{w}-V{j + 1:02}",]
                if survey["effort"] is None:
                    assert np.all(r[i, :, k, j] == -1)
                    assert np.all(effort[i, :, k, j] == 0)


def test_stress_perturbations_are_held_out_only(dataset):
    from src.ghost_stress import perturb

    tables, _, cal, blind, y = dataset
    shift = perturb(tables, "all_offline")
    data = gp.features(tables, cal + blind)
    offline = gp.features(shift, cal + blind)
    assert (offline[2][:, :, 3] == -1).all()
    assert (data[2][:, :, 3] >= 0).any()
    np.testing.assert_array_equal(data[2][:, :, :3], offline[2][:, :, :3])
    train, test = np.arange(48), np.arange(48, 60)
    with threadpool_limits(limits=1):
        expected = gp.components(data, y, train, test)
        offline[2][test] = data[2][test]
        offline[1][test] = data[1][test]
        actual = gp.components(data, y, train, test, observations=offline)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a, b)
