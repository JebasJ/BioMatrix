"""Sensitivity of held-out occupancy and field plans to local W3 sensor failures."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import ghost_population as gp
from .config import MODELS, SEED


def perturb(tables, scenario):
    """Change entire visits across species. Preserve original tables and detector outputs."""
    rng = np.random.default_rng(SEED)
    surveys = {}
    for key, row in sorted(tables["surveys"].items()):
        new = row.copy()
        if row["wave"] == "W3":
            if scenario == "firmware_swap":
                if row["firmware"] in {"F1", "F2"}:
                    new["firmware"] = "F1" if row["firmware"] == "F2" else "F2"
            elif (
                scenario == "all_offline"
                or (scenario == "audio_offline" and row["modality"] == "AUDIO")
                or (scenario == "half_offline" and rng.random() < 0.5)
            ):
                new["active_minutes"] = 0
                new["effort"] = None
        surveys[key] = new
    return {**tables, "surveys": surveys}


def stress():
    tables, _, cal, blind, y = gp.load_data()
    ids = cal + blind
    n = len(cal)
    clean = gp.features(tables, ids)
    report = {}
    baseline = None
    for scenario in ("observed", "half_offline", "audio_offline", "all_offline", "firmware_swap"):
        shifted = clean if scenario == "observed" else gp.features(perturb(tables, scenario), ids)
        samples, loss, _, folds = gp.predict(clean, y, observations=shifted)
        p = samples.mean(-1)
        loss = loss.mean(-1)
        plan = gp.field_plan(gp.field_candidates(tables, blind, loss[n:]))["optimal"]
        visits = {r["site_id"] for r in plan["sites"]}
        params = np.stack([params for _, params in folds])
        if baseline is None:
            baseline = visits, params
        if not np.array_equal(baseline[1], params):
            raise RuntimeError("Stress scenario changed calibration")
        report[scenario] = {
            "cal": gp.metrics(y, p[:n], loss[:n]),
            "cal_w3_brier": float(np.mean((y[:, :, 3] - p[:n, :, 3]) ** 2)),
            "cal_w3_usable_reports": int((shifted[2][:n, :, 3] >= 0).sum()),
            "blind_sites": sorted(visits),
            "blind_retained": len(visits & baseline[0]),
            "cost": plan["cost"],
            "regions": plan["region_counts"],
        }
    return report


def main():
    with threadpool_limits(limits=1):
        report = stress()
    (MODELS / "ghost_stress.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, r in report.items():
        print(name, r["cal"], r["cal_w3_brier"], r["blind_retained"], len(r["blind_sites"]))


if __name__ == "__main__":
    main()
