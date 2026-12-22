"""Offline synthetic occupancy inference. All arrays use site, species, wave order."""

import csv
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .config import DATA, MODELS, SEED

ROOT = DATA / "ghost_population"
OUT = MODELS / "ghost_population"
WAVES = [f"W{i}" for i in range(4)]
REGIONS = ["CENTRAL", "NORTH", "SOUTH"]
SPECIES = [f"SP{i:02}" for i in range(1, 11)]
KEYS = {
    "sites": ("site_id",),
    "species": ("species_id",),
    "habitat_by_wave": ("site_id", "wave"),
    "surveys": ("survey_id",),
    "detector_outputs": ("survey_id", "species_id"),
    "reference_occupancy": ("site_id", "species_id", "wave"),
}
TEXT = {
    "site_id",
    "survey_id",
    "species_id",
    "wave",
    "region",
    "guild",
    "modality",
    "firmware",
    "time_of_day",
}
UNIT = {
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "noise_index",
    "obstruction_index",
    "rain_index",
    "model_score",
    "initial_canopy",
    "initial_isolation",
    "audio_suitability",
    "camera_suitability",
}
# Fingerprint of the released CAL identifiers only, independent of occupied values.
CAL_HASH = "7c4c25ace5f2d821987a585f65e5b510a2ae3fb9dd6c400f11bd91d29f9b564e"
PATHS = np.array(list(product([0, 1], repeat=4)))
LOSS = PATHS[:, 0] * (1 - PATHS[:, 3])


def parse(field, value):
    s = value.strip().upper()
    if s in {"", "NULL", "NA"}:
        return None
    if field in TEXT:
        return s
    if field == "reported_detection":
        return {"FALSE": 0, "0": 0, "TRUE": 1, "1": 1}[s]
    v = float(s[:-1]) / 100 if field == "model_score" and s.endswith("%") else float(s)
    if not np.isfinite(v):
        raise ValueError(f"Nonfinite {field}")
    return v


def clean(row):
    flags = []
    for k, v in row.items():
        if v is None:
            flags.append("missing_" + k)
        elif (k in UNIT and not 0 <= v <= 1) or (k == "event_count" and v < 0):
            row[k] = None
            flags.append("invalid_" + k)
    if "active_minutes" in row:
        a, b = row["active_minutes"], row["scheduled_minutes"]
        if a == 0:
            flag = "outage"
        elif a is None or b is None:
            flag = "unknown_effort"
        elif not 0 < a <= b:
            flag = "invalid_effort"
        else:
            flag = None
        if flag:
            flags.append(flag)
        row["effort"] = None if flag else a / b
    row["flags"] = flags
    return row


def read_table(path, keys):
    records = {}
    n = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for n, raw in enumerate(csv.DictReader(stream), 1):
            row = {k: parse(k, v) for k, v in raw.items()}
            key = tuple(row[k] for k in keys)
            if None in key:
                raise ValueError(f"Missing key in {path.name}")
            if key in records and records[key] != row:
                raise ValueError(f"Conflicting duplicate {path.name} {key}")
            records[key] = row
    flags = Counter()
    for row in records.values():
        flags.update(clean(row)["flags"])
    return records, {
        "input": n,
        "unique": len(records),
        "duplicates": n - len(records),
        "flags": dict(flags),
    }


def load_data(root=ROOT):
    tables, quality = {}, {}
    for name, keys in KEYS.items():
        tables[name], quality[name] = read_table(Path(root) / (name + ".csv"), keys)
    ids = sorted(s for (s,) in tables["sites"])
    ref = tables.pop("reference_occupancy")
    cal = sorted({s for s, _, _ in ref})
    if hashlib.sha256(",".join(cal).encode()).hexdigest() != CAL_HASH:
        raise ValueError("Reference contains non-CAL sites or missing CAL sites")
    expected = {
        "sites": {(f"SITE-{n:03}",) for n in range(1, 121)},
        "species": set(product(SPECIES)),
        "habitat_by_wave": set(product(ids, WAVES)),
        "surveys": {(f"{s}-{w}-V{i:02}",) for s, w, i in product(ids, WAVES, range(1, 13))},
        "detector_outputs": set(product([s for (s,) in tables["surveys"]], SPECIES)),
    }
    for name, keys in expected.items():
        if keys != tables[name].keys():
            raise ValueError(f"Incomplete or unexpected {name} keys")
    for (sid,), r in tables["surveys"].items():
        if (
            sid != f"{r['site_id']}-{r['wave']}-V{int(r['replicate']):02}"
            or r["modality"] not in ("AUDIO", "CAMERA")
            or r["firmware"] not in ("F1", "F2")
            or r["time_of_day"] not in ("DAY", "DAWN", "NIGHT")
        ):
            raise ValueError(f"Inconsistent survey {sid}")
    if ref.keys() != set(product(cal, SPECIES, WAVES)) or any(
        r["occupied"] not in (0, 1) for r in ref.values()
    ):
        raise ValueError("Invalid CAL labels")
    labels = np.array([ref[k]["occupied"] for k in product(cal, SPECIES, WAVES)], int).reshape(
        -1, 10, 4
    )
    return tables, quality, cal, sorted(set(ids) - set(cal)), labels


def features(tables, ids):
    """No label table or site identifiers as predictors. Missing indices use fixed midpoints."""

    def val(row, k):
        return 0.5 if row[k] is None else row[k]

    habitat, visits, reports, signals, efforts = [], [], [], [], []
    guilds = sorted({r["guild"] for r in tables["species"].values()})
    for site, sp, w in product(ids, SPECIES, WAVES):
        s = tables["sites"][site,]
        b = tables["species"][sp,]
        h = tables["habitat_by_wave"][site, w]
        guild = np.array([g == b["guild"] for g in guilds], float)
        env = (
            np.array(
                [
                    val(h, k)
                    for k in (
                        "canopy_fraction",
                        "fragmentation",
                        "disturbance_index",
                        "water_availability",
                    )
                ]
                + [val(s, "initial_isolation"), s["elevation_m"] / 2500, val(s, "initial_canopy")]
            )
            - 0.5
        )
        habitat.append(
            [
                *env,
                *np.outer(guild, env).ravel(),
                *(sp == k for k in SPECIES),
                *(s["region"] == k for k in REGIONS),
                WAVES.index(w) / 3,
            ]
        )
        for i in range(1, 13):
            sid = f"{site}-{w}-V{i:02}"
            v = tables["surveys"][sid,]
            d = tables["detector_outputs"][sid, sp]
            audio = v["modality"] == "AUDIO"
            f2 = v["firmware"] == "F2"
            suitability = b["audio_suitability" if audio else "camera_suitability"]
            noise, obs, rain = [
                val(v, k) for k in ("noise_index", "obstruction_index", "rain_index")
            ]
            effort = v["effort"] or 0
            report = d["reported_detection"]
            usable = effort > 0 and report is not None
            visits.append(
                [
                    effort,
                    np.log(max(effort, 0.01)),
                    audio,
                    suitability,
                    f2,
                    rain,
                    noise,
                    obs,
                    audio * noise,
                    (not audio) * obs,
                    f2 * audio,
                    *guild,
                    *(guild * (v["time_of_day"] == "NIGHT")),
                    *(guild * (v["time_of_day"] == "DAWN")),
                    *(sp == k for k in SPECIES),
                ]
            )
            efforts.append(effort if usable else 0)
            reports.append(report if usable else -1)
            score, count = d["model_score"], d["event_count"]
            signals.append(
                [
                    -1 if score is None else min(9, int(score * 10)),
                    -1 if count is None else min(9, int(count)),
                ]
            )

    def arr(a):
        return np.array(a, float).reshape(len(ids), 10, 4, -1)

    return (
        arr(habitat),
        arr(visits).reshape(len(ids), 10, 4, 12, -1),
        arr(reports).astype(int),
        arr(signals).reshape(len(ids), 10, 4, 12, 2).astype(int),
        arr(efforts),
    )


def logistic(x, y):
    return LogisticRegression(alpha=1.0, max_iter=300, random_state=SEED).fit(x, y)


def components(data, y, train, test, *, observations=None):
    """Learn transition probabilities and state-conditional survey likelihood ratios."""
    habitat, x, r, z, _e = data
    h = habitat[train]
    truth = y[train]
    first = logistic(h[:, :, 0].reshape(-1, h.shape[-1]), truth[:, :, 0].ravel())
    trans = logistic(
        np.concatenate([h[:, :, 1:], truth[:, :, :-1, None]], axis=-1).reshape(-1, h.shape[-1] + 1),
        truth[:, :, 1:].ravel(),
    )
    ht = habitat[test].reshape(-1, 4, h.shape[-1])
    initial = first.decision_function(ht[:, 0])
    prior = initial[:, None] * PATHS[:, 0]
    for prev in (0, 1):
        a = ht[:, 1:].reshape(-1, h.shape[-1])
        logits = trans.decision_function(np.column_stack([a, np.full(len(a), prev)])).reshape(-1, 3)
        prior += (
            logits @ ((PATHS[:, 1:] * (PATHS[:, :-1] == prev)).T)
            - np.logaddexp(0, logits) @ (PATHS[:, :-1] == prev).T
        )
    tr = r[train]
    # Stress tests replace only held-out observations. All fits use the original data.
    _, x_eval, r_eval, z_eval, _ = data if observations is None else observations
    rt = r_eval[test]
    xt = x_eval[test]
    ll = []
    reference = []
    for state in (0, 1):
        mask = (tr >= 0) & (truth[..., None] == state)
        detector = logistic(x[train][mask], tr[mask])
        p = (
            expit(detector.decision_function(xt.reshape(-1, x.shape[-1])))
            .reshape(rt.shape)
            .clip(0.001, 0.999)
        )
        # Hold each site's W0 survey schedule, outages and firmware constant.
        reference.append(1 - np.prod(np.where(rt[:, :, 0] >= 0, 1 - p[:, :, 0], 1), axis=-1))
        loglik = np.where(rt == 1, np.log(p), np.log1p(-p))
        # Conditional histograms avoid counting a high detector score as a second report.
        for j in range(2):
            bins = z[train, ..., j]
            values = z_eval[test, ..., j]
            for detected in (0, 1):
                valid = mask & (tr == detected) & (bins >= 0)
                freq = np.bincount(bins[valid], minlength=10) + 5
                loglik += np.where(
                    (rt == detected) & (values >= 0), np.log(freq / freq.sum())[values], 0
                )
        ll.append(np.where(rt >= 0, loglik, 0).sum(-1))
    evidence = (ll[1] - ll[0]).reshape(-1, 4) @ PATHS.T
    return prior, evidence, np.stack(reference, axis=-1)


def posterior(a, b, params):
    return softmax(params[0] * a + params[1] * b + params[2] * PATHS.sum(1), axis=1)


def calibrate(parts, truth):
    a, b = [np.concatenate([p[j] for p in parts]) for j in range(2)]
    index = truth.reshape(-1, 4) @ np.array([8, 4, 2, 1])

    def objective(t):
        prob = posterior(a, b, t)
        return -np.log(prob[np.arange(len(index)), index].clip(1e-15)).mean() + 0.005 * np.sum(
            (t - [1, 1, 0]) ** 2
        )

    fit = minimize(objective, [1.0, 1.0, 0.0], bounds=[(0.1, 3), (0.1, 3), (-2, 2)])
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def predict(data, y, *, observations=None):
    """Nested grouped calibration. Each row of y represents a whole CAL site."""
    n = len(y)
    if y.shape != (60, 10, 4) or len(data[0]) != 120:
        raise ValueError("Expected only 60 CAL label blocks and all 120 feature blocks")
    blind = np.arange(n, len(data[0]))
    cal = np.arange(n)
    predictions = np.zeros((len(data[0]), 10, 4, 5))
    loss = np.zeros((len(data[0]), 10, 5))
    fixed = np.zeros_like(predictions)
    folds = []
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(cal)):
        parts, targets, subsets = [], [], []
        for a, b in KFold(5, shuffle=True, random_state=SEED).split(train):
            subsets.append(train[a])
            parts.append(components(data, y, train[a], train[b]))
            targets.append(y[train[b]])
        params = calibrate(parts, np.concatenate(targets))
        folds.append((test, params))
        for k, (fit, held) in enumerate([(t, test) for t in subsets] + [(train, blind)]):
            a, b, ref = components(data, y, fit, held, observations=observations)
            probs = posterior(a, b, params)
            m = (probs @ PATHS).reshape(len(held), 10, 4)
            j = k if k < 5 else fold
            predictions[held, :, :, j] = m
            loss[held, :, j] = (probs @ LOSS).reshape(len(held), 10)
            fixed[held, :, :, j] = ref[:, :, 0, None] * (1 - m) + ref[:, :, 1, None] * m
    return predictions, loss, fixed.mean(-1), folds


def baselines(data):
    _, _, r, _, effort = data
    hits = (r == 1).sum(-1)
    usable = (r >= 0).sum(-1)
    raw = np.where(usable > 0, (hits > 0).astype(float), 0.5)
    # Fixed prior odds of one. Per-visit sensitivity and false-positive rate scale with effort.
    pos = 0.32 * effort
    neg = 0.05 * effort
    adjusted = expit(np.where(r == 1, np.log(0.32 / 0.05), np.log1p(-pos) - np.log1p(-neg)).sum(-1))
    return raw, adjusted


def metrics(y, p, loss):
    q = p.ravel().clip(1e-6, 1 - 1e-6)
    actual = y.ravel()
    bins = (q * 10).astype(int)
    event = y[:, :, 0] * (1 - y[:, :, 3])
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(actual, q, labels=[0, 1])),
        "ece": float(np.abs(np.bincount(bins, weights=q - actual)).sum() / len(q)),
        "loss_auc": float(roc_auc_score(event.ravel(), loss.ravel())),
        "loss_ap": float(average_precision_score(event.ravel(), loss.ravel())),
    }


def field_candidates(tables, ids, loss):
    weights = np.array([tables["species"][s,]["conservation_weight"] for s in SPECIES])
    candidates = []
    for i, site in enumerate(ids):
        r = tables["sites"][site,]
        uncertainty = 4 * loss[i] * (1 - loss[i])
        value = weights * (loss[i] + 0.25 * uncertainty)
        candidates.append(
            {
                "site_id": site,
                "region": r["region"],
                "audit_cost": r["audit_cost"],
                "value": float(value.sum()),
                "expected_losses": float(loss[i].sum()),
                "priority_species": SPECIES[value.argmax()],
                "mean_loss_uncertainty": float(uncertainty.mean()),
            }
        )
    return candidates


def field_plan(rows):
    """Reserve two cheapest sites per region for greedy, solve exact binary program separately."""
    costs = np.array([r["audit_cost"] for r in rows])
    values = np.array([r["value"] for r in rows])
    regions = np.array([[r["region"] == g for r in rows] for g in REGIONS])
    if not np.all(costs > 0) or not np.all(regions.sum(0) == 1):
        raise ValueError("Invalid candidate")
    result = milp(
        -values,
        integrality=np.ones(len(rows)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(
            np.vstack([costs, regions]), [-np.inf, 2, 2, 2], [30, np.inf, np.inf, np.inf]
        ),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)

    def verify(indices):
        chosen = [rows[i] for i in sorted(indices)]
        cost = sum(r["audit_cost"] for r in chosen)
        counts = Counter(r["region"] for r in chosen)
        if (
            cost > 30
            or any(counts[g] < 2 for g in REGIONS)
            or len({r["site_id"] for r in chosen}) != len(chosen)
        ):
            raise ValueError("Infeasible verification plan")
        return {
            "cost": cost,
            "region_counts": dict(counts),
            "value": sum(r["value"] for r in chosen),
            "sites": chosen,
            "verified": True,
        }

    best = verify(np.flatnonzero(result.x > 0.5))
    greedy = set()
    for mask in regions:
        greedy.update(sorted(np.flatnonzero(mask), key=lambda i: (costs[i], -values[i], i))[:2])
    for i in np.argsort(-values / costs, kind="stable"):
        if i not in greedy and sum(costs[k] for k in greedy) + costs[i] <= 30:
            greedy.add(i)
    simple = verify(greedy)
    if best["value"] + 1e-8 < simple["value"]:
        raise RuntimeError("Solver failed greedy check")
    return {"optimal": best, "greedy": simple, "mip_gap": float(result.mip_gap), "budget": 30}


def diagnostics(raw, prob, fixed, loss, ids, tables):
    def describe(name, mask):
        a, b, c = [v[mask].mean(0) for v in (raw, prob, fixed)]
        observed = a[3] - a[0]
        change = b[3] - b[0]
        standardized = c[3] - c[0]
        if change <= -0.05:
            flag = "Likely loss"
        elif abs(observed) >= 0.05 - 1e-10 and (
            abs(standardized) < 0.05 or observed * standardized < 0
        ):
            flag = "Possible monitoring artifact"
        elif change >= 0.05:
            flag = "Likely gain"
        else:
            flag = "Inconclusive"
        return {
            "name": name,
            "raw": a.tolist(),
            "occupancy": b.tolist(),
            "fixed_detection": c.tolist(),
            "loss_probability": float(loss[mask].mean()),
            "flag": flag,
            "monitoring_gap": bool(abs(observed - standardized) >= 0.05),
        }

    regions = np.array([tables["sites"][i,]["region"] for i in ids])
    reg = {g: np.broadcast_to((regions == g)[:, None], loss.shape) for g in REGIONS}
    species = {s: np.broadcast_to(np.arange(10) == j, loss.shape) for j, s in enumerate(SPECIES)}
    return {
        "overall": describe("All", np.ones_like(loss, bool)),
        "region": [describe(k, m) for k, m in reg.items()],
        "species": [describe(k, m) for k, m in species.items()],
        "region_species": [
            describe(g + " " + s, a & b) for g, a in reg.items() for s, b in species.items()
        ],
    }


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root=ROOT, out=OUT):
    tables, quality, cal, blind, y = load_data(root)
    ids = cal + blind
    n = len(cal)
    data = features(tables, ids)
    raw, adjusted = baselines(data)
    with threadpool_limits(limits=1):
        samples, loss_samples, fixed, folds = predict(data, y)
    p = samples.mean(-1)
    sd = samples.std(-1, ddof=1)
    loss = loss_samples.mean(-1)
    models = {
        "Raw": (raw, raw[:, :, 0] * (1 - raw[:, :, 3])),
        "Effort": (adjusted, adjusted[:, :, 0] * (1 - adjusted[:, :, 3])),
        "Dynamic": (p, loss),
    }

    def score(ix):
        return {k: metrics(y[ix], a[ix], b[ix]) for k, (a, b) in models.items()}

    cv = [
        {"sites": [cal[i] for i in test], "calibration": params.tolist(), "metrics": score(test)}
        for test, params in folds
    ]
    candidates = field_candidates(tables, ids, loss)
    plans = {
        name: field_plan(rows)
        for name, rows in (
            ("blind", candidates[n:]),
            ("cal", candidates[:n]),
            ("combined", candidates),
        )
    }
    summary = {
        "quality": quality,
        "metrics": score(np.arange(n)),
        "folds": cv,
        "method": "Five site folds, inner cross-fitted path calibration, equal-width ECE with ten bins",
        "uncertainty": "SD across five overlapping fits. Bounds are clipped mean +/- 1.96 SD, descriptive model spread only.",
        "objective": "Sum over species of conservation_weight * (loss_probability + 0.25 * 4p(1-p)), p = joint W0 to W3 loss probability",
        "trends": {},
        "monitoring": {},
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for group, ix in (
        ("cal", np.arange(n)),
        ("blind", np.arange(n, len(ids))),
        ("combined", np.arange(len(ids))),
    ):
        summary["trends"][group] = diagnostics(
            raw[ix], p[ix], fixed[ix], loss[ix], [ids[i] for i in ix], tables
        )
        summary["monitoring"][group] = {
            "mean_usable_effort": data[4][ix].mean((0, 1, 3)).tolist(),
            "firmware_f2_share": data[1][ix, ..., 4].mean((0, 1, 3)).tolist(),
        }
        if group == "combined":
            continue
        rows = []
        for i, j, k in product(ix, range(10), range(4)):
            prob = float(p[i, j, k])
            std = float(sd[i, j, k])
            rows.append(
                {
                    "site_id": ids[i],
                    "species_id": SPECIES[j],
                    "wave": WAVES[k],
                    "region": candidates[i]["region"],
                    "presence_probability": prob,
                    "std": std,
                    "lower_95": max(0, prob - 1.96 * std),
                    "upper_95": min(1, prob + 1.96 * std),
                    "loss_probability": float(loss[i, j]),
                    "raw_detection": float(raw[i, j, k]),
                    "fixed_detection": float(fixed[i, j, k]),
                    "usable_surveys": int((data[2][i, j, k] >= 0).sum()),
                }
            )
        write_csv(out / f"predictions_{group}.csv", rows)
        summary[group] = {
            "sites": len(ix),
            "rows": len(rows),
            "mean_presence": float(p[ix].mean()),
            "mean_std": float(sd[ix].mean()),
            "uncertain_rows": int(((p[ix] >= 0.35) & (p[ix] <= 0.65)).sum()),
            "expected_local_losses": float(loss[ix].sum()),
        }
    write_csv(out / "field_plan.csv", plans["blind"]["optimal"]["sites"])
    for name, artifact in (("summary", summary), ("field_plan", plans)):
        (out / f"{name}.json").write_text(
            json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    return summary, plans


if __name__ == "__main__":
    report, plans = run()
    for name, m in report["metrics"].items():
        print(name, " ".join(f"{k}={v:.5f}" for k, v in m.items()))
    print("Rows", report["cal"]["rows"], "CAL OOF", report["blind"]["rows"], "BLIND")
    for name, plan in plans.items():
        best = plan["optimal"]
        print(
            name,
            best["region_counts"],
            "cost",
            best["cost"],
            "value",
            round(best["value"], 4),
            "greedy",
            round(plan["greedy"]["value"], 4),
        )
