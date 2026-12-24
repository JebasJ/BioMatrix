"""Versioned linear probes. Only grouped train folds and validation enter model selection."""

import hashlib
import json
from types import SimpleNamespace

import joblib
import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import MODELS, PROCESSED, SEED
from .config import VISION_V2 as OUT
from .curate_vision_v2 import BASE, DATA, EXP, SPECIES
from .extract_vision_v2 import CACHE, vocabulary
from .open_set import class_prototypes, unit_vectors
from .train_bioclip2 import EB_KNN_WEIGHTS, EB_PRIOR_M
from .vision_bioclip import eb_class_zscore, knn_cosine_distance, score_bioclip2_bundle


def read_rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def checked(z, key):
    arr = z[key]
    if arr.shape[1:] != (768,) or not np.allclose(np.linalg.norm(arr, axis=1), 1, atol=0.001):
        raise ValueError(f"Invalid {key} embeddings")
    return unit_vectors(arr)


def dataset():
    original = read_rows(PROCESSED / "bioclip2_index.jsonl")
    new = read_rows(DATA / "manifest.jsonl")
    external = read_rows(BASE / "datasets/trailcam_holdout/manifest.jsonl")
    old_dir = BASE / "experiments/vision_upgrade"
    tc_dir = BASE / "experiments/trailcam_upgrade"
    a = np.load(old_dir / "ort_bioclip2_embeddings.npz")
    b = np.load(CACHE)
    c = np.load(tc_dir / "bioclip2_embeddings.npz")
    observers = json.loads((EXP / "observers.json").read_text())
    assert list(a["ids"]) == [r["id"] for r in original]
    assert list(c["ids"]) == [r["id"] for r in external]
    assert list(b["ids"]) == [r["obs_id"] for r in new]
    assert (
        b["signature"].item() == hashlib.sha256((DATA / "manifest.jsonl").read_bytes()).hexdigest()
    )
    assert list(b["classes"]) == vocabulary()
    assert not set(observers.values()) & {r["user_id"] for r in new}
    assert not set(map(int, observers)) & {r["obs_id"] for r in new}
    assert len({r["obs_id"] for r in new}) == len(new)
    assert len({(r["user_id"], r["split"]) for r in new}) == len({r["user_id"] for r in new})
    for r in original:
        if r["source"] == "iNaturalist":
            r["group_id"] = f"user:{observers[r['group_id'].split(':')[1]]}"
    for r in new:
        assert (
            r["rank"] == "species"
            and r["quality_grade"] == "research"
            and r["scientific_name"] in SPECIES
        )
        r.update(
            labels=[r["scientific_name"]],
            kind="known",
            source="iNaturalist",
            group_id=f"user:{r['user_id']}",
            cohort="new",
        )
    for r in external:
        r["split"] = r["cohort"]
    rows = original + new + external

    def md(folder, records):
        det = json.loads((folder / "ort_detections.json").read_text())
        return [det[r["id"]]["max_animal_conf"] for r in records]

    def stack(key):
        return np.vstack([checked(z, key) for z in (a, b, c)])

    full, crop = stack("full"), stack("crop")
    aug = np.concatenate([a["train_aug_indices"], len(original) + b["train_aug_indices"]])
    aug_x = unit_vectors(
        np.vstack(
            [
                np.hstack([checked(z, "train_aug_full"), checked(z, "train_aug_crop")])
                for z in (a, b)
            ]
        )
    )
    splits = np.array([r["split"] for r in rows])
    assert np.array_equal(aug, np.flatnonzero(splits == "train"))
    return SimpleNamespace(
        rows=rows,
        full=full,
        crop=crop,
        x=unit_vectors(np.hstack([full, crop])),
        group=np.array([r["group_id"] for r in rows]),
        kind=np.array([r["kind"] for r in rows]),
        cohort=np.array([r.get("cohort", "old") for r in rows]),
        split=splits,
        y=np.array([r["labels"][0] if r["labels"] else "__empty__" for r in rows]),
        md=np.array(md(old_dir, original) + list(b["md"]) + md(tc_dir, external), np.float32),
        aug=aug,
        aug_x=aug_x,
        text=checked(b, "known_text"),
        generic=checked(b, "generic_wildlife_text"),
        classes=vocabulary(),
    )


def signals(d, clf, query, ref):
    logits = clf.decision_function(d.x[query])
    logits = logits[:, [list(clf.classes_).index(s) for s in d.classes if s in clf.classes_]]
    return {
        "knn3_crop": knn_cosine_distance(d.crop[query], d.crop[ref]),
        "knn3_fused": knn_cosine_distance(d.x[query], d.x[ref]),
        "energy": -logsumexp(logits, axis=1),
    }


def fit(d, C, weight):
    train = d.aug
    assert set(d.y[train]) == set(d.classes) | {"__empty__"}

    def probe(idx):
        mask = np.isin(train, idx)
        clf = LogisticRegression(C=C, class_weight=weight, max_iter=600, random_state=SEED)
        return clf.fit(np.vstack([d.x[idx], d.aug_x[mask]]), np.tile(d.y[idx], 2))

    known = d.kind == "known"
    ref = train[known[train]]
    stats = {"global": {}, "by_class": {}}
    oof = {k: np.empty(len(d.y)) for k in EB_KNN_WEIGHTS}
    for fit_i, check_i in GroupKFold(5).split(train, groups=d.group[train]):
        indices = train[fit_i]
        check = train[check_i]
        check = check[known[check]]
        for key, values in signals(d, probe(indices), check, indices[known[indices]]).items():
            oof[key][check] = values
    target = np.array([d.classes.index(s) for s in d.y[ref]])
    oof["zs_pred_dist"][ref] = 1 - (d.crop[ref] * d.text[target]).sum(1)
    for key, values in oof.items():
        v = values[ref]
        stats["global"][key] = [float(v.mean()), float(v.std() + 1e-6)]
        stats["by_class"][key] = [
            {"n": len(q), "mean": float(q.mean()), "var": float(q.var())}
            for i in range(50)
            for q in [v[target == i]]
        ]
    old = joblib.load(MODELS / "bioclip2.joblib")
    bundle = {
        "backbone": "bioclip2",
        "version": "v2",
        "classifier": probe(train),
        "classes": d.classes,
        "known_text": d.text,
        "generic_wildlife_text": d.generic,
        "empty_bg_basis": old["empty_bg_basis"],
        "provenance": old["provenance"],
        "prototypes": class_prototypes(d.x[ref], np.eye(50)[target]),
        "ref_crop": d.crop[ref].astype(np.float16),
        "ref_fused": d.x[ref].astype(np.float16),
        "oof_class_stats": stats,
    }
    bundle["calibration"] = calibrate(d, bundle, ref)
    return bundle


def calibrate(d, bundle, ref):
    idx = np.flatnonzero(np.isin(d.split, ["validation", "wcs_extra_val"]))
    clf = bundle["classifier"]
    p = clf.predict_proba(d.x[idx])
    empty = p[:, list(clf.classes_).index("__empty__")]
    pred = p[:, [list(clf.classes_).index(s) for s in d.classes]].argmax(1)
    noise = d.kind[idx] == "noise"
    known = d.kind[idx] == "known"
    unknown = d.kind[idx] == "unknown"
    best = (-1, -1)
    for a in (0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0):
        score = a * empty + (1 - a) * (1 - d.md[idx])
        for t in np.linspace(0.3, 0.96, 34):
            flag = score >= t
            if flag[~noise].mean() > 0.025:
                continue
            obj = (f1_score(noise, flag), flag[noise].mean())
            if obj > best:
                best = obj
                alpha, threshold, noisy = a, float(t), flag
    sig = signals(d, clf, idx, ref)
    sig["zs_pred_dist"] = 1 - (d.crop[idx] * d.text[pred]).sum(1)
    raw = sum(
        w * eb_class_zscore(sig[k], pred, bundle["oof_class_stats"], k, EB_PRIOR_M)
        for k, w in EB_KNN_WEIGHTS.items()
    )
    low = float(np.quantile(raw[known], 0.2))
    high = max(low + 0.0001, float(np.quantile(raw[unknown], 0.85)))
    nov = np.clip((raw - low) / (high - low), 0, 1)
    wcs = np.array([d.rows[i]["source"].startswith("WCS") for i in idx])
    best = -1
    cutoff = float(np.quantile(nov[known], 0.88))
    for t in np.linspace(0.2, 0.88, 69):
        reject = (nov >= t + 0.04) & ~noisy
        if reject[known].mean() > 0.11 or max(reject[known & m].mean() for m in (wcs, ~wcs)) > 0.14:
            continue
        objective = 0.5 * f1_score(unknown[~noise], reject[~noise], average="macro") + 0.25 * sum(
            reject[unknown & m].mean() for m in (wcs, ~wcs)
        )
        if objective > best:
            best, cutoff = objective, float(t)
    return {
        "novelty_method": "eb_knn_hybrid",
        "calibration_split": "validation+wcs_extra_val",
        "weights": EB_KNN_WEIGHTS,
        "prior_m": EB_PRIOR_M,
        "knn_k": 3,
        "alpha_classifier_empty": alpha,
        "noise_threshold": threshold,
        "novelty_low": low,
        "novelty_high": high,
        "novelty_threshold": cutoff,
        "ambiguous_margin": 0.04,
        "crop_pad": 0.12,
        "crop_conf_threshold": 0.2,
    }


def recognition(truth, pred):
    return {
        "n": len(truth),
        "hits": int((truth == pred).sum()),
        "macro": float(
            f1_score(truth, pred, labels=np.unique(truth), average="macro", zero_division=0)
        ),
    }


def select(d):
    val = d.split == "validation"
    y = d.y[val]
    kind = d.kind[val]
    known = kind == "known"
    bio = kind != "noise"
    sweep = []
    best = -1
    for weight in (None, "balanced"):
        for C in (1, 2, 5, 10):
            bundle = fit(d, C, weight)
            p, _, nov, _ = score_bioclip2_bundle(bundle, d.full[val], d.crop[val], d.md[val])
            pred = np.array(d.classes)[p.argmax(1)]
            recalls = {
                s: float((pred[y == s] == s).mean())
                for s in (
                    "Ursus thibetanus",
                    "Helarctos malayanus",
                    "Axis axis",
                    "Muntiacus muntjak",
                )
            }
            auc = float(roc_auc_score(kind[bio] == "unknown", nov[bio]))
            stats = recognition(y[known], pred[known])
            score = 0.7 * stats["macro"] + 0.15 * np.mean(list(recalls.values())) + 0.15 * auc
            record = dict(C=C, weight=weight, auc=auc, recalls=recalls, score=float(score), **stats)
            print(record)
            sweep.append(record)
            if score > best:
                best, winner, selected = score, bundle, record
    return winner, {
        "classes": d.classes,
        "validation_macro_f1": selected["macro"],
        "selected": selected,
        "sweep": sweep,
    }


def evaluate(d, bundle, save=False):
    p, noise, nov, out = score_bioclip2_bundle(bundle, d.full, d.crop, d.md)
    out = np.array(out)
    pred = np.array(bundle["classes"])[p.argmax(1)]
    result = {}
    known = d.kind == "known"
    old = d.cohort == "old"
    new = d.cohort == "new"
    bear = d.y == "Ursus thibetanus"
    test = d.split == "test"

    def summarize(name, mask):
        if not mask.any():
            return
        y = d.y[mask]
        report = recognition(y, pred[mask])
        report.update(
            {
                key: int((out[mask] == key).sum())
                for key in ("known", "unknown", "ambiguous", "noise")
            }
        )
        report["accepted_correct"] = int(((pred[mask] == y) & (out[mask] == "known")).sum())
        result[name] = report

    for split in ("validation", "test"):
        m = d.split == split
        if save:
            np.savez_compressed(
                OUT / f"{split}.npz",
                probabilities=p[m],
                noise=noise[m],
                novelty=nov[m],
                outcomes=out[m],
                indices=np.flatnonzero(m),
                embeddings=d.full[m],
                fused_embeddings=d.x[m],
            )
        for cohort, flag in (("old", old), ("new", new)):
            summarize(f"{cohort} {split} bear", m & flag & bear)
        summarize(split + " leopard", m & (d.y == "Panthera pardus"))
        summarize(split + " old", m & old & known)
        summarize(split + " added", m & new & ~bear)
        summarize(split + " all known", m & known)
        summarize(split + " unfamiliar", m & (d.kind == "unknown") & ~np.isin(d.y, d.classes))
        summarize(split + " noise", m & (d.kind == "noise"))
        bio = m & old & (d.kind != "noise")
        result[split + " old AUROC"] = float(roc_auc_score(~known[bio], nov[bio]))
    for name in np.unique(d.y[test]):
        mask = test & (d.y == name)
        if name == "__empty__":
            continue
        if name in d.classes[:40]:
            mask &= old
        summarize(name, mask)
        cohort = test & known & (new & ~bear if name in d.classes[40:] else old)
        if name in d.classes:
            result[name]["macro"] = float(
                f1_score(d.y[cohort], pred[cohort], labels=[name], average="macro", zero_division=0)
            )
    for key, mask in (
        ("WCS", d.split == "wcs_holdout"),
        ("IR", (d.split == "wcs_holdout") & np.array([r.get("is_ir_gray", False) for r in d.rows])),
        ("cross", d.split == "wcs_cross_region_ood"),
    ):
        for kind in ("unknown", "known", "noise"):
            summarize(key + " " + kind, mask & (d.kind == kind))
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    d = dataset()
    winner, metrics = select(d)
    print("Locked", metrics["selected"])
    joblib.dump(winner, OUT / "classifier.joblib", compress=3)
    (OUT / "novelty_gate.json").write_text(
        json.dumps(
            {"calibration": winner["calibration"], "stats": winner["oof_class_stats"]}, indent=2
        )
    )
    np.savez_compressed(
        OUT / "references.npz",
        crop=winner["ref_crop"],
        fused=winner["ref_fused"],
        indices=np.flatnonzero((d.kind == "known") & (d.split == "train")),
    )
    metrics["v1"] = evaluate(d, joblib.load(MODELS / "bioclip2.joblib"))
    metrics["v2"] = evaluate(d, winner, True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
