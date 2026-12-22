"""Refit the full BirdNET baseline and open-set rejection policy on screened data."""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from .audio_expansion import EXPERIMENT
from .audio_integrity import audit as audit_recordings
from .audio_integrity import quarantine
from .audio_transfer import baseline, summarize, training_features
from .audio_transfer import inputs as load_samples
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES, RidgeProbabilityClassifier, combined_probabilities
from .config import MODELS, PROCESSED, SEED
from .evaluate import compare as fusion_compare
from .evaluate import matched_pairs, sample_pairs, split_evidence
from .evaluate_acoustic import interval
from .fold_evidence import audio_oof, linked_sites
from .inference import candidates_from
from .open_set import (
    assess,
    calibrate,
    class_prototypes,
    classification_metrics,
    fit_novelty_classifier,
)
from .perch import OUT as PERCH_OUT
from .perch import datasets
from .schemas import ModalityEvidence
from .train_calls import load_inputs, session, session_splits
from .validate_targeted import site, site_folds

OUT = MODELS / "birdnet_screened"


def fit_ridge_classifier(x, y, extra=(), alpha=1.0):
    """Equal aggregate weight per source; z-score logits on the original training pool."""
    pools = [(x, y), *extra]
    stacked_x = normalize(np.vstack([p[0] for p in pools]))
    stacked_y = np.vstack([p[1] for p in pools]).astype(float)
    weights = np.concatenate([np.full(len(a), len(x) / len(a)) for a, _ in pools])
    model = Ridge(alpha=alpha).fit(stacked_x, stacked_y, sample_weight=weights)
    ref = model.predict(stacked_x[: len(x)])
    return RidgeProbabilityClassifier(
        model.coef_,
        model.intercept_,
        ref.mean(0),
        np.maximum(ref.std(0), 0.01),
    )


def select_threshold(scores, truth, min_threshold=0.05, max_threshold=0.50, steps=46):
    active = truth.sum(0) > 0
    best = (-1.0, 0.35)
    for threshold in np.linspace(min_threshold, max_threshold, steps):
        predicted = scores >= threshold
        predicted[np.arange(len(predicted)), scores.argmax(axis=1)] = True
        score = float(
            f1_score(truth[:, active], predicted[:, active], average="macro", zero_division=0)
        )
        if score > best[0]:
            best = (score, float(threshold))
    return best


def gate_summary(rows, outcomes):
    kinds = np.array([r["kind"] for r in rows])
    outcomes = np.asarray(outcomes)
    known = kinds == "known"
    unknown = kinds == "unknown"
    noise = kinds == "noise"
    accepted = outcomes == "known"
    return {
        "known": int(known.sum()),
        "known_accepted": int((accepted & known).sum()),
        "accepted": int(accepted.sum()),
        "unknown": int(unknown.sum()),
        "false_known": int((unknown & accepted).sum()),
        "unknown_recall": float((outcomes[unknown] == "unknown").mean()) if unknown.any() else None,
        "known_false_unknown_rate": float((outcomes[known] == "unknown").mean())
        if known.any()
        else None,
        "noise": int(noise.sum()),
        "noise_recall": float((outcomes[noise] == "noise").mean()) if noise.any() else None,
        "noise_f1": float(f1_score(noise, outcomes == "noise", zero_division=0))
        if noise.any()
        else None,
    }


def make_audio_evidence(rows, classes, probs, noise, novelty, outcomes):
    entries = []
    for i, row in enumerate(rows):
        kind = str(outcomes[i])
        p = probs[i]
        ev = ModalityEvidence(
            modality="audio",
            classification=kind,
            candidates=[] if kind == "noise" else candidates_from(p, classes, "audio"),
            confidence=float(p.max()),
            novelty_score=float(novelty[i]),
            noise_score=float(noise[i]),
            quality=0.8,
        )
        entries.append((row, ev))
    return entries


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    _, ds_rows = datasets()
    additional_rows = ds_rows["additional"]
    expansion_rows = ds_rows["expansion"]
    rows, classes = load_inputs()
    raw_audio_rows = [
        json.loads(l) for l in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    raw_id_to_idx = {r["id"]: i for i, r in enumerate(raw_audio_rows)}
    raw_indices = np.array([raw_id_to_idx[r["id"]] for r in rows], dtype=int)
    if len(raw_id_to_idx) != len(raw_audio_rows):
        raise ValueError("Repeated manifest ID")
    sess_split = session_splits(rows)
    blocked, integrity = audit_recordings(rows, sess_split, additional_rows)
    split = quarantine(rows, sess_split, blocked)

    for r in rows:
        r["group"] = site(r)
    for r in additional_rows:
        r["group"] = session(r)

    held_groups = {r["group"] for r in expansion_rows if r["split"] == "holdout"}
    if held_groups.intersection(r["group"] for r in expansion_rows if r["split"] == "train"):
        raise ValueError("Expansion group overlap")
    orig = load_samples(rows, classes, MODELS / "birdnet_features_mapped.npz")
    exp_s = load_samples(expansion_rows, classes, EXPERIMENT / "features.npz")
    add_s = load_samples(additional_rows, classes, EXPERIMENT / "additional.npz")
    str_s = exp_s.subset(
        [
            i
            for i, r in enumerate(expansion_rows)
            if r["source"] == "strong" and r["split"] == "holdout"
        ]
    )
    foc_s = exp_s.subset(
        [i for i, r in enumerate(expansion_rows) if r["kind"] == "weak" and r["split"] == "holdout"]
    )
    extra_train = training_features(
        exp_s.subset([i for i, r in enumerate(expansion_rows) if r["split"] == "train"])
    )
    extra_pools = list(extra_train.values())

    kinds = np.array([r["kind"] for r in rows])
    with np.load(MODELS / "birdnet_features_mapped.npz") as cache:
        indices = cache["birdnet_indices"]
        matched = indices >= 0
        if not matched.all() or len(np.unique(indices)) != len(classes):
            raise ValueError("Missing or duplicate BirdNET class mapping")
    train_m = split == "train"
    train_km = train_m & (kinds == "known")
    val_m = split == "validation"
    test_m = split == "test"
    val_km = val_m & (kinds == "known")

    # 1. Fit screened noise classifier & class prototypes strictly on screened train.
    noise_features = np.concatenate([orig.x, orig.context], axis=1)
    noise_classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=300, random_state=SEED),
    )
    noise_classifier.fit(noise_features[train_m], kinds[train_m] == "noise")
    prototypes = class_prototypes(orig.x[train_km], orig.y[train_km])

    # 2. Compare candidate species heads strictly on screened validation macro F1.
    ovr = make_pipeline(
        StandardScaler(),
        OneVsRestClassifier(
            LogisticRegression(C=0.025, class_weight="balanced", max_iter=300, random_state=SEED),
            n_jobs=1,
        ),
    )
    ovr.fit(orig.x[train_m], orig.y[train_m])
    ridge_orig = fit_ridge_classifier(orig.x[train_km], orig.y[train_km], ())
    ridge_extra = fit_ridge_classifier(orig.x[train_km], orig.y[train_km], extra_pools)

    candidates = {
        "screened_ovr": (ovr, (0.0, 0.25, 0.50, 0.75, 1.0)),
        "ridge_original": (ridge_orig, (0.50, 0.65, 0.75, 0.85)),
        "ridge_expanded": (ridge_extra, (0.50, 0.65, 0.75, 0.85)),
    }
    # Compute training-only 5-fold Site CV (4,777 Western Ghats windows / 32 sites) for Ridge candidates.
    train_k = orig.subset(np.flatnonzero(train_km))
    sites_arr = np.array([r["group"] for r in train_k.rows])
    ref = np.char.startswith(sites_arr, "ghats:")
    ridge_site_oof = {}
    for cand_name, cand_extra in [("ridge_original", ()), ("ridge_expanded", extra_pools)]:
        oof_z = np.zeros_like(train_k.y, dtype=float)
        for fit, held in site_folds(sites_arr, ref):
            fit_k = train_k.subset(fit)
            fold_clf = fit_ridge_classifier(fit_k.x, fit_k.y, cand_extra)
            oof_z[held] = fold_clf.predict_proba(train_k.x[held])
        ridge_site_oof[cand_name] = oof_z

    trials = []
    best_by_name = {}
    for name, (model, weights) in candidates.items():
        pool_best = (-1.0, 0.0, 0.35)
        for weight in weights:
            vp_k = combined_probabilities(
                model, orig.x[val_km], orig.prior[val_km], matched, weight
            )
            score, threshold = select_threshold(vp_k, orig.y[val_km])
            if score > pool_best[0]:
                pool_best = (score, float(weight), float(threshold))
        site_top1 = None
        if name in ridge_site_oof:
            si = (1 - pool_best[1]) * ridge_site_oof[name][ref] + pool_best[1] * train_k.prior[ref]
            site_top1 = float(train_k.y[ref, si.argmax(1)].mean())
        trial = {
            "candidate": name,
            "validation_macro_f1": pool_best[0],
            "weight": pool_best[1],
            "threshold": pool_best[2],
            "site_cv_top1": site_top1,
        }
        trials.append(trial)
        best_by_name[name] = (pool_best[0], name, model, pool_best[1], pool_best[2], site_top1)

    # Choose between the two ridge heads by held-site hits at validation-selected weights.
    # The historical OVR control is reported separately and does not enter selection.
    best = max(
        (best_by_name[name] for name in ridge_site_oof),
        key=lambda item: (item[5], item[0]),
    )[:5]

    val_macro_f1, selected_name, classifier, weight, species_threshold = best
    print(
        "Screened validation trials:",
        trials,
        "-> selected:",
        selected_name,
        weight,
        species_threshold,
        flush=True,
    )

    def predict_probs(samp):
        return combined_probabilities(classifier, samp.x, samp.prior, matched, weight)

    def predict_noise(samp):
        return noise_classifier.predict_proba(np.concatenate([samp.x, samp.context], axis=1))[:, 1]

    # 3. Calibrate open-set rejection policy on screened validation.
    val_s = orig.subset(np.flatnonzero(val_m))
    vp, vn = predict_probs(val_s), predict_noise(val_s)
    calibration = calibrate(vp, val_s.x, vn, kinds[val_m], prototypes)
    calibration["species_threshold"] = species_threshold
    novelty_model = fit_novelty_classifier(
        vp, val_s.x, vn, kinds[val_m], prototypes, calibration, val_s.context
    )

    bundle = {
        "classifier": classifier,
        "noise_classifier": noise_classifier,
        "classes": classes,
        "prototypes": prototypes,
        "calibration": calibration,
        "weight": weight,
        "novelty_model": novelty_model,
        "use_global_context": True,
        "aliases": BIRDNET_ALIASES,
        "selected_candidate": selected_name,
    }
    joblib.dump(bundle, OUT / "birdnet_transfer.joblib")

    # 4. Save split predictions (train/validation/test) + 5-fold GroupKFold OOF for ALL screened train (known + noise).
    train_indices = np.flatnonzero(train_m)

    def fit_fold(_, known):
        additions = extra_pools if selected_name == "ridge_expanded" else ()
        return fit_ridge_classifier(orig.x[known], orig.y[known], additions)

    oof = audio_oof(
        orig,
        train_indices,
        np.flatnonzero(val_m),
        linked_sites(rows, integrity["pairs"]),
        fit_fold,
        matched,
        weight,
    )
    np.savez_compressed(
        OUT / "birdnet_train_oof.npz",
        embeddings=orig.x[train_indices],
        indices=raw_indices[train_indices],
        **oof,
    )

    for split_name, mask in [("train", train_m), ("validation", val_m), ("test", test_m)]:
        samp = orig.subset(np.flatnonzero(mask))
        probs, noise = predict_probs(samp), predict_noise(samp)
        nov, status = assess(
            probs, samp.x, noise, prototypes, calibration, novelty_model, samp.context
        )
        np.savez_compressed(
            OUT / f"birdnet_{split_name}.npz",
            probabilities=probs,
            noise=noise,
            embeddings=samp.x,
            novelty=nov,
            outcomes=np.array(status),
            indices=raw_indices[mask],
        )

    # 5. Evaluate all benchmarks + 5-fold Site CV (4,777 windows / 32 sites).
    test_s = orig.subset(np.flatnonzero(test_m))
    tp, tn = predict_probs(test_s), predict_noise(test_s)
    tnov, tout = assess(tp, test_s.x, tn, prototypes, calibration, novelty_model, test_s.context)
    val_metrics = classification_metrics(
        vp,
        val_s.x,
        vn,
        val_s.y,
        kinds[val_m],
        classes,
        prototypes,
        calibration,
        True,
        novelty_model,
        val_s.context,
    )
    test_metrics = classification_metrics(
        tp,
        test_s.x,
        tn,
        test_s.y,
        kinds[test_m],
        classes,
        prototypes,
        calibration,
        True,
        novelty_model,
        test_s.context,
    )

    # Site CV on exact 4,777 Western Ghats reference windows from perch/site_scores.npz.
    site_probs = (1 - weight) * ridge_site_oof[selected_name] + weight * train_k.prior
    site_truth = train_k.y[ref]
    site_preds = site_probs[ref]
    site_blocks = sites_arr[ref]
    site_hits = site_truth[np.arange(len(site_truth)), site_preds.argmax(1)].astype(int)
    with np.load(PERCH_OUT / "site_scores.npz") as ss:
        if ss["ids"].tolist() != [
            r["id"] for r, use in zip(train_k.rows, ref) if use
        ] or not np.array_equal(ss["sites"], site_blocks):
            raise ValueError("Mismatched site comparison. Rerun src.benchmark_encoders.")
        nat_hits = site_truth[np.arange(len(site_truth)), ss["bird_native"].argmax(1)].astype(int)
        exp_hits = site_truth[np.arange(len(site_truth)), ss["bird_expanded"].argmax(1)].astype(int)
    active_s = site_truth.any(0)
    site_cv = {
        "count": int(ref.sum()),
        "sites": len(set(site_blocks)),
        "correct": int(site_hits.sum()),
        "top1": float(site_hits.mean()),
        "site_top1": float(
            np.mean([site_hits[site_blocks == s].mean() for s in np.unique(site_blocks)])
        ),
        "macro_ap": float(
            average_precision_score(
                site_truth[:, active_s], site_preds[:, active_s], average="macro"
            )
        ),
        "delta_vs_bird_native_95pct": interval(site_hits - nat_hits, site_blocks),
        "delta_vs_bird_expanded_95pct": interval(site_hits - exp_hits, site_blocks),
    }

    # Additional, Strong, Focal, and Fusion evaluations.
    default_bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    with np.load(MODELS / "birdnet_test.npz") as def_test_npz:
        if (
            not np.array_equal(def_test_npz["indices"], raw_indices[test_m])
            or default_bundle["classes"] != classes
        ):
            raise ValueError("Default test labels or observation order changed")
        def_test_probs = def_test_npz["probabilities"]

    def default_probs(samp):
        exact = np.array([c not in BIRDNET_ALIASES for c in classes])
        return baseline(samp, default_bundle, exact)[0]

    def eval_split_summary(samp, probs, out, ref_probs, focal=False):
        if focal:
            res = summarize(samp, probs, species_threshold, ref_probs)
            return res
        keep = np.flatnonzero([r["kind"] == "known" for r in samp.rows])
        known_samp = samp.subset(keep)
        res = summarize(
            known_samp, probs[keep], species_threshold, ref_probs[keep], np.asarray(out)[keep]
        )
        clean = [i for i, r in enumerate(known_samp.rows) if Path(r["path"]).name not in blocked]
        if len(clean) < len(keep):
            res["without_repeats"] = summarize(
                known_samp.subset(clean),
                probs[keep[clean]],
                species_threshold,
                ref_probs[keep[clean]],
                np.asarray(out)[keep[clean]],
            )
        res["gate"] = gate_summary(samp.rows, out)
        return res

    ap, an = predict_probs(add_s), predict_noise(add_s)
    _, aout = assess(ap, add_s.x, an, prototypes, calibration, novelty_model, add_s.context)
    sp, sn = predict_probs(str_s), predict_noise(str_s)
    _, sout = assess(sp, str_s.x, sn, prototypes, calibration, novelty_model, str_s.context)
    fp = predict_probs(foc_s)

    img_test = split_evidence("image", "test")
    aud_def = split_evidence("audio", "test")
    aud_scr = make_audio_evidence(test_s.rows, classes, tp, tn, tnov, tout)
    same_def, diff_def = sample_pairs(aud_def, img_test)
    same_scr, diff_scr = matched_pairs(aud_scr, img_test, "test")

    comparison = {
        "selected_candidate": selected_name,
        "weight": weight,
        "species_threshold": species_threshold,
        "validation_trials": trials,
        "site_validation": site_cv,
        "validation": val_metrics,
        "original": eval_split_summary(test_s, tp, tout, def_test_probs),
        "additional": eval_split_summary(add_s, ap, aout, default_probs(add_s)),
        "strong": eval_split_summary(str_s, sp, sout, default_probs(str_s)),
        "focal": eval_split_summary(foc_s, fp, None, default_probs(foc_s), focal=True),
        "paired_reference": "default BirdNET on the same rows",
        "fusion_test": {
            "pair_selection": "Frozen default test pairs, including mismatches accepted by both default modalities",
            "pair_ids": {
                k: [[a[0]["id"], i[0]["id"]] for _, a, i in pairs]
                for k, pairs in (("clean", same_def), ("mismatch", diff_def))
            },
            "default": {
                "clean_audio": fusion_compare(same_def, "audio"),
                "clean_gated": fusion_compare(same_def, "gated"),
                "mismatch_gated": fusion_compare(diff_def, "gated"),
            },
            "screened_full": {
                "clean_audio": fusion_compare(same_scr, "audio"),
                "clean_gated": fusion_compare(same_scr, "gated"),
                "mismatch_gated": fusion_compare(diff_scr, "gated"),
            },
        },
    }

    report = {
        "model": "Screened BirdNET 3.0 embeddings + source-balanced Ridge head + screened open-set policy",
        "classes": classes,
        "matched_pretrained_classes": int(matched.sum()),
        "selected_candidate": selected_name,
        "validation_macro_f1": float(val_macro_f1),
        "pretrained_weight": weight,
        "calibration": calibration,
        "training_windows": int(train_m.sum()),
        "excluded_windows": int((split == "excluded").sum()),
        "quarantined_files": sorted(blocked),
        "validation_trials": trials,
        "validation": val_metrics,
        "test": test_metrics,
        "site_validation": site_cv,
    }
    (OUT / "birdnet_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    print(
        f"Saved {OUT}: VAL f1={val_macro_f1:.4f}, SITE={site_cv['correct']}/{site_cv['count']} ({site_cv['top1']:.4f}), "
        f"TEST top1={test_metrics['known_top1_accuracy']:.4f} corr_acc={comparison['original']['correct_accepted']}/756, "
        f"ADD corr_acc={comparison['additional']['correct_accepted']}/565, "
        f"STR corr_acc={comparison['strong']['correct_accepted']}/286, FOC={comparison['focal']['correct']}/44",
        flush=True,
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
