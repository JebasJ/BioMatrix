"""Build out-of-fold decision inputs for vision and audio, and repeat Adaption priority checks."""

import json
import warnings
from collections import Counter

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .adaption_challenges import load_anchors
from .audio_integrity import audit as audit_recordings
from .audio_transfer import Samples
from .batch import offline
from .birdnet_features import BIRDNET_ALIASES
from .config import MODELS, PROCESSED, ROOT, SEED
from .decision_experiment import calibrate as calibrate_decision
from .decision_experiment import fit as fit_decision
from .decision_experiment import make_case
from .decision_experiment import metrics as decision_metrics
from .evaluate import matched_pairs, sample_pairs
from .evaluate_acoustic import extra_rows
from .features import augment_image, open_image
from .fold_evidence import audio_oof, linked_sites
from .inference import candidates_from
from .open_set import assess, calibrate, class_prototypes
from .schemas import ModalityEvidence
from .train_calls import load_inputs
from .vision_model import embed_images, load_encoder

OUT = MODELS / "decision_experiment"


def extract_dino_train_features():
    cache = OUT / "dino_train_features.npz"
    rows = [json.loads(l) for l in (PROCESSED / "dino_index.jsonl").read_text().splitlines()]
    train_indices = np.array([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=int)
    ids = np.array([rows[i]["id"] for i in train_indices])
    if cache.exists():
        with np.load(cache) as saved:
            if np.array_equal(saved["indices"], train_indices) and np.array_equal(
                saved["ids"], ids
            ):
                return rows, saved["features"], saved["aug_features"], train_indices
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(device, "dinov2")
    rng = np.random.default_rng(SEED)
    orig_feats, aug_feats = [], []
    for offset in range(0, len(train_indices), 48):
        batch_idx = train_indices[offset : offset + 48]
        imgs = [open_image(ROOT / rows[i]["path"]) for i in batch_idx]
        augs = [augment_image(img, rng) for img in imgs]
        orig_feats.append(embed_images(encoder, imgs, device))
        aug_feats.append(embed_images(encoder, augs, device))
    features = np.concatenate(orig_feats)
    aug_features = np.concatenate(aug_feats)
    np.savez_compressed(
        cache,
        indices=train_indices,
        ids=ids,
        features=features,
        aug_features=aug_features,
    )
    return rows, features, aug_features, train_indices


def build_dino_oof():
    rows, features, aug_features, train_indices = extract_dino_train_features()
    dino = joblib.load(MODELS / "dino.joblib")
    classes = dino["classes"]
    # Refit calibration for each OOF fold using only that fold's classifiers.
    val = [row for row in rows if row["split"] == "validation"]
    val_kinds = np.array([row["kind"] for row in val])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(device, "dinov2")
    val_features = np.concatenate(
        [
            embed_images(encoder, [open_image(ROOT / r["path"]) for r in val[i : i + 48]], device)
            for i in range(0, len(val), 48)
        ]
    )
    del encoder

    train_rows = [rows[i] for i in train_indices]
    labels = np.array([r["labels"][0] if r["kind"] == "known" else "__empty__" for r in train_rows])
    groups = np.array([r["group_id"] for r in train_rows])
    targets = np.array(
        [[float(c in r["labels"]) for c in classes] for r in train_rows], dtype=np.float32
    )
    kinds = np.array([r["kind"] for r in train_rows])

    if set(groups) & {row["group_id"] for row in val}:
        raise ValueError("Vision calibration shares a training group")
    n = len(train_indices)
    oof_probs = np.zeros((n, len(classes)), dtype=np.float32)
    oof_noise = np.zeros(n, dtype=np.float32)
    oof_nov = np.zeros(n, dtype=np.float32)
    oof_out = np.empty(n, dtype=object)
    oof_folds = np.full(n, -1, dtype=int)

    splitter = StratifiedGroupKFold(n_splits=4)
    for fold, (fit, held) in enumerate(splitter.split(features, labels, groups)):
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Vision OOF group overlap")
        fit_x = np.concatenate([features[fit], aug_features[fit]])
        fit_y = np.concatenate([labels[fit], labels[fit]])
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.15, class_weight="balanced", max_iter=500, random_state=SEED),
        )
        clf.fit(fit_x, fit_y)
        fitted = list(clf.classes_)
        if not all(c in fitted for c in classes):
            raise ValueError("Missing class in vision OOF fold")
        fit_known = fit[kinds[fit] == "known"]
        proto = class_prototypes(features[fit_known], targets[fit_known])
        all_p = clf.predict_proba(features[held])
        probs = all_p[:, [fitted.index(c) for c in classes]]
        noise = all_p[:, fitted.index("__empty__")]
        val_p = clf.predict_proba(val_features)
        calibration = calibrate(
            val_p[:, [fitted.index(c) for c in classes]],
            val_features,
            val_p[:, fitted.index("__empty__")],
            val_kinds,
            proto,
        )
        nov, out = assess(probs, features[held], noise, proto, calibration)
        oof_probs[held] = probs
        oof_noise[held] = noise
        oof_nov[held] = nov
        oof_out[held] = out
        oof_folds[held] = fold

    if (oof_folds < 0).any():
        raise ValueError("Incomplete vision OOF")
    np.savez_compressed(
        OUT / "dino_train_oof.npz",
        indices=train_indices,
        probabilities=oof_probs,
        noise=oof_noise,
        novelty=oof_nov,
        outcomes=oof_out.astype(str),
        folds=oof_folds,
        groups=groups,
    )
    return OUT / "dino_train_oof.npz"


def build_default_audio_oof():
    rows, classes = load_inputs()
    bundle = joblib.load(MODELS / "birdnet_transfer.joblib")
    matched = np.array([c not in BIRDNET_ALIASES for c in classes])
    weight = bundle["weight"]
    metrics = json.loads((MODELS / "birdnet_metrics.json").read_text())
    if metrics["selected_training_pool"] != "original_training" or bundle["classes"] != classes:
        raise ValueError("Unexpected default BirdNET configuration")
    raw = list(map(json.loads, (PROCESSED / "audio_index.jsonl").read_text().splitlines()))
    by_id = {r["id"]: i for i, r in enumerate(raw)}
    with np.load(MODELS / "birdnet_features_context.npz") as cache:
        pos = {key: i for i, key in enumerate(cache["ids"])}
        if len(pos) != len(cache["ids"]) or len(by_id) != len(raw):
            raise ValueError("Duplicate training ID")
        order = [pos[r["id"]] for r in rows]
        y = np.array([[name in r["labels"] for name in classes] for r in rows])
        samples = Samples(
            rows, cache["embeddings"][order], cache["prior"][order], cache["context"][order], y
        )
    split = np.array([r["split"] for r in rows])
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "validation")
    _, integrity = audit_recordings(rows, split, extra_rows(classes))
    groups = linked_sites(rows, integrity["pairs"])
    original = np.array([r["source"] != "Western Ghats supplemental training" for r in rows])
    if int(original[train].sum()) != metrics["species_classifier_training_windows"]:
        raise ValueError("Default species training pool changed")

    def fit_fold(fit, _):
        subset = fit[original[fit]]
        clf = make_pipeline(
            StandardScaler(),
            OneVsRestClassifier(
                LogisticRegression(
                    C=0.025, class_weight="balanced", max_iter=300, random_state=SEED
                ),
                n_jobs=1,
            ),
        )
        # Rare labels missing from a held-site fit receive a constant local prediction.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Label .* is present in all training examples.*",
                category=UserWarning,
            )
            return clf.fit(samples.x[subset], samples.y[subset].astype(int))

    result = audio_oof(samples, train, val, groups, fit_fold, matched, weight)
    path = OUT / "birdnet_default_train_oof.npz"
    np.savez_compressed(path, indices=[by_id[rows[i]["id"]] for i in train], **result)
    return path


def evidence_from_archive(modality, index_path, metrics_path, npz_path, expected_split=None):
    rows = [json.loads(l) for l in index_path.read_text().splitlines()]
    classes = json.loads(metrics_path.read_text())["classes"]
    with np.load(npz_path) as archive:
        indices = archive["indices"]
        probs = archive["probabilities"]
        outcomes = archive["outcomes"]
        novelty = archive["novelty"]
        noise = archive["noise"]
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or len(np.unique(indices)) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(rows))
        or probs.shape != (len(indices), len(classes))
        or any(v.shape != indices.shape for v in (outcomes, noise, novelty))
        or not all(np.isfinite(v).all() for v in (probs, noise, novelty))
    ):
        raise ValueError("Invalid prediction archive")
    entries = []
    for pos, idx in enumerate(indices):
        row = rows[int(idx)]
        if expected_split is not None and row["split"] != expected_split:
            raise ValueError(f"Split mismatch: {row['split']} != {expected_split}")
        kind = str(outcomes[pos])
        p = probs[pos]
        ev = ModalityEvidence(
            modality=modality,
            classification=kind,
            candidates=[] if kind == "noise" else candidates_from(p, classes, modality),
            confidence=float(p.max()),
            novelty_score=float(novelty[pos]),
            noise_score=float(noise[pos]),
            quality=0.8,
        )
        entries.append((row, ev))
    return entries


def build_cases_from_entries(audio_entries, image_entries, split):
    cases = [make_case([entry]) for entry in audio_entries + image_entries]
    if split == "train":
        same, different = sample_pairs(audio_entries, image_entries)
    else:
        same, different = matched_pairs(audio_entries, image_entries, split)
    return cases + [make_case([a, i], species) for species, a, i in same + different]


def run_priority_arm(
    name,
    train_audio_npz,
    train_img_npz,
    val_audio_npz,
    test_audio_npz,
    val_img_npz,
    test_img_npz,
    audio_metrics_path,
):
    audio_index = PROCESSED / "audio_index.jsonl"
    dino_index = PROCESSED / "dino_index.jsonl"
    dino_metrics = MODELS / "dino_metrics.json"

    tr_aud = evidence_from_archive(
        "audio", audio_index, audio_metrics_path, train_audio_npz, "train"
    )
    tr_img = evidence_from_archive("image", dino_index, dino_metrics, train_img_npz, "train")
    va_aud = evidence_from_archive(
        "audio", audio_index, audio_metrics_path, val_audio_npz, "validation"
    )
    va_img = evidence_from_archive("image", dino_index, dino_metrics, val_img_npz, "validation")
    te_aud = evidence_from_archive("audio", audio_index, audio_metrics_path, test_audio_npz, "test")
    te_img = evidence_from_archive("image", dino_index, dino_metrics, test_img_npz, "test")

    seen = set()
    for entries in (tr_aud + tr_img, va_aud + va_img, te_aud + te_img):
        groups = {r["group_id"] for r, _ in entries}
        if seen.intersection(groups):
            raise ValueError("Source group spans splits")
        seen.update(groups)
    training = tr_aud + tr_img
    tr_ids = {r["id"] for r, _ in training}
    train_cases = build_cases_from_entries(tr_aud, tr_img, "train")
    val_cases = build_cases_from_entries(va_aud, va_img, "validation")
    test_cases = build_cases_from_entries(te_aud, te_img, "test")

    anchors, anchor_audit = load_anchors()
    kept_anchors = [a for a in anchors if a.sample_id in tr_ids]

    # Build challenges using only kept anchors
    from .adaption_challenges import challenges

    base = [c for c in train_cases if c.decision == "known"]
    extra = []
    seen = set()
    counts = Counter()
    for anchor, kind, entries in challenges(kept_anchors, training):
        ids = tuple(r["id"] for r, _ in entries)
        if ids in seen:
            continue
        seen.add(ids)
        case = make_case(entries)
        counts[kind] += 1
        if case.decision == "known":
            extra.append((case, anchor))
            counts[f"eligible_{kind}"] += 1

    arms = {
        "gated": None,
        "confidence": None,
        "learned": fit_decision(base),
        "source_priority": fit_decision(base, extra, "original"),
        "adaption_priority": fit_decision(base, extra, "enhanced"),
    }
    cutoffs = {
        arm: calibrate_decision(val_cases, model) if arm != "gated" else {}
        for arm, model in arms.items()
    }
    return {
        "name": name,
        "train_audio_windows": len(tr_aud),
        "train_image_samples": len(tr_img),
        "base_eligible_known": len(base),
        "anchors_available": len(kept_anchors),
        "challenge_eligible": len(extra),
        "anchor_audit": anchor_audit,
        "challenge_counts": dict(counts),
        "arms": {
            arm: {
                "model": model,
                "thresholds": cutoffs[arm],
                "validation": decision_metrics(val_cases, model, cutoffs[arm]),
                "test": decision_metrics(test_cases, model, cutoffs[arm]),
            }
            for arm, model in arms.items()
        },
    }


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    dino_oof = build_dino_oof()
    default_oof = build_default_audio_oof()
    screened_dir = MODELS / "birdnet_screened"
    if not (screened_dir / "birdnet_train_oof.npz").exists():
        raise FileNotFoundError("Run python -m src.train_screened first")

    regimes = {
        "insample_baseline": run_priority_arm(
            "insample_baseline",
            MODELS / "birdnet_train.npz",
            MODELS / "dino_train.npz",
            MODELS / "birdnet_validation.npz",
            MODELS / "birdnet_test.npz",
            MODELS / "dino_validation.npz",
            MODELS / "dino_test.npz",
            MODELS / "birdnet_metrics.json",
        ),
        "default_oof": run_priority_arm(
            "default_oof",
            default_oof,
            dino_oof,
            MODELS / "birdnet_validation.npz",
            MODELS / "birdnet_test.npz",
            MODELS / "dino_validation.npz",
            MODELS / "dino_test.npz",
            MODELS / "birdnet_metrics.json",
        ),
        "screened_oof": run_priority_arm(
            "screened_oof",
            screened_dir / "birdnet_train_oof.npz",
            dino_oof,
            screened_dir / "birdnet_validation.npz",
            screened_dir / "birdnet_test.npz",
            MODELS / "dino_validation.npz",
            MODELS / "dino_test.npz",
            screened_dir / "birdnet_metrics.json",
        ),
    }

    report = {
        "scope": "4-fold vision and 5-fold audio training predictions. Fold-specific rejection fits with shared validation data and fixed hyperparameters. Matched historical validation and test pairs. Default regimes retain historical overlap.",
        "regimes": regimes,
    }
    (OUT / "oof_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for rname, reg in regimes.items():
        print(
            f"\n=== {rname} (base_eligible={reg['base_eligible_known']}, anchors={reg['anchors_available']}, chal_eligible={reg['challenge_eligible']}) ==="
        )
        for arm, res in reg["arms"].items():
            ta = res["test"]["audio"]
            ti = res["test"]["image"]
            tc = res["test"]["clean"]
            tm = res["test"]["mismatch"]
            print(
                f"  {arm:18s} | aud_acc=({ta['accepted_correct']:3d},{ta['accepted_wrong']:3d}) f1={ta['accept_review_macro_f1']:.3f}"
                f" | img_acc=({ti['accepted_correct']:3d},{ti['accepted_wrong']:3d}) f1={ti['accept_review_macro_f1']:.3f}"
                f" | clean=({tc['accepted_correct']:2d},{tc['accepted_wrong']:2d}) | mism_abst={tm['abstentions']}/{tm['count']}",
                flush=True,
            )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
