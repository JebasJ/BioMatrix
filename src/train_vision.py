"""Extract pretrained visual representations and fit a wildlife classifier."""

import argparse
import json

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODELS, PROCESSED, ROOT, SEED
from .features import augment_image, open_image
from .open_set import assess, calibrate, class_prototypes, classification_metrics
from .prepare import load_manifest
from .vision_model import create_encoder, embed_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbone", choices=["resnet18", "dinov2"], default="resnet18"
    )
    args = parser.parse_args()
    prefix = "dino" if args.backbone == "dinov2" else "vision"
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Visual training device:", device, flush=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rows = [item for item in load_manifest() if item.modality == "image"]
    classes = json.loads((PROCESSED / "audit.json").read_text())["classes"]["image"]
    encoder = create_encoder(pretrained=True, backbone=args.backbone).to(device)
    torch.save(
        {key: value.cpu() for key, value in encoder.state_dict().items()},
        MODELS / f"{prefix}_encoder.pt",
    )
    embeddings = []
    kept = []
    augmented = []
    augmented_labels = []
    for offset in range(0, len(rows), 48):
        batch = []
        valid = []
        for item in rows[offset : offset + 48]:
            try:
                batch.append(open_image(ROOT / item.path))
                valid.append(item)
            except OSError as exc:
                print(f"Image decode failure {item.id}: {exc}", flush=True)
        if not batch:
            continue
        embeddings.append(embed_images(encoder, batch, device))
        kept.extend(valid)
        train = [
            (image, item) for image, item in zip(batch, valid) if item.split == "train"
        ]
        if train:
            augmented.append(
                embed_images(
                    encoder,
                    [augment_image(image, rng) for image, item in train],
                    device,
                )
            )
            augmented_labels.extend(
                item.labels[0] if item.kind == "known" else "__empty__"
                for _, item in train
            )
        if offset % 240 == 0:
            print(f"Visual embeddings {len(kept)}/{len(rows)}", flush=True)
    features = np.concatenate(embeddings)
    rows = kept
    split = np.array([row.split for row in rows])
    kinds = np.array([row.kind for row in rows])
    targets = np.array(
        [[float(label in row.labels) for label in classes] for row in rows],
        dtype=np.float32,
    )
    labels = np.array(
        [row.labels[0] if row.kind == "known" else "__empty__" for row in rows]
    )
    train = split == "train"
    val = split == "validation"
    test = split == "test"
    all_features = np.concatenate([features[train], np.concatenate(augmented)])
    all_labels = np.concatenate([labels[train], np.array(augmented_labels)])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.15, class_weight="balanced", max_iter=500, random_state=SEED
        ),
    )
    classifier.fit(all_features, all_labels)
    fitted = list(classifier.classes_)
    assert all(name in fitted for name in classes)

    def probabilities(x):
        all_probs = classifier.predict_proba(x)
        return all_probs[:, [fitted.index(name) for name in classes]], all_probs[
            :, fitted.index("__empty__")
        ]

    prototypes = class_prototypes(
        features[train & (kinds == "known")], targets[train & (kinds == "known")]
    )
    vp, vn = probabilities(features[val])
    calibration = calibrate(vp, features[val], vn, kinds[val], prototypes)
    tp, tn = probabilities(features[test])
    novelty, outcomes = assess(tp, features[test], tn, prototypes, calibration)
    metrics = classification_metrics(
        tp,
        features[test],
        tn,
        targets[test],
        kinds[test],
        classes,
        prototypes,
        calibration,
        False,
    )
    joblib.dump(
        {
            "classifier": classifier,
            "classes": classes,
            "prototypes": prototypes,
            "calibration": calibration,
            "backbone": args.backbone,
        },
        MODELS / f"{prefix}.joblib",
    )
    with (PROCESSED / f"{prefix}_index.jsonl").open("w") as handle:
        for item in rows:
            handle.write(item.model_dump_json() + "\n")
    np.savez_compressed(
        MODELS / f"{prefix}_test.npz",
        embeddings=features[test],
        probabilities=tp,
        noise=tn,
        novelty=novelty,
        outcomes=np.array(outcomes),
        indices=np.flatnonzero(test),
    )
    for name, mask in [("train", train), ("validation", val)]:
        p, n = probabilities(features[mask])
        nov, status = assess(p, features[mask], n, prototypes, calibration)
        np.savez_compressed(
            MODELS / f"{prefix}_{name}.npz",
            probabilities=p,
            noise=n,
            novelty=nov,
            outcomes=np.array(status),
            indices=np.flatnonzero(mask),
        )
    known_val = val & (kinds == "known")
    val_probs, _ = probabilities(features[known_val])
    active = targets[known_val].sum(0) > 0
    val_f1 = f1_score(
        targets[known_val][:, active],
        np.eye(len(classes), dtype=bool)[val_probs.argmax(1)][:, active],
        average="macro",
        zero_division=0,
    )
    report = {
        "model": (
            "DINOv2 self-supervised vision transformer"
            if args.backbone == "dinov2"
            else "ImageNet-pretrained ResNet18"
        )
        + " + balanced logistic regression",
        "validation_macro_f1": float(val_f1),
        "device": str(device),
        "classes": classes,
        "training_images": int(train.sum()),
        "augmented_images": len(augmented_labels),
        "calibration": calibration,
        "test": metrics,
    }
    (MODELS / f"{prefix}_metrics.json").write_text(json.dumps(report, indent=2))
    print("Visual held-out test:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
