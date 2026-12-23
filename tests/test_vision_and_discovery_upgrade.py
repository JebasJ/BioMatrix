"""Unit tests for BioCLIP-2 vision tower, MegaDetector cropping, and visual discovery clustering."""

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

from src.discovery import visual_knn_clusters
from src.open_set import unit_vectors
from src.vision_bioclip import (
    BioCLIP2VisionTower,
    _letterbox,
    _nms,
    crop_animal,
    eb_class_zscore,
    knn_cosine_distance,
    score_bioclip2_bundle,
)


def test_bioclip2_vision_tower_forward_shape_and_determinism():
    torch.manual_seed(0)
    tower = BioCLIP2VisionTower(
        image_size=28, patch_size=14, width=32, layers=2, heads=4, output_dim=16
    ).eval()
    x = torch.randn(2, 3, 28, 28)
    with torch.inference_mode():
        y1 = tower(x)
        y2 = tower(x)
    assert y1.shape == (2, 16)
    torch.testing.assert_close(y1, y2)


def test_letterbox_nms_and_crop_animal():
    img = Image.new("RGB", (400, 200), (10, 20, 30))
    tensor, scale, left, top = _letterbox(img, target=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert scale == 640 / 400
    assert left == 0.0 and top == 160.0

    # NMS removes overlapping lower-confidence duplicate
    boxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.12, 0.52, 0.52], [0.7, 0.7, 0.9, 0.9]])
    scores = np.array([0.9, 0.6, 0.8])
    assert _nms(boxes, scores, iou_thresh=0.45) == [0, 2]

    # Below confidence threshold -> returns full frame
    full = crop_animal(
        img, {"max_animal_conf": 0.10, "top_animal_box": [0.2, 0.2, 0.5, 0.5]}, conf_thresh=0.20
    )
    assert full.size == img.size

    # Above threshold -> returns padded crop inside bounds
    cropped = crop_animal(
        img,
        {"max_animal_conf": 0.85, "top_animal_box": [0.25, 0.25, 0.75, 0.75]},
        conf_thresh=0.20,
        pad=0.10,
    )
    assert cropped.size[0] < img.size[0] and cropped.size[1] < img.size[1]
    assert cropped.size[0] >= 200 and cropped.size[1] >= 100


def test_score_bioclip2_bundle_separates_known_unknown_and_noise():
    rng = np.random.default_rng(7)
    d = 8
    classes = ["Species A", "Species B", "Species C"]
    # Build well-separated training points for 3 classes + __empty__
    centers = np.eye(d, dtype=np.float32)
    x_tr, y_tr = [], []
    for idx, name in enumerate(classes + ["__empty__"]):
        pts = unit_vectors(centers[idx] + 0.05 * rng.normal(size=(20, d)))
        x_tr.append(pts)
        y_tr.extend([name] * 20)
    x_tr_full = np.vstack(x_tr)
    x_tr_fused = unit_vectors(np.hstack([x_tr_full, x_tr_full]))
    clf = LogisticRegression(C=5.0, max_iter=300, random_state=0).fit(x_tr_fused, y_tr)
    prototypes = unit_vectors(np.hstack([centers[:3], centers[:3]]))
    bundle = {
        "classifier": clf,
        "classes": classes,
        "prototypes": prototypes,
        "maha_means": prototypes,
        "maha_prec": np.eye(2 * d, dtype=np.float32),
        "known_text": centers[:3],
        "generic_wildlife_text": centers[4:6],
        "calibration": {
            "alpha_classifier_empty": 0.15,
            "noise_threshold": 0.85,
            "novelty_low": -1.0,
            "novelty_high": 3.0,
            "novelty_threshold": 0.55,
            "ambiguous_margin": 0.05,
            "zscore_stats": {
                "cos_dist": [0.05, 0.1],
                "energy_t1": [-2.0, 0.5],
                "mahalanobis": [0.2, 0.2],
                "zs_gap": [-0.8, 0.2],
            },
        },
    }
    # Sample 0: clear known Species A with strong animal detection
    # Sample 1: orthogonal unknown wildlife species with strong animal detection
    # Sample 2: empty frame with zero animal detection
    s_known = centers[0:1]
    s_unknown = centers[4:5]
    s_empty = centers[3:4]
    test_emb = np.vstack([s_known, s_unknown, s_empty])
    probs, noise, novelty, outcomes = score_bioclip2_bundle(
        bundle, test_emb, test_emb, np.array([0.95, 0.90, 0.01], dtype=np.float32)
    )
    assert probs[0].argmax() == 0
    assert outcomes[0] == "known"
    assert outcomes[1] == "unknown"
    assert outcomes[2] == "noise"
    assert novelty[1] > novelty[0]
    assert noise[2] > noise[0]


def test_visual_knn_clusters_enforces_cross_group_and_suppresses_background():
    # Two distinct species across 4 independent camera sites each, plus shared background direction
    bg = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sp1 = unit_vectors(np.array([[0.8, 0.6, 0.0, 0.0]] * 4))
    sp2 = unit_vectors(np.array([[0.8, 0.0, 0.6, 0.0]] * 4))
    x = np.vstack([sp1, sp2])
    groups = [f"site_{i}" for i in range(8)]

    labels = visual_knn_clusters(x, groups, bg_basis=bg[None, :], k=3, cutoff=0.45)
    assert labels[0] > 0 and labels[4] > 0 and labels[0] != labels[4]
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1

    # Single-group points cannot form a cross-site cluster
    single_site = visual_knn_clusters(x, ["same_site"] * 8, bg_basis=bg[None, :], k=3, cutoff=0.45)
    assert (single_site == -1).all()

    # Too few samples returns all -1 safely
    assert (visual_knn_clusters(x[:3], groups[:3]) == -1).all()


def test_eb_knn_hybrid_bioclip2_equalizes_multimodal_classes_and_separates_unknowns():
    rng = np.random.default_rng(13)
    d = 8
    classes = ["Species A", "Species B"]
    # Species A is multimodal (day + night modes) like trail-cam fauna; Species B is unimodal
    day_a = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    night_a = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    mode_b = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    empty_c = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
    unk_c = np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)

    pts_a = np.vstack(
        [
            unit_vectors(day_a + 0.04 * rng.normal(size=(10, d))),
            unit_vectors(night_a + 0.04 * rng.normal(size=(10, d))),
        ]
    )
    pts_b = unit_vectors(mode_b + 0.04 * rng.normal(size=(20, d)))
    pts_e = unit_vectors(empty_c + 0.04 * rng.normal(size=(20, d)))

    x_full = np.vstack([pts_a, pts_b, pts_e])
    x_fused = unit_vectors(np.hstack([x_full, x_full]))
    y = ["Species A"] * 20 + ["Species B"] * 20 + ["__empty__"] * 20
    clf = LogisticRegression(C=5.0, max_iter=300, random_state=0).fit(x_fused, y)

    ref_crop = np.vstack([pts_a, pts_b]).astype(np.float16)
    ref_fused = unit_vectors(np.hstack([ref_crop, ref_crop])).astype(np.float16)
    # Multimodal night query matches Species A night exemplars closely via kNN!
    d_night = knn_cosine_distance(night_a[None, :], ref_crop, k=3)[0]
    d_unk = knn_cosine_distance(unk_c[None, :], ref_crop, k=3)[0]
    assert d_night < 0.05 and d_unk > 0.8

    # Empirical-Bayes per-class z-score equalizes different per-class scales
    oof_stats = {
        "global": {
            "knn3_crop": [0.05, 0.05],
            "knn3_fused": [0.05, 0.05],
            "energy": [-2.0, 0.5],
            "zs_pred_dist": [0.1, 0.1],
        },
        "by_class": {
            s: [
                {"n": 20, "mean": 0.05 if s != "energy" else -2.0, "var": 0.01},
                {"n": 20, "mean": 0.05 if s != "energy" else -2.0, "var": 0.01},
            ]
            for s in ("knn3_crop", "knn3_fused", "energy", "zs_pred_dist")
        },
    }
    z = eb_class_zscore(
        np.array([0.05, 0.55], dtype=np.float32),
        np.array([0, 0]),
        oof_stats,
        "knn3_crop",
        prior_m=5.0,
    )
    assert z[1] > z[0] + 3.0

    bundle = {
        "classifier": clf,
        "classes": classes,
        "prototypes": unit_vectors(np.vstack([pts_a.mean(0), pts_b.mean(0)])),
        "ref_crop": ref_crop,
        "ref_fused": ref_fused,
        "oof_class_stats": oof_stats,
        "known_text": np.vstack([night_a, mode_b]),
        "generic_wildlife_text": np.vstack([unk_c]),
        "calibration": {
            "novelty_method": "eb_knn_hybrid",
            "weights": {
                "knn3_crop": 0.35,
                "knn3_fused": 0.25,
                "energy": 0.25,
                "zs_pred_dist": 0.15,
            },
            "knn_k": 3,
            "prior_m": 5.0,
            "alpha_classifier_empty": 0.50,
            "noise_threshold": 0.52,
            "novelty_low": -1.0,
            "novelty_high": 3.0,
            "novelty_threshold": 0.55,
            "ambiguous_margin": 0.04,
        },
    }
    queries = np.vstack([night_a, unk_c, empty_c])
    probs, noise, novelty, outcomes = score_bioclip2_bundle(
        bundle, queries, queries, np.array([0.92, 0.88, 0.02], dtype=np.float32)
    )
    assert probs[0].argmax() == 0
    assert outcomes == ["known", "unknown", "noise"]
    assert novelty[1] > novelty[0] and noise[2] > noise[0]
