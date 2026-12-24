"""Self-contained pure-PyTorch BioCLIP-2 vision tower and ONNX MegaDetector inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.special import logsumexp
from torch import nn
from torchvision.transforms import (
    CenterCrop,
    Compose,
    InterpolationMode,
    Normalize,
    Resize,
    ToTensor,
)

from .config import MODELS, VISION_V2, vision_version
from .open_set import unit_vectors

BIOCLIP2_VISUAL_WEIGHTS = MODELS / "bioclip2_visual.pt"
MEGADETECTOR_ONNX = MODELS / "megadetector_larch.onnx"

BIOCLIP2_TRANSFORM = Compose(
    [
        Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
        CenterCrop(224),
        ToTensor(),
        Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
    ]
)

MD_CATEGORIES = {0: "animal", 1: "person", 2: "vehicle"}


def load_vision_bundle():
    import joblib

    version = vision_version()
    path = VISION_V2 / "classifier.joblib" if version == "v2" else MODELS / "bioclip2.joblib"
    bundle = joblib.load(path)
    classes = set(bundle["classes"])
    if (
        len(classes) != (50 if version == "v2" else 40)
        or classes & {"Panthera pardus", "Panthera leo"}
        or set(bundle["classifier"].classes_) != classes | {"__empty__"}
    ):
        raise ValueError(f"Invalid BioCLIP-2 {version} vocabulary")
    return bundle


class _ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=False)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential()
        self.mlp.add_module("c_fc", nn.Linear(d_model, d_model * 4))
        self.mlp.add_module("gelu", nn.GELU())
        self.mlp.add_module("c_proj", nn.Linear(d_model * 4, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.ln_1(x)
        attn_out, _ = self.attn(q, q, q, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x


class _Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int):
        super().__init__()
        self.resblocks = nn.ModuleList(
            [_ResidualAttentionBlock(width, heads) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x)
        return x


class BioCLIP2VisionTower(nn.Module):
    """Exact OpenCLIP ViT-L/14 visual encoder with zero external runtime dependencies."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 14,
        width: int = 1024,
        layers: int = 24,
        heads: int = 16,
        output_dim: int = 768,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=width,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        grid = image_size // patch_size
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(grid * grid + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = _Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)  # (B, width, grid, grid)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # (B, grid^2, width)
        cls = self.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_post(x[:, 0, :])
        x = x @ self.proj.to(x.dtype)
        return x


def load_bioclip2_visual(
    device: torch.device, weights_path: Path = BIOCLIP2_VISUAL_WEIGHTS
) -> BioCLIP2VisionTower:
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = BioCLIP2VisionTower()
    # Load fp16 or fp32 state cleanly into float32 (CUDA uses autocast bfloat16 at forward time)
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    return model.to(device).eval()


def embed_bioclip2(
    encoder: BioCLIP2VisionTower, images: list[Image.Image], device: torch.device
) -> np.ndarray:
    """Return unit vectors in input order. Atlas review uses the full frame at index 0."""
    batch = torch.stack([BIOCLIP2_TRANSFORM(img.convert("RGB")) for img in images]).to(device)
    with (
        torch.inference_mode(),
        torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        feats = encoder(batch).float()
    return torch.nn.functional.normalize(feats, dim=1).cpu().numpy().astype(np.float32)


def _letterbox(image: Image.Image, target: int = 640) -> tuple[np.ndarray, float, float, float]:
    """Ultralytics-compatible aspect-preserving letterbox to (1, 3, target, target) float32."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = min(target / w, target / h)
    nw = round(w * scale)
    nh = round(h * scale)
    resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    pad_w = (target - nw) / 2.0
    pad_h = (target - nh) / 2.0
    left = round(pad_w - 0.1)
    top = round(pad_h - 0.1)
    canvas = Image.new("RGB", (target, target), (114, 114, 114))
    canvas.paste(resized, (left, top))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    return np.ascontiguousarray(tensor), scale, float(left), float(top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    if not len(boxes):
        return []
    order = np.argsort(-scores, kind="stable")
    keep = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-9, areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thresh]
    return keep


class MegaDetectorONNX:
    """Offline ONNX Runtime wrapper for MegaDetector v1000-larch (YOLOv11L)."""

    def __init__(
        self, onnx_path: Path = MEGADETECTOR_ONNX, *, imgsz: int = 640, cuda: bool = False
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CUDAExecutionProvider"] if cuda else ["CPUExecutionProvider"],
        )
        if cuda and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("CUDA MegaDetector requested but unavailable")
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = imgsz

    def detect(
        self, image: Image.Image, *, conf_thresh: float = 0.01, iou_thresh: float = 0.45
    ) -> dict[str, Any]:
        w, h = image.size
        tensor, scale, pad_x, pad_y = _letterbox(image, self.imgsz)
        raw = self.session.run(None, {self.input_name: tensor})[0]  # (1, 7, 8400)
        preds = raw[0].T  # (8400, 7): cx, cy, bw, bh, animal, person, vehicle
        cls_scores = preds[:, 4:]
        best_cls = cls_scores.argmax(axis=1)
        best_conf = cls_scores[np.arange(len(preds)), best_cls]
        mask = best_conf >= conf_thresh
        if not mask.any():
            return {
                "max_animal_conf": 0.0,
                "max_person_conf": 0.0,
                "max_vehicle_conf": 0.0,
                "top_animal_box": None,
                "boxes": [],
            }
        sel = preds[mask]
        sel_cls = best_cls[mask]
        sel_conf = best_conf[mask]
        cx, cy, bw, bh = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
        x1 = np.clip((cx - bw / 2.0 - pad_x) / scale / w, 0.0, 1.0)
        y1 = np.clip((cy - bh / 2.0 - pad_y) / scale / h, 0.0, 1.0)
        x2 = np.clip((cx + bw / 2.0 - pad_x) / scale / w, 0.0, 1.0)
        y2 = np.clip((cy + bh / 2.0 - pad_y) / scale / h, 0.0, 1.0)
        xyxy = np.stack([x1, y1, x2, y2], axis=1)

        kept_boxes = []
        for cls_id in (0, 1, 2):
            cm = sel_cls == cls_id
            if not cm.any():
                continue
            sub_boxes = xyxy[cm]
            sub_scores = sel_conf[cm]
            for idx in _nms(sub_boxes, sub_scores, iou_thresh=iou_thresh):
                kept_boxes.append(
                    {
                        "category": MD_CATEGORIES[cls_id],
                        "class_id": cls_id,
                        "conf": float(sub_scores[idx]),
                        "box": [float(v) for v in sub_boxes[idx]],
                    }
                )
        kept_boxes.sort(key=lambda item: -item["conf"])
        animals = [b for b in kept_boxes if b["class_id"] == 0]
        persons = [b for b in kept_boxes if b["class_id"] == 1]
        vehicles = [b for b in kept_boxes if b["class_id"] == 2]
        return {
            "max_animal_conf": animals[0]["conf"] if animals else 0.0,
            "max_person_conf": persons[0]["conf"] if persons else 0.0,
            "max_vehicle_conf": vehicles[0]["conf"] if vehicles else 0.0,
            "top_animal_box": animals[0]["box"] if animals else None,
            "boxes": kept_boxes,
        }


def crop_animal(
    image: Image.Image,
    detection: dict[str, Any],
    *,
    conf_thresh: float = 0.20,
    pad: float = 0.12,
    min_side: int = 16,
) -> Image.Image:
    box = detection.get("top_animal_box")
    if box is None or float(detection.get("max_animal_conf", 0.0)) < conf_thresh:
        return image
    w, h = image.size
    x1, y1, x2, y2 = box
    px = max(0.0, x2 - x1) * pad
    py = max(0.0, y2 - y1) * pad
    ix1 = max(0, round((x1 - px) * w))
    iy1 = max(0, round((y1 - py) * h))
    ix2 = min(w, round((x2 + px) * w))
    iy2 = min(h, round((y2 + py) * h))
    if ix2 - ix1 < min_side or iy2 - iy1 < min_side:
        return image
    return image.crop((ix1, iy1, ix2, iy2))


def mahalanobis_min_distance(x: np.ndarray, means: np.ndarray, prec: np.ndarray) -> np.ndarray:
    u = unit_vectors(x).astype(np.float64)
    m = means.astype(np.float64)
    p = prec.astype(np.float64)
    u_p = u @ p
    m_p = m @ p
    uu = np.sum(u_p * u, axis=1, keepdims=True)
    mm = np.sum(m_p * m, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, uu - 2.0 * (u_p @ m.T) + mm)
    return np.sqrt(d2.min(axis=1)).astype(np.float32)


def knn_cosine_distance(query: np.ndarray, reference: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean cosine distance from each query unit vector to its k nearest reference exemplars."""
    q = unit_vectors(query)
    ref = unit_vectors(np.asarray(reference, dtype=np.float32))
    sim = q @ ref.T
    kk = max(1, min(int(k), ref.shape[0]))
    part = np.partition(sim, -kk, axis=1)[:, -kk:]
    return np.clip(1.0 - part.mean(axis=1), 0.0, 2.0).astype(np.float32)


def eb_class_zscore(
    values: np.ndarray,
    pred_cls: np.ndarray,
    stats: dict[str, Any],
    signal_name: str,
    prior_m: float = 5.0,
) -> np.ndarray:
    """Empirical-Bayes per-class z-normalization using out-of-fold training stats (zero source metadata)."""
    g_mu, g_sd = stats["global"][signal_name]
    if prior_m >= 1e9:
        return ((values - g_mu) / g_sd).astype(np.float32)
    by_c = stats["by_class"][signal_name]
    out = np.empty(len(values), dtype=np.float64)
    for c_id, info in enumerate(by_c):
        m = pred_cls == c_id
        if not m.any():
            continue
        n = info["n"]
        mu_c = (n * info["mean"] + prior_m * g_mu) / (n + prior_m)
        sd_c = float(np.sqrt((n * info["var"] + prior_m * (g_sd**2)) / (n + prior_m)))
        out[m] = (values[m] - mu_c) / max(sd_c, 1e-6)
    return out.astype(np.float32)


def score_bioclip2_bundle(
    bundle: dict[str, Any],
    full_emb: np.ndarray,
    crop_emb: np.ndarray,
    md_animal_conf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Score fused [full, md_crop] BioCLIP-2 embeddings with validation-calibrated open-set gate."""
    u_full = unit_vectors(full_emb)
    u_crop = unit_vectors(crop_emb)
    fused = unit_vectors(np.hstack([u_full, u_crop]))

    clf = bundle["classifier"]
    classes = bundle["classes"]
    fitted = list(clf.classes_)
    c_idx = [fitted.index(name) for name in classes]
    e_idx = fitted.index("__empty__")

    all_probs = clf.predict_proba(fused)
    all_logits = clf.decision_function(fused)
    probs = all_probs[:, c_idx].astype(np.float32)
    p_empty = all_probs[:, e_idx].astype(np.float32)
    logits = all_logits[:, c_idx].astype(np.float32)

    cal = bundle["calibration"]
    alpha_n = float(cal["alpha_classifier_empty"])
    md_conf = np.asarray(md_animal_conf, dtype=np.float32)
    noise_score = (alpha_n * p_empty + (1.0 - alpha_n) * (1.0 - md_conf)).astype(np.float32)

    method = cal.get("novelty_method", "cos_energy_zs")
    if method == "eb_knn_hybrid":
        pred_cls = probs.argmax(axis=1)
        k = int(cal.get("knn_k", 3))
        signals = {
            "knn3_crop": knn_cosine_distance(u_crop, bundle["ref_crop"], k=k),
            "knn3_fused": knn_cosine_distance(fused, bundle["ref_fused"], k=k),
            "energy": -logsumexp(logits, axis=1).astype(np.float32),
            "zs_pred_dist": (1.0 - np.sum(u_crop * bundle["known_text"][pred_cls], axis=1)).astype(
                np.float32
            ),
        }
        weights = cal["weights"]
        prior_m = float(cal.get("prior_m", 5.0))
        oof_stats = bundle["oof_class_stats"]
        raw = np.zeros(len(probs), dtype=np.float64)
        for sname, weight in weights.items():
            if weight != 0:
                raw += float(weight) * eb_class_zscore(
                    signals[sname], pred_cls, oof_stats, sname, prior_m=prior_m
                )
    else:
        # Legacy cos_energy_zs scorer preserved for backward compatibility
        prototypes = bundle["prototypes"]
        cos_dist = np.clip(1.0 - (fused @ prototypes.T).max(axis=1), 0.0, 1.0)
        energy_t1 = -logsumexp(logits, axis=1)
        maha = mahalanobis_min_distance(fused, bundle["maha_means"], bundle["maha_prec"])
        zs_known_sim = (u_crop @ bundle["known_text"].T).max(axis=1)
        zs_gen_sim = (u_crop @ bundle["generic_wildlife_text"].T).max(axis=1)
        zs_gap = (zs_gen_sim - zs_known_sim).astype(np.float32)

        z = cal["zscore_stats"]
        raw = (
            0.35 * ((cos_dist - z["cos_dist"][0]) / z["cos_dist"][1])
            + 0.35 * ((energy_t1 - z["energy_t1"][0]) / z["energy_t1"][1])
            + 0.15 * ((maha - z["mahalanobis"][0]) / z["mahalanobis"][1])
            + 0.15 * ((zs_gap - z["zs_gap"][0]) / z["zs_gap"][1])
        )
    novelty = np.clip(
        (raw - cal["novelty_low"]) / max(1e-6, cal["novelty_high"] - cal["novelty_low"]),
        0.0,
        1.0,
    ).astype(np.float32)

    outcomes: list[str] = []
    thr = float(cal["novelty_threshold"])
    margin = float(cal["ambiguous_margin"])
    noise_thr = float(cal["noise_threshold"])
    for nov, ns in zip(novelty, noise_score, strict=True):
        if ns >= noise_thr:
            outcomes.append("noise")
        elif abs(float(nov) - thr) < margin:
            outcomes.append("ambiguous")
        elif float(nov) >= thr:
            outcomes.append("unknown")
        else:
            outcomes.append("known")
    return probs, noise_score, novelty, outcomes
