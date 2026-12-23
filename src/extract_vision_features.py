"""Extract cached animal detections and foundation-model visual embeddings for all manifest images."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .config import DATA, MODELS, PROCESSED, ROOT, SEED
from .features import augment_image, open_image
from .vision_model import embed_images, load_encoder

RUNTIME_DIR = DATA / "expansion/runtime/vision"
MD_DIR = DATA / "expansion/models/megadetector"
HF_VISION_DIR = DATA / "expansion/cache/hf_vision"
OUT_DIR = DATA / "expansion/experiments/vision_upgrade"

GENERIC_OPENSET_PROMPTS = [
    "an empty camera trap image of forest ground with no animals",
    "a blank wildlife camera trap background with trees and leaves only",
    "a photo of a mammal in the wild",
    "a photo of a bird in the wild",
    "a photo of an unfamiliar wildlife species",
    "a photo of a reptile or amphibian in the wild",
]


def _ensure_runtime() -> None:
    if RUNTIME_DIR.exists() and str(RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(RUNTIME_DIR))


def crop_from_box(
    image: Image.Image,
    box_norm: list[float] | None,
    *,
    pad: float = 0.12,
    min_side: int = 16,
) -> Image.Image:
    """Return a padded tight crop around normalized [x1, y1, x2, y2], or full frame."""
    if box_norm is None:
        return image
    w, h = image.size
    x1, y1, x2, y2 = box_norm
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    px = bw * pad
    py = bh * pad
    ix1 = max(0, round((x1 - px) * w))
    iy1 = max(0, round((y1 - py) * h))
    ix2 = min(w, round((x2 + px) * w))
    iy2 = min(h, round((y2 + py) * h))
    if ix2 - ix1 < min_side or iy2 - iy1 < min_side:
        return image
    return image.crop((ix1, iy1, ix2, iy2))


def run_megadetector(
    rows: list[dict[str, Any]],
    model_path: Path,
    device: torch.device,
    *,
    imgsz: int = 640,
) -> dict[str, Any]:
    """Run MegaDetector v1000 (Ultralytics) across all images and record animal/person/vehicle stats."""
    _ensure_runtime()
    from ultralytics import YOLO

    t0 = time.perf_counter()
    model = YOLO(str(model_path))
    # MegaDetector class IDs: 0=animal, 1=person, 2=vehicle (verify names!)
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    print(f"MegaDetector {model_path.name} classes={names}", flush=True)
    animal_ids = {k for k, v in names.items() if "animal" in v} or {0}
    person_ids = {k for k, v in names.items() if "person" in v or "human" in v}
    vehicle_ids = {k for k, v in names.items() if "vehicle" in v}

    results_by_id: dict[str, Any] = {}
    batch_size = 16
    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset : offset + batch_size]
        paths = [str(ROOT / r["path"]) for r in chunk]
        preds = model.predict(
            paths,
            imgsz=imgsz,
            conf=0.01,
            iou=0.45,
            device=0 if device.type == "cuda" else "cpu",
            verbose=False,
        )
        for row, pred in zip(chunk, preds, strict=True):
            h, w = pred.orig_shape
            boxes = pred.boxes
            animal_boxes = []
            max_animal = 0.0
            max_person = 0.0
            max_vehicle = 0.0
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for b, c, cl in zip(xyxy, confs, clss, strict=True):
                    cf = float(c)
                    if cl in animal_ids:
                        max_animal = max(max_animal, cf)
                        norm_b = [
                            max(0.0, float(b[0]) / w),
                            max(0.0, float(b[1]) / h),
                            min(1.0, float(b[2]) / w),
                            min(1.0, float(b[3]) / h),
                        ]
                        area = max(0.0, norm_b[2] - norm_b[0]) * max(0.0, norm_b[3] - norm_b[1])
                        animal_boxes.append(
                            {"box": norm_b, "conf": round(cf, 5), "area": round(area, 5)}
                        )
                    elif cl in person_ids:
                        max_person = max(max_person, cf)
                    elif cl in vehicle_ids:
                        max_vehicle = max(max_vehicle, cf)
            animal_boxes.sort(key=lambda x: -x["conf"])
            top_box = animal_boxes[0]["box"] if animal_boxes else None
            top_area = animal_boxes[0]["area"] if animal_boxes else 0.0
            results_by_id[row["id"]] = {
                "max_animal_conf": round(max_animal, 5),
                "max_person_conf": round(max_person, 5),
                "max_vehicle_conf": round(max_vehicle, 5),
                "num_animals_010": sum(b["conf"] >= 0.10 for b in animal_boxes),
                "num_animals_025": sum(b["conf"] >= 0.25 for b in animal_boxes),
                "num_animals_050": sum(b["conf"] >= 0.50 for b in animal_boxes),
                "top_animal_box": top_box,
                "top_animal_area": round(top_area, 5),
                "top3_animal_boxes": animal_boxes[:3],
            }
        if offset % 320 == 0:
            print(
                f"  {model_path.name}: {min(offset + batch_size, len(rows))}/{len(rows)}",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"Finished {model_path.name} in {elapsed}s", flush=True)
    return {
        "model": model_path.name,
        "classes": names,
        "elapsed_seconds": elapsed,
        "detections": results_by_id,
    }


def run_frcnn_detector(rows: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Run existing cached Faster R-CNN MobileNet V3 across all images for apples-to-apples comparison."""
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )
    from torchvision.transforms.functional import to_tensor

    t0 = time.perf_counter()
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    torch.hub.set_dir(str(MODELS / "torch-cache"))
    detector = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).to(device).eval()
    categories = weights.meta["categories"]
    wildlife = {
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
    }
    results_by_id: dict[str, Any] = {}
    for idx, row in enumerate(rows):
        img = open_image(ROOT / row["path"])
        w, h = img.size
        with torch.inference_mode():
            out = detector([to_tensor(img).to(device)])[0]
        boxes = out["boxes"].cpu().numpy()
        labels = out["labels"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        animal_boxes = []
        max_animal = 0.0
        for b, lb, sc in zip(boxes, labels, scores, strict=True):
            if categories[int(lb)] not in wildlife:
                continue
            cf = float(sc)
            max_animal = max(max_animal, cf)
            norm_b = [
                max(0.0, float(b[0]) / w),
                max(0.0, float(b[1]) / h),
                min(1.0, float(b[2]) / w),
                min(1.0, float(b[3]) / h),
            ]
            area = max(0.0, norm_b[2] - norm_b[0]) * max(0.0, norm_b[3] - norm_b[1])
            animal_boxes.append({"box": norm_b, "conf": round(cf, 5), "area": round(area, 5)})
        animal_boxes.sort(key=lambda x: -x["conf"])
        results_by_id[row["id"]] = {
            "max_animal_conf": round(max_animal, 5),
            "top_animal_box": animal_boxes[0]["box"] if animal_boxes else None,
            "top_animal_area": animal_boxes[0]["area"] if animal_boxes else 0.0,
        }
        if (idx + 1) % 400 == 0:
            print(f"  frcnn: {idx + 1}/{len(rows)}", flush=True)
    return {
        "model": "fasterrcnn_mobilenet_v3_large_320_fpn",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "detections": results_by_id,
    }


def _select_crop(
    image: Image.Image, det: dict[str, Any], conf_thresh: float = 0.20, pad: float = 0.12
) -> Image.Image:
    if det["max_animal_conf"] >= conf_thresh and det["top_animal_box"] is not None:
        return crop_from_box(image, det["top_animal_box"], pad=pad)
    return image


def extract_dinov2_small(
    rows: list[dict[str, Any]],
    md_dets: dict[str, Any],
    frcnn_dets: dict[str, Any],
    device: torch.device,
) -> None:
    out_path = OUT_DIR / "emb_dinov2_small.npz"
    if out_path.exists():
        print("Cached:", out_path)
        return
    t0 = time.perf_counter()
    encoder = load_encoder(device, "dinov2")
    full_list, md_list, fr_list = [], [], []
    for offset in range(0, len(rows), 48):
        chunk = rows[offset : offset + 48]
        imgs = [open_image(ROOT / r["path"]) for r in chunk]
        md_crops = [
            _select_crop(im, md_dets[r["id"]], 0.20) for im, r in zip(imgs, chunk, strict=True)
        ]
        fr_crops = [
            _select_crop(im, frcnn_dets[r["id"]], 0.30) for im, r in zip(imgs, chunk, strict=True)
        ]
        full_list.append(embed_images(encoder, imgs, device))
        md_list.append(embed_images(encoder, md_crops, device))
        fr_list.append(embed_images(encoder, fr_crops, device))
    np.savez_compressed(
        out_path,
        ids=np.array([r["id"] for r in rows]),
        full=np.concatenate(full_list).astype(np.float32),
        md_crop=np.concatenate(md_list).astype(np.float32),
        frcnn_crop=np.concatenate(fr_list).astype(np.float32),
    )
    print(f"Saved {out_path.name} in {time.perf_counter() - t0:.1f}s", flush=True)


def extract_dinov2_large(
    rows: list[dict[str, Any]],
    md_dets: dict[str, Any],
    device: torch.device,
) -> None:
    out_path = OUT_DIR / "emb_dinov2_large_reg4.npz"
    if out_path.exists():
        print("Cached:", out_path)
        return
    import timm
    from safetensors.torch import load_file
    from timm.data import create_transform, resolve_model_data_config

    t0 = time.perf_counter()
    model_dir = HF_VISION_DIR / "dinov2-large-reg4"
    encoder = timm.create_model(
        "vit_large_patch14_reg4_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=224,
    )
    state = load_file(str(model_dir / "model.safetensors"))
    # Handle pos_embed interpolation if native size (518) differs from 224
    if "pos_embed" in state and state["pos_embed"].shape != encoder.pos_embed.shape:
        # Use timm's official resize helper
        from timm.layers import resample_abs_pos_embed

        getattr(encoder, "num_prefix_tokens", 1)
        getattr(encoder, "num_reg_tokens", 0)
        # In timm dinov2 reg4, pos_embed only covers cls + patches (or patches only depending on no_embed_class)
        old_n = state["pos_embed"].shape[1]
        has_cls = old_n - round(np.sqrt(old_n)) ** 2 == 1
        old_grid = round(np.sqrt(old_n - (1 if has_cls else 0)))
        new_grid = encoder.patch_embed.grid_size
        state["pos_embed"] = resample_abs_pos_embed(
            state["pos_embed"],
            new_size=new_grid,
            old_size=(old_grid, old_grid),
            num_prefix_tokens=1 if has_cls else 0,
        )
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    print(f"DINOv2-Large loaded: missing={missing}, unexpected={unexpected}", flush=True)
    if missing:
        raise RuntimeError(f"Missing keys in DINOv2-Large: {missing}")
    encoder = encoder.to(device).eval()
    cfg = resolve_model_data_config(encoder)
    cfg["input_size"] = (3, 224, 224)
    transform = create_transform(**cfg, is_training=False)

    def encode_batch(images: list[Image.Image]) -> np.ndarray:
        x = torch.stack([transform(im) for im in images]).to(device)
        with (
            torch.inference_mode(),
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            feat = encoder(x).float()
        return torch.nn.functional.normalize(feat, dim=1).cpu().numpy()

    rng = np.random.default_rng(SEED)
    full_list, md_list, aug_full_list, aug_md_list, aug_idx = [], [], [], [], []
    for offset in range(0, len(rows), 32):
        chunk = rows[offset : offset + 32]
        imgs = [open_image(ROOT / r["path"]) for r in chunk]
        md_crops = [
            _select_crop(im, md_dets[r["id"]], 0.20) for im, r in zip(imgs, chunk, strict=True)
        ]
        full_list.append(encode_batch(imgs))
        md_list.append(encode_batch(md_crops))
        train_items = [
            (offset + j, im, cr)
            for j, (im, cr, r) in enumerate(zip(imgs, md_crops, chunk, strict=True))
            if r["split"] == "train"
        ]
        if train_items:
            aug_idx.extend([t[0] for t in train_items])
            aug_full_list.append(encode_batch([augment_image(t[1], rng) for t in train_items]))
            aug_md_list.append(encode_batch([augment_image(t[2], rng) for t in train_items]))
        if offset % 320 == 0:
            print(f"  dinov2_large: {min(offset + 32, len(rows))}/{len(rows)}", flush=True)

    np.savez_compressed(
        out_path,
        ids=np.array([r["id"] for r in rows]),
        full=np.concatenate(full_list).astype(np.float32),
        md_crop=np.concatenate(md_list).astype(np.float32),
        train_aug_indices=np.array(aug_idx, dtype=np.int64),
        train_aug_full=np.concatenate(aug_full_list).astype(np.float32),
        train_aug_md_crop=np.concatenate(aug_md_list).astype(np.float32),
    )
    torch.cuda.empty_cache()
    print(f"Saved {out_path.name} in {time.perf_counter() - t0:.1f}s", flush=True)


def extract_bioclip2(
    rows: list[dict[str, Any]],
    md_dets: dict[str, Any],
    classes: list[str],
    device: torch.device,
) -> None:
    out_path = OUT_DIR / "emb_bioclip2.npz"
    if out_path.exists():
        print("Cached:", out_path)
        return
    _ensure_runtime()
    import open_clip

    t0 = time.perf_counter()
    model_dir = HF_VISION_DIR / "bioclip-2"
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{model_dir}",
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(f"local-dir:{model_dir}")
    model.eval()
    logit_scale = float(model.logit_scale.exp().item())
    print(f"BioCLIP-2 loaded (logit_scale={logit_scale:.2f})", flush=True)

    # Zero-shot text embeddings ONLY for the 40 known training species + generic non-leaking prompts
    known_prompts = [f"a photo of {sp}" for sp in classes]
    with torch.inference_mode():
        known_tok = tokenizer(known_prompts).to(device)
        known_text = model.encode_text(known_tok).float()
        known_text = torch.nn.functional.normalize(known_text, dim=1).cpu().numpy()

        gen_tok = tokenizer(GENERIC_OPENSET_PROMPTS).to(device)
        gen_text = model.encode_text(gen_tok).float()
        gen_text = torch.nn.functional.normalize(gen_text, dim=1).cpu().numpy()

    def encode_batch(images: list[Image.Image]) -> np.ndarray:
        x = torch.stack([preprocess(im) for im in images]).to(device)
        with (
            torch.inference_mode(),
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            feat = model.encode_image(x).float()
        return torch.nn.functional.normalize(feat, dim=1).cpu().numpy()

    rng = np.random.default_rng(SEED)
    full_list, md_list, aug_full_list, aug_md_list, aug_idx = [], [], [], [], []
    for offset in range(0, len(rows), 32):
        chunk = rows[offset : offset + 32]
        imgs = [open_image(ROOT / r["path"]) for r in chunk]
        md_crops = [
            _select_crop(im, md_dets[r["id"]], 0.20) for im, r in zip(imgs, chunk, strict=True)
        ]
        full_list.append(encode_batch(imgs))
        md_list.append(encode_batch(md_crops))
        train_items = [
            (offset + j, im, cr)
            for j, (im, cr, r) in enumerate(zip(imgs, md_crops, chunk, strict=True))
            if r["split"] == "train"
        ]
        if train_items:
            aug_idx.extend([t[0] for t in train_items])
            aug_full_list.append(encode_batch([augment_image(t[1], rng) for t in train_items]))
            aug_md_list.append(encode_batch([augment_image(t[2], rng) for t in train_items]))
        if offset % 320 == 0:
            print(f"  bioclip2: {min(offset + 32, len(rows))}/{len(rows)}", flush=True)

    np.savez_compressed(
        out_path,
        ids=np.array([r["id"] for r in rows]),
        classes=np.array(classes),
        generic_prompts=np.array(GENERIC_OPENSET_PROMPTS),
        logit_scale=np.array(logit_scale, dtype=np.float32),
        known_text=known_text.astype(np.float32),
        generic_text=gen_text.astype(np.float32),
        full=np.concatenate(full_list).astype(np.float32),
        md_crop=np.concatenate(md_list).astype(np.float32),
        train_aug_indices=np.array(aug_idx, dtype=np.int64),
        train_aug_full=np.concatenate(aug_full_list).astype(np.float32),
        train_aug_md_crop=np.concatenate(aug_md_list).astype(np.float32),
    )
    torch.cuda.empty_cache()
    print(f"Saved {out_path.name} in {time.perf_counter() - t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("all", "dets", "backbones"),
        default="all",
        help="Run detections+dinov2_small ('dets'), large backbones ('backbones'), or both ('all').",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Vision extraction device:", device, flush=True)

    rows = [json.loads(l) for l in (PROCESSED / "dino_index.jsonl").read_text().splitlines()]
    classes = json.loads((MODELS / "dino_metrics.json").read_text())["classes"]
    print(f"Loaded {len(rows)} image rows across {len(classes)} known classes", flush=True)

    det_path = OUT_DIR / "detections.json"
    if det_path.exists():
        dets = json.loads(det_path.read_text())
        print("Loaded cached detections.json", flush=True)
    else:
        dets = {
            "md_larch": run_megadetector(rows, MD_DIR / "md_v1000.0.0-larch.pt", device, imgsz=640),
            "frcnn": run_frcnn_detector(rows, device),
        }
        det_path.write_text(json.dumps(dets, indent=2))
        print("Saved:", det_path, flush=True)

    md_dets = dets["md_larch"]["detections"]
    frcnn_dets = dets["frcnn"]["detections"]

    if args.stage in ("all", "dets"):
        extract_dinov2_small(rows, md_dets, frcnn_dets, device)
    if args.stage in ("all", "backbones"):
        extract_dinov2_large(rows, md_dets, device)
        extract_bioclip2(rows, md_dets, classes, device)
    print("Finished vision extraction stage:", args.stage, flush=True)


if __name__ == "__main__":
    main()
