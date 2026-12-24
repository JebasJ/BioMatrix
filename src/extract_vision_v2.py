"""Frozen CUDA extraction for the versioned extension only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import MODELS, SEED
from .curate_vision_v2 import BASE, DATA, EXP, SPECIES
from .features import augment_image, open_image
from .vision_bioclip import MegaDetectorONNX, crop_animal, embed_bioclip2, load_bioclip2_visual

CACHE = EXP / "features_v2.npz"


def vocabulary():
    old = json.loads((MODELS / "bioclip2_metrics.json").read_text())["classes"]
    classes = old + sorted(set(SPECIES) - set(old))
    if len(set(classes)) != 50 or set(classes) & {"Panthera leo", "Panthera pardus"}:
        raise ValueError("Unsafe vocabulary")
    return classes


def text_features():
    import open_clip

    classes = vocabulary()
    path = EXP / "text.npz"
    if not path.exists():
        source = f"local-dir:{BASE}/cache/hf_vision/bioclip-2"
        model, _, _ = open_clip.create_model_and_transforms(source, device="cuda")
        model.eval()
        tokenizer = open_clip.get_tokenizer(source)
        old = np.load(BASE / "experiments/vision_upgrade/emb_bioclip2.npz")
        assert list(old["classes"]) == classes[:40]
        with torch.inference_mode():
            tokens = tokenizer([f"a photo of {s}" for s in classes]).cuda()
            text = (
                torch.nn.functional.normalize(model.encode_text(tokens).float(), dim=1)
                .cpu()
                .numpy()
            )
        print("Minimum v1 prompt cosine", (text[:40] * old["known_text"]).sum(1).min())
        assert (text[:40] * old["known_text"]).sum(1).min() > 0.9999
        np.savez(
            path, classes=classes, known_text=text, generic_wildlife_text=old["generic_text"][2:]
        )
    with np.load(path) as z:
        assert list(z["classes"]) == classes
        return dict(z)


def main():
    import onnxruntime as ort

    rows = list(map(json.loads, (DATA / "manifest.jsonl").read_text().splitlines()))
    for r in rows:
        assert hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() == r["sha256"]
    signature = hashlib.sha256((DATA / "manifest.jsonl").read_bytes()).hexdigest()
    if CACHE.exists() and np.load(CACHE)["signature"].item() == signature:
        return
    text = text_features()
    ort.preload_dlls()
    detector = MegaDetectorONNX(cuda=True)
    device = torch.device("cuda")
    encoder = load_bioclip2_visual(device)
    rng = np.random.default_rng(SEED)
    arrays = {k: [] for k in ("full", "crop", "train_aug_full", "train_aug_crop")}
    md = []
    aug = []
    for start in range(0, len(rows), 24):
        batch = rows[start : start + 24]
        images = [open_image(r["path"]) for r in batch]
        detections = [detector.detect(im) for im in images]
        crops = [crop_animal(im, d) for im, d in zip(images, detections, strict=True)]
        md.extend(d["max_animal_conf"] for d in detections)
        indices = [i for i, r in enumerate(batch) if r["split"] == "train"]
        aug.extend(start + i for i in indices)
        for key, frames in (("full", images), ("crop", crops)):
            arrays[key].append(embed_bioclip2(encoder, frames, device))
            if indices:
                arrays["train_aug_" + key].append(
                    embed_bioclip2(
                        encoder, [augment_image(frames[i], rng) for i in indices], device
                    )
                )
        print(start, len(rows))
    np.savez_compressed(
        CACHE,
        signature=signature,
        ids=[r["obs_id"] for r in rows],
        train_aug_indices=aug,
        md=np.array(md, np.float32),
        **text,
        **{k: np.vstack(v) for k, v in arrays.items()},
    )


if __name__ == "__main__":
    main()
