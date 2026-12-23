"""Measure changes to one sensor score after muting audio or masking image patches."""

import numpy as np
import torch

from .acoustic import encode_windows, score_windows
from .audio_production import POLICY, guarded_scores
from .clean_pipeline import CLEAN_HYBRID_BN, clean_hybrid_scores
from .config import PRODUCTION_AUDIO, WINDOW_SECONDS
from .open_set import assess
from .vision_model import IMAGE_TRANSFORM

RATE = 32000
GRID = 4


def muted_windows(samples, start):
    """Keep the original, then mute each half second with 10 ms edge fades."""
    audio = samples[round(start * RATE) : round((start + WINDOW_SECONDS) * RATE)]
    clip = np.pad(audio, (0, round(WINDOW_SECONDS * RATE) - len(audio)))
    variants = [clip]
    intervals = []
    for left in range(0, len(audio), RATE // 2):
        right = min(left + RATE // 2, len(audio))
        fade = min(RATE // 100, (right - left) // 4)
        altered = clip.copy()
        altered[left:right] = 0
        if fade:
            taper = np.linspace(1, 0, fade, dtype=np.float32)
            altered[left : left + fade] = clip[left : left + fade] * taper
            altered[right - fade : right] = clip[right - fade : right] * taper[::-1]
        variants.append(altered)
        intervals.append([start + left / RATE, start + right / RATE])
    return np.stack(variants), intervals


def masked_crops(picture, transform=IMAGE_TRANSFORM):
    """Mask the exact center crop used for recognition, in row-major order."""
    tensor = transform(picture.convert("RGB"))
    _, height, width = tensor.shape
    variants = tensor.repeat(1 + GRID**2, 1, 1, 1)
    mean = tensor.mean((1, 2), keepdim=True)
    for k in range(GRID**2):
        y, x = divmod(k, GRID)
        variants[
            k + 1,
            :,
            y * height // GRID : (y + 1) * height // GRID,
            x * width // GRID : (x + 1) * width // GRID,
        ] = mean
    return variants


def crop_box(picture, transform=IMAGE_TRANSFORM):
    """Map the classifier's square crop onto the oriented preview, scaled to [0,1]."""
    resize, crop = transform.transforms[:2]
    width, height = resize(picture).size
    h, w = crop.size
    x, y = round((width - w) / 2), round((height - h) / 2)
    return [x / width, y / height, (x + w) / width, (y + h) / height]


def difference(item, scores, noise, novelty, classes):
    if item.classification == "noise":
        target = "background"
        values = noise
    elif item.classification == "known" and item.candidates:
        target = item.candidates[0].species
        values = scores[:, list(classes).index(target)]
    else:
        target = "novelty"
        values = novelty
    if not np.isfinite(values).all() or len(values) < 2:
        raise ValueError("No usable sensitivity scores")
    return {
        "target": target,
        "unmasked": float(values[0]),
        "drops": (values[0] - values[1:]).tolist(),
    }


def audio_check(models, item, window, samples):
    if (
        models.audio_variant not in ("baseline", "guarded_birdnet", PRODUCTION_AUDIO)
        or models.birdnet is None
    ):
        return {"skipped": "The audio check requires the default BirdNET classifier."}
    variants, intervals = muted_windows(samples, window["start"])
    with models.lock:
        prior, features, context, _ = encode_windows(
            models.birdnet, variants, None, models.transfer.get("use_global_context", False)
        )
    if models.audio_variant == "clean_hybrid":
        scores, noise, novelty, _ = clean_hybrid_scores(
            models.transfer,
            prior,
            features,
            context,
            models.birdnet.exact_matched,
            CLEAN_HYBRID_BN,
        )
    elif models.audio_variant == "guarded_birdnet":
        scores, noise, novelty, _ = guarded_scores(
            models.transfer,
            prior,
            features,
            context,
            models.birdnet.exact_matched,
            models._production_bank,
            POLICY,
        )
    else:
        scores, noise, novelty, _ = score_windows(
            models.transfer, prior, features, context, models.birdnet.matched
        )
    return {
        **difference(item, scores, noise, novelty, models.audio_classes),
        "intervals": intervals,
    }


def image_check(models, item, picture):
    if len(item.regions) > 1 and item.classification == "known":
        return {
            "skipped": "Several detections contribute crop scores. Review each region separately."
        }
    models._ensure_vision_models()
    if getattr(models, "_vision_backbone", None) == "bioclip2":
        from .vision_bioclip import BIOCLIP2_TRANSFORM, score_bioclip2_bundle

        batch = masked_crops(picture, transform=BIOCLIP2_TRANSFORM)
        with (
            models.lock,
            torch.inference_mode(),
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=models.device.type == "cuda"),
        ):
            features = models.vision_encoder(batch.to(models.device)).float()
            vectors = torch.nn.functional.normalize(features, dim=1).cpu().numpy()
        md_conf = max((float(r.confidence) for r in item.regions), default=0.5)
        scores, noise, novelty, _ = score_bioclip2_bundle(
            models._vision_bundle,
            vectors,
            vectors,
            np.full(len(vectors), md_conf, dtype=np.float32),
        )
        return {
            **difference(item, scores, noise, novelty, models.vision_classes),
            "grid": GRID,
            "crop": crop_box(picture, transform=BIOCLIP2_TRANSFORM),
        }
    batch = masked_crops(picture)
    with models.lock, torch.inference_mode():
        features = models.vision_encoder(batch.to(models.device))
        vectors = torch.nn.functional.normalize(features, dim=1).cpu().numpy()
    fitted = list(models.vision_classifier.classes_)
    predictions = models.vision_classifier.predict_proba(vectors)
    scores = predictions[:, [fitted.index(name) for name in models.vision_classes]]
    noise = predictions[:, fitted.index("__empty__")]
    novelty, _ = assess(scores, vectors, noise, models.vision_prototypes, models.vision_calibration)
    return {
        **difference(item, scores, noise, novelty, models.vision_classes),
        "grid": GRID,
        "crop": crop_box(picture),
    }


def add_sensitivity(report, evidence, models, samples, picture):
    """Optional diagnostic. Never change the prediction or feed masks into fusion."""
    for sensor, item in zip(report["sensors"], evidence, strict=True):
        try:
            if item.modality == "audio":
                check = audio_check(models, item, sensor["inspect_window"], samples)
            else:
                check = image_check(models, item, picture)
        except (RuntimeError, ValueError) as exc:
            check = {"skipped": f"Score comparison unavailable ({type(exc).__name__})."}
        sensor["sensitivity"] = check
