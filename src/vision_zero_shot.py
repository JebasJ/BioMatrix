"""Offline atlas retrieval. Only index construction needs the text tower."""

import hashlib
import json
import os
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .config import MODELS, ROOT, vision_metrics_path

BASE = Path(os.getenv("BIOMATRIX_BASE") or "/mnt/hdd2/BioMatrix")
_local_index = MODELS / "bioclip2_zero_shot"
INDEX = Path(os.environ["BIOMATRIX_ZERO_SHOT_DIR"]) if os.getenv("BIOMATRIX_ZERO_SHOT_DIR") else (
    _local_index if (_local_index / "atlas_text_manifest.json").is_file()
    else Path("/mnt/hdd2/BioMatrix/models/bioclip2_zero_shot")
)
TEMPLATES = [
    "a wildlife photograph of {common_name} ({scientific_name})",
    "a camera trap photo of {common_name}",
    "a photo of the animal {scientific_name}",
    "a photo of {scientific_name}",
]
BACKGROUND = [
    "an empty camera trap photograph",
    "forest vegetation without animals",
    "an empty trail with rocks and leaves",
    "a blurry background",
]


def build_index():
    import open_clip
    import torch

    folder = BASE / "cache/hf_vision/bioclip-2"
    source = f"local-dir:{folder}"
    model, _, _ = open_clip.create_model_and_transforms(source, device="cuda")
    tokenizer = open_clip.get_tokenizer(source)
    model.eval()
    atlas = json.loads((ROOT / "frontend/public/data/species_atlas.json").read_text())
    classes = json.loads(vision_metrics_path().read_text())["classes"]
    species = [
        {
            "scientific_name": s["scientific_name"],
            "common_name": s["common_name"],
            "atlas_slug": s["id"],
            "in_trained_vision_vocab": s["scientific_name"] in classes,
            "prompt_count": len(TEMPLATES),
        }
        for s in atlas["species"]
    ]
    prompts = [t.format(**s) for s in species for t in TEMPLATES]
    vectors = []
    with torch.inference_mode():
        texts = prompts + BACKGROUND
        for start in range(0, len(texts), 64):
            encoded = model.encode_text(tokenizer(texts[start : start + 64]).cuda()).float()
            vectors.append(torch.nn.functional.normalize(encoded, dim=1).cpu())
        all_vectors = torch.cat(vectors)
        means = all_vectors[: len(prompts)].reshape(len(species), len(TEMPLATES), -1).mean(1)
        matrix = torch.nn.functional.normalize(means, dim=1).numpy()
    with (folder / "open_clip_model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = {
        "model": "BioCLIP-2",
        "sha256": digest,
        "timestamp": datetime.now(UTC).isoformat(),
        "templates": TEMPLATES,
        "background": BACKGROUND,
        "species": species,
    }
    INDEX.mkdir(parents=True, exist_ok=True)
    np.savez(
        INDEX / "atlas_text_embeddings.npz",
        species=matrix,
        background=all_vectors[len(prompts) :].numpy(),
    )
    (INDEX / "atlas_text_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(matrix.shape, set(classes) - {s["scientific_name"] for s in species})


def load_index():
    return _load_index(vision_metrics_path())


@lru_cache(maxsize=2)
def _load_index(metrics_path):
    species = json.loads((INDEX / "atlas_text_manifest.json").read_text())["species"]
    classes = set(json.loads(metrics_path.read_text())["classes"])
    atlas = json.loads((ROOT / "frontend/public/data/species_atlas.json").read_text())
    groups = {s["id"]: s["taxon_class"] for s in atlas["species"]}
    if len(species) != 178 or {s["atlas_slug"] for s in species} != groups.keys():
        raise ValueError("Atlas and embedding manifest disagree")
    for item in species:
        item["taxon_group"] = groups[item["atlas_slug"]]
        item["in_trained_vision_vocab"] = item["scientific_name"] in classes
    with np.load(INDEX / "atlas_text_embeddings.npz") as data:
        matrix, background = data["species"], data["background"]
    if (
        matrix.shape != (len(species), 768)
        or len(species) < 4
        or background.shape != (len(BACKGROUND), 768)
    ):
        raise ValueError("Invalid atlas dimensions")
    return species, matrix, background


# Validation screens, not probability calibration. Exclude alternate names for
# the same taxon when interpreting a disagreement.
SYNONYMS = (
    {"Dumetia atriceps", "Rhopocichla atriceps"},
    {"Muscicapa dauurica", "Muscicapa latirostris"},
    {"Iole indica", "Acritillas indica"},
)


def review_scores(species, scores, background, outcome, predicted):
    from .schemas import LookalikeReview, VisualHint

    order = np.argsort(-scores, kind="stable")
    best = order[0]
    top = float(scores[best])
    gap = top - float(scores[order[1]])
    # Near the retrieval floor, require a much clearer lead.
    separated = top > 0.71 and gap >= 0.04
    if (
        not np.isfinite(scores).all()
        or not np.isfinite(background)
        or (top < 0.72 and not separated)
        or top - background < 0.30
    ):
        return {"suppressed_reason": "weak_match"}
    if top - scores[order[3]] < 0.008:
        return {"suppressed_reason": "flat_match"}

    def hint(i):
        item = species[i]
        return VisualHint(
            scientific_name=item["scientific_name"],
            common_name=item["common_name"],
            atlas_slug=item["atlas_slug"],
            in_trained_vocab=item["in_trained_vision_vocab"],
            similarity=float(scores[i]),
            score=float(scores[i]),
            taxon_group=item.get("taxon_group", "Unknown"),
            strong_match=bool(i == best and (separated or (top >= 0.73 and gap >= 0.015))),
        )

    if outcome in ("unknown", "ambiguous"):
        return {
            "zero_shot_hints": [
                hint(i) for i in order[:3] if i == best or (scores[i] >= 0.72 and top - scores[i] <= 0.06)
            ]
        }
    if outcome == "known" and predicted:
        other = species[best]["scientific_name"]
        if predicted == other or any({predicted, other} <= pair for pair in SYNONYMS):
            return {}
        for i, item in enumerate(species):
            if (
                item["scientific_name"] == predicted
                and top - scores[i] >= 0.03
                and top - scores[order[1]] >= 0.015
            ):
                return {
                    "corroboration_warning": LookalikeReview(
                        competitor=hint(best),
                        predicted_species=predicted,
                        cosine_margin=top - float(scores[i]),
                    )
                }
    return {}


def visual_review(embedding, outcome, candidates):
    if outcome == "noise":
        return {"zero_shot_hints": [], "suppressed_reason": "noise_rejected"}
    try:
        species, matrix, background = load_index()
        unit = embedding / max(float(np.linalg.norm(embedding)), 1e-12)
        return review_scores(
            species,
            matrix @ unit,
            float((background @ unit).max()),
            outcome,
            candidates[0].species if candidates else None,
        )
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError):
        return {"suppressed_reason": "index_unavailable"}


if __name__ == "__main__":
    build_index()
