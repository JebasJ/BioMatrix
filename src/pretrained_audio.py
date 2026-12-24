"""Read-only global retrieval. No score here enters a local decision."""
import csv
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.special import expit

from .birdnet_features import BIRDNET_ALIASES
from .config import MODELS, ROOT
from .schemas import GlobalMatch

BASE = Path(os.getenv("BIOMATRIX_EXT_MODELS") or "/mnt/hdd2/BioMatrix/models")


def model_path(subpath):
    """Use an explicit external root, then a local artifact, then the desktop root."""
    if os.getenv("BIOMATRIX_EXT_MODELS"):
        return BASE / subpath
    local = MODELS / subpath
    return local if local.exists() else BASE / subpath

BIRD = "birdnet_v3_global"
PERCH = "perch_v2_global"
CLAP = "animalclap_open_vocab"
LABELS = {BIRD: "BirdNET 3.0 (11,725)", PERCH: "Perch v2 (14,795)",
          CLAP: "AnimalCLAP (open-vocab)"}
logger = logging.getLogger(__name__)
_perch_lock = Lock()
_clap_lock = Lock()
_worker = ThreadPoolExecutor(max_workers=1)
_pending = None


@lru_cache(maxsize=1)
def atlas():
    records = json.loads((ROOT / "frontend/public/data/species_atlas.json").read_text())
    return {s["scientific_name"]: s for s in records["species"]}


@lru_cache(maxsize=1)
def bird_labels():
    path = MODELS / "birdnet/acoustic-models/v3.0/labels_raw-88d976477fac.csv"
    labels = []
    with path.open(newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if int(row["ix"]) != i:
                raise ValueError("Misaligned BirdNET index")
            labels.append((row["scientific_name"], row["common_name_en"] or row["common_name"],
                           row["taxon_group"]))
    if len(labels) != 11725:
        raise ValueError("Unexpected BirdNET vocabulary")
    return labels


@lru_cache(maxsize=1)
def perch_labels():
    folder = model_path("perch_v2")
    names = (folder / "labels.csv").read_text().splitlines()[1:]
    codes = (folder / "perch_v2_ebird_classes.csv").read_text().splitlines()[1:]
    if len(names) != 14795:
        raise ValueError("Unexpected Perch vocabulary")
    taxonomy = {n: (c, g) for n, c, g in bird_labels()}
    genera = {n.split()[0]: g for n, _, g in bird_labels()}
    labels = []
    for name, code in zip(names, codes, strict=True):
        if not re.fullmatch(r"[A-Z][a-z]+ [a-z]+", name):
            labels.append((name, "", "Sound"))
            continue
        group = "Aves" if code != "no_ebird_code" else genera.get(name.split()[0], "Unknown")
        common, group = taxonomy.get(name, ("", group))
        labels.append((name, common, group))
    return labels


def rank(scores, labels, source, classes):
    """Rank within one model. Perch margins use logits because sigmoid saturates."""
    values = np.asarray(scores)
    if values.ndim != 2 or values.shape[1] != len(labels) or not np.isfinite(values).all():
        raise ValueError("Invalid global score matrix")
    peak = values.max(axis=0)
    order = np.argsort(-peak, kind="stable")
    local = set(classes) | {BIRDNET_ALIASES.get(n, n) for n in classes}
    result = []
    seen = set()
    for pos, i in enumerate(order):
        value = float(peak[i])
        if value < {BIRD: 0.08, PERCH: 8.0, CLAP: 0.35}[source]:
            break
        name, common, group = labels[i]
        if name in seen or name == "Homo sapiens" or group in {
            "Sound", "Anthropogenic", "Music", "Geophony"
        }:
            continue
        seen.add(name)
        entry = atlas().get(name, {})
        group = entry.get("taxon_class", group)
        gap = value - float(peak[order[1]]) if len(order) > 1 else 0
        # Field frogs and CLAP have insufficient species-level validation for promotion.
        strong = pos == 0 and group == "Aves" and (
            (source == BIRD and value >= 0.5 and gap >= 0.2)
            or (source == PERCH and value >= 10 and gap >= 2.5)
        )
        result.append(GlobalMatch(
            source=source, source_label=LABELS[source], scientific_name=name,
            common_name=entry.get("common_name") or common or "",
            taxon_group=group, in_trained_vocab=name in local,
            in_atlas=bool(entry), atlas_slug=entry.get("id"),
            score=float(expit(value)) if source == PERCH else value,
            score_kind="cosine_similarity" if source == CLAP else "raw_probability",
            strong_match=strong,
        ))
        if len(result) == 5:
            break
    return result


@lru_cache(maxsize=1)
def perch_session():
    from .perch import PerchEncoder

    # Reuse the verified CPU loader. Global inference reads the unsliced label head.
    return PerchEncoder(["Pavo cristatus"], device="cpu", model_dir=model_path("perch_v2")).session


def perch_scores(clips):
    from .perch import prepare_clips

    with _perch_lock:
        return perch_session().run(["label"], {"inputs": prepare_clips(clips)})[0]


@lru_cache(maxsize=1)
def clap_model():
    from .animalclap import AnimalCLAP

    with np.load(model_path("pretrained_global/animalclap_atlas_text.npz")) as data:
        labels = [(str(n), "", "Unknown") for n in data["names"]]
        matrix = data["embeddings"]
    if matrix.shape != (len(labels), 512) or not np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=1e-5
    ):
        raise ValueError("Invalid AnimalCLAP text index")
    return AnimalCLAP(), labels, matrix


def clap_matches(clip, classes):
    import torch

    model, labels, matrix = clap_model()
    with torch.inference_mode():
        return rank(model.audio([clip]).numpy() @ matrix.T, labels, CLAP, classes)


def bounded_clap(clip, classes):
    """One outstanding job at most. Never return a prior recording's results."""
    global _pending
    with _clap_lock:
        if _pending is not None and not _pending.done():
            return []
        job = _pending = _worker.submit(clap_matches, clip, classes)
    try:
        return job.result(timeout=0.6)
    except TimeoutError:
        return []


def merge(*groups):
    # Interleave ranks instead of comparing a cosine with a sigmoid.
    ranked = sorted(((not hit.strong_match, i, j, hit)
                     for j, group in enumerate(groups) for i, hit in enumerate(group)),
                    key=lambda row: row[:3])
    unique = {}
    for _, _, _, hit in ranked:
        if hit.scientific_name in unique:
            unique[hit.scientific_name].corroborating_sources.append(hit.source)
        else:
            unique[hit.scientific_name] = hit.model_copy(deep=True)
    return list(unique.values())[:5]


def global_review(outcome, clips, chunks, useful, classes):
    if outcome == "noise" or not len(clips) or not useful:
        return {"global_matches": [], "suppressed_reason": "noise_rejected"}
    active = [i for i in useful if np.mean(np.square(clips[i])) >= 0.000375**2]
    if not active:
        return {"global_matches": [], "suppressed_reason": "noise_rejected"}
    groups = []
    failures = []
    if chunks:
        try:
            groups.append(rank(np.concatenate(chunks)[active], bird_labels(), BIRD, classes))
        except Exception:
            logger.exception("BirdNET global lookup unavailable")
            failures.append(BIRD)
    if outcome in ("unknown", "ambiguous"):
        peaks = sorted(active, key=lambda i: -np.mean(np.square(clips[i])))[:3]
        try:
            logits = perch_scores([clips[i] for i in peaks])
            groups.append(rank(logits, perch_labels(), PERCH, classes))
        except Exception:
            logger.exception("Perch unavailable")
            failures.append(PERCH)
        if os.getenv("BIOMATRIX_ENABLE_ANIMALCLAP") == "1" and not any(
            hit.strong_match for group in groups for hit in group
        ):
            try:
                groups.append(bounded_clap(clips[peaks[0]], classes))
            except Exception:
                logger.exception("AnimalCLAP unavailable")
                failures.append(CLAP)
    matches = merge(*groups)
    reason = "model_unavailable" if failures and not matches else None
    return {"global_matches": matches, "suppressed_reason": reason}
