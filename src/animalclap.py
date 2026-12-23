"""Isolated AnimalCLAP validation. The production CLI never imports Transformers."""

import csv
import hashlib
import json
import time

import numpy as np
import torch
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn.functional import normalize

from .acoustic import window_batches
from .audio_expansion import EXPANSION
from .audio_transfer import inputs
from .batch import offline
from .config import DATA, MODELS, PROCESSED
from .perch import OUT as PERCH
from .train_calls import load_inputs, session_splits

MODEL = EXPANSION / "models/animalclap"
CHECKPOINT = MODEL / "animalclap_epoch020.pth"
DIGEST = "653e7aecee42a8e7a28ab3f6d20b90d47399d74a9565ba039fda20a834085a00"
OUT = EXPANSION / "experiments/animalclap"


def prepare(clips):
    """Use the same four seconds as BirdNET, then resample and zero pad to ten seconds."""
    x = np.asarray(clips, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 128000 or not np.isfinite(x).all():
        raise ValueError("Expected four-second mono clips at 32 kHz")
    return np.pad(resample_poly(x, 3, 2, axis=1), ((0, 0), (0, 288000)))


class AnimalCLAP(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import ClapConfig, ClapFeatureExtractor, ClapModel, RobertaTokenizerFast

        with CHECKPOINT.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
                raise ValueError("Wrong AnimalCLAP checkpoint")
        # The checkpoint already includes the CLAP backbone. Only its configuration is needed.
        self.backbone = ClapModel(ClapConfig.from_pretrained(MODEL, local_files_only=True))
        self.logit_scale = nn.Parameter(torch.zeros(()))
        self.audio_head = nn.Module()
        self.text_head = nn.Module()
        for head in (self.audio_head, self.text_head):
            head.net = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512))
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=True)
        self.features = ClapFeatureExtractor.from_pretrained(MODEL, local_files_only=True)
        self.tokenizer = RobertaTokenizerFast.from_pretrained(MODEL, local_files_only=True)
        self.eval()

    def text(self, names):
        tokens = self.tokenizer(names, padding=True, return_tensors="pt").to(
            self.logit_scale.device
        )
        return normalize(self.text_head.net(self.backbone.get_text_features(**tokens)), dim=-1)

    def audio(self, clips):
        batch = self.features(list(prepare(clips)), sampling_rate=48000, return_tensors="pt")
        features = self.backbone.get_audio_features(
            input_features=batch.input_features.to(self.logit_scale.device)
        )
        return normalize(self.audio_head.net(features), dim=-1)


def rank_metrics(scores, y):
    """A hit is any reference label in the returned top k, also for overlapping calls."""
    if (
        scores.shape != y.shape
        or not len(y)
        or not y.any(axis=1).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected aligned, labelled and finite scores")
    order = np.argsort(-scores, axis=1, kind="stable")
    hits = np.take_along_axis(y, order, axis=1)
    return {
        "windows": len(y),
        "top1": int(hits[:, 0].sum()),
        "top5": int(hits[:, :5].any(axis=1).sum()),
    }


@torch.inference_mode()
def benchmark():
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    torch.use_deterministic_algorithms(True)
    rows, classes = load_inputs()
    idx = np.flatnonzero(
        (session_splits(rows) == "validation") & [r["kind"] == "known" for r in rows]
    )
    val = inputs(rows, classes, MODELS / "birdnet_features_mapped.npz").subset(idx)
    perch = inputs(rows, classes, PERCH / "original.npz").subset(idx)
    archive_rows = [
        json.loads(line) for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    with np.load(MODELS / "birdnet_validation.npz") as saved:
        manifest = [archive_rows[i] for i in saved["indices"]]
        known = np.array([r["kind"] == "known" for r in manifest])
        if any(r["split"] != "validation" for r in manifest) or [
            r["id"] for r in manifest if r["kind"] == "known"
        ] != [r["id"] for r in val.rows]:
            raise ValueError("Misaligned BirdNET validation rows")
        baseline = saved["probabilities"][known]
    if classes != json.loads((MODELS / "birdnet_metrics.json").read_text())["classes"]:
        raise ValueError("Different class order")
    with (DATA / "Western_Ghats/species.csv").open(newline="") as f:
        names = {r["Scientific Name"]: r["Common Name"] for r in csv.DictReader(f)}
    names = [names[s] for s in classes]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = AnimalCLAP().to(device)
    labels = encoder.text(names)
    t = time.perf_counter()
    similarities = np.empty_like(baseline)
    seen = []
    for indices, clips in window_batches(val.rows, batch_size=16):
        similarities[indices] = (encoder.audio(clips) @ labels.T).cpu().numpy()
        seen.extend(indices)
    if sorted(seen) != list(range(len(idx))):
        raise ValueError("Missing or repeated validation clips")
    elapsed = time.perf_counter() - t
    methods = {
        "birdnet_default": baseline,
        "birdnet_mapped_prior": val.prior,
        "perch_prior": perch.prior,
        "animalclap_common_names": similarities,
    }
    report = {
        "scope": "Known validation windows only. Zero-shot names versus encoder scores and production classifier. Pretraining overlap cannot be excluded.",
        "checkpoint_sha256": DIGEST,
        "common_names": names,
        "device": device,
        "animalclap_decode_and_score_seconds": elapsed,
        "results": {name: rank_metrics(scores, val.y) for name, scores in methods.items()},
    }
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / "validation.npz", classes=classes, ids=[r["id"] for r in val.rows], **methods
    )
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["results"]), round(elapsed, 1), "seconds")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        benchmark()
