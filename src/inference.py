"""Load trained recognition artifacts once and analyze wildlife observations."""

import json
import math
import os
import threading
from typing import Any

import joblib
import numpy as np
import torch
from scipy.signal import resample_poly

from .acoustic import encode_windows, legacy_inputs, load_detector, score_windows, transfer_scores
from .audio_model import AudioEncoder
from .audio_review import recover_unknowns, review_decisions, wildlife_evidence
from .birdnet_features import BIRDNET_ALIASES, BirdnetEncoder
from .config import MODELS, SAMPLE_RATE, WINDOW_SECONDS
from .features import (
    audio_quality,
    audio_window,
    image_quality,
    spectrogram,
)
from .open_set import assess
from .schemas import Candidate, ImageRegion, ModalityEvidence, Segment
from .vision_model import embed_images, load_encoder


def candidates_from(probabilities, classes, modality, limit=5, minimum=0.025):
    return [
        Candidate(
            species=classes[index],
            confidence=float(probabilities[index]),
            modalities=[modality],
        )
        for index in np.argsort(probabilities)[::-1][:limit]
        if probabilities[index] >= minimum
    ]


def _resolve_device(device=None):
    choice = (device or os.environ.get("BIOMATRIX_DEVICE", "auto")).strip().lower()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice in ("cpu", "cuda"):
        if choice == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but not available")
        return torch.device(choice)
    raise ValueError(f"Unknown device: {choice}")


class WildlifeModels:
    def __init__(self, audio_variant="baseline", device=None):
        if audio_variant not in (
            "baseline",
            "candidate",
            "hybrid",
            "targeted",
            "expanded",
            "screened",
            "screened_full",
            "margin_review",
            "noise_review",
        ):
            raise ValueError("Unknown audio variant")
        self.audio_variant = audio_variant
        self.use_review = audio_variant in ("margin_review", "noise_review")
        self.use_expanded = audio_variant in ("expanded", "screened")
        torch.set_num_threads(4)
        self.device = _resolve_device(device)
        self.lock = threading.RLock()
        self._audio_meta_loaded = False
        self._audio_classes: Any = None
        self._audio_prototypes: Any = None
        self._audio_calibration: Any = None
        self._audio_fallback: Any = None
        self._audio_loaded = False
        self._birdnet: Any = None
        self._transfer: Any = None
        self._call_detector: Any = None
        self._expanded: Any = None
        self._expanded_threshold: Any = None
        self._legacy: Any = None
        self._legacy_matched: Any = None
        self._vision_meta_loaded = False
        self._vision_loaded = False
        self._vision_choice: Any = None
        self._vision_bundle: Any = None
        self._vision_name: Any = None
        self._vision_classes: Any = None
        self._vision_classifier: Any = None
        self._vision_prototypes: Any = None
        self._vision_calibration: Any = None
        self._vision_encoder: Any = None
        self.detector: Any = None

    def _ensure_audio_meta(self):
        if self._audio_meta_loaded:
            return
        with self.lock:
            if self._audio_meta_loaded:
                return
            audio = torch.load(MODELS / "audio.pt", map_location="cpu", weights_only=True)
            self._audio_classes = audio["classes"]
            self._audio_prototypes = np.asarray(audio["prototypes"])
            self._audio_calibration = audio["calibration"]
            self._audio_meta_loaded = True

    def _ensure_audio_fallback(self):
        if self._audio_fallback is not None:
            return self._audio_fallback
        with self.lock:
            if self._audio_fallback is not None:
                return self._audio_fallback
            self._ensure_audio_meta()
            audio = torch.load(MODELS / "audio.pt", map_location="cpu", weights_only=True)
            model = AudioEncoder(len(self._audio_classes))
            model.load_state_dict(audio["state"])
            self._audio_fallback = model.to(self.device).eval()
            return self._audio_fallback

    def _ensure_audio_models(self):
        if self._audio_loaded:
            return
        with self.lock:
            if self._audio_loaded:
                return
            self._ensure_audio_meta()
            folder = (
                MODELS
                if self.audio_variant == "baseline" or self.use_review or self.use_expanded
                else MODELS / "acoustic_candidate"
            )
            if self.audio_variant == "targeted":
                folder = MODELS / "acoustic_targeted"
            elif self.audio_variant == "screened_full":
                folder = MODELS / "birdnet_screened"
            if self.audio_variant != "baseline" or (folder / "birdnet_transfer.joblib").exists():
                transfer = joblib.load(folder / "birdnet_transfer.joblib")
                if transfer["classes"] != self._audio_classes:
                    raise ValueError("Acoustic checkpoints disagree on species ordering")
                if self.use_review and (
                    transfer.get("aliases") or not transfer.get("use_global_context")
                ):
                    raise ValueError("Audio review requires the original BirdNET classifier")
                aliases = (
                    BIRDNET_ALIASES
                    if self.use_expanded or self.use_review
                    else transfer.get("aliases")
                )
                self._birdnet = BirdnetEncoder(
                    self.device,
                    transfer["classes"],
                    aliases,
                    separate_human=self.audio_variant == "noise_review",
                )
                if self.use_review and not self._birdnet.matched.all():
                    raise ValueError("Missing species in mapped review vocabulary")
                self._transfer = transfer
                if self.use_expanded:
                    from .audio_expansion import EXPERIMENT

                    if self.audio_variant == "screened":
                        heads = joblib.load(EXPERIMENT.parent / "perch" / "heads.joblib")
                        self._expanded = heads["models"]["bird"]
                        self._expanded_threshold = heads["thresholds"]["bird_expanded"]
                    else:
                        heads = joblib.load(EXPERIMENT / "heads.joblib")
                        self._expanded = heads["models"][heads["selected"]]
                        self._expanded_threshold = heads["thresholds"][heads["selected"]]
                    if heads["classes"] != self._audio_classes or transfer.get("aliases"):
                        raise ValueError("Expanded head does not match baseline")
                elif not self.use_review and self.audio_variant not in (
                    "baseline",
                    "screened_full",
                ):
                    self._call_detector = load_detector(transfer, self.device)
                if self.audio_variant == "hybrid":
                    self._legacy = joblib.load(MODELS / "birdnet_transfer.joblib")
                    if self._legacy["classes"] != self._audio_classes or self._legacy.get(
                        "aliases"
                    ):
                        raise ValueError("Expected the original BirdNET classifier for gating")
                    self._legacy_matched = self._birdnet.exact_matched
            self._audio_loaded = True

    def _ensure_vision_meta(self):
        if self._vision_meta_loaded:
            return
        with self.lock:
            if self._vision_meta_loaded:
                return
            choice = (
                json.loads((MODELS / "vision_selection.json").read_text())["prefix"]
                if (MODELS / "vision_selection.json").exists()
                else "vision"
            )
            vision = joblib.load(MODELS / f"{choice}.joblib")
            self._vision_choice = choice
            self._vision_bundle = vision
            self._vision_name = (
                "DINOv2 self-supervised visual embeddings"
                if choice == "dino"
                else "Pretrained visual embeddings"
            )
            self._vision_classifier = vision["classifier"]
            self._vision_classes = vision["classes"]
            self._vision_prototypes = vision["prototypes"]
            self._vision_calibration = vision["calibration"]
            self._vision_meta_loaded = True

    def _ensure_vision_models(self):
        if self._vision_loaded:
            return
        with self.lock:
            if self._vision_loaded:
                return
            self._ensure_vision_meta()
            backbone = self._vision_bundle.get("backbone", "resnet18")
            self._vision_encoder = load_encoder(self.device, backbone)
            self._vision_bundle = None
            self._vision_loaded = True

    @property
    def audio_classes(self):
        self._ensure_audio_meta()
        return self._audio_classes

    @property
    def audio_prototypes(self):
        self._ensure_audio_meta()
        return self._audio_prototypes

    @property
    def audio_calibration(self):
        self._ensure_audio_meta()
        return self._audio_calibration

    @property
    def audio(self):
        return self._ensure_audio_fallback()

    @property
    def birdnet(self):
        self._ensure_audio_models()
        return self._birdnet

    @property
    def transfer(self):
        self._ensure_audio_models()
        return self._transfer

    @property
    def call_detector(self):
        self._ensure_audio_models()
        return self._call_detector

    @property
    def expanded(self):
        self._ensure_audio_models()
        return self._expanded

    @property
    def expanded_threshold(self):
        self._ensure_audio_models()
        return self._expanded_threshold

    @property
    def legacy(self):
        self._ensure_audio_models()
        return self._legacy

    @property
    def legacy_matched(self):
        self._ensure_audio_models()
        return self._legacy_matched

    @property
    def vision_name(self):
        self._ensure_vision_meta()
        return self._vision_name

    @property
    def vision_classes(self):
        self._ensure_vision_meta()
        return self._vision_classes

    @property
    def vision_classifier(self):
        self._ensure_vision_meta()
        return self._vision_classifier

    @property
    def vision_prototypes(self):
        self._ensure_vision_meta()
        return self._vision_prototypes

    @property
    def vision_calibration(self):
        self._ensure_vision_meta()
        return self._vision_calibration

    @property
    def vision_encoder(self):
        self._ensure_vision_models()
        return self._vision_encoder

    def analyze_audio(self, samples, sample_rate=32000):
        duration = len(samples) / sample_rate
        base_samples = (
            resample_poly(samples, SAMPLE_RATE, sample_rate).astype(np.float32)
            if sample_rate != SAMPLE_RATE
            else samples
        )
        starts = list(range(max(1, math.ceil(duration / WINDOW_SECONDS))))
        starts = [start * WINDOW_SECONDS for start in starts]
        clips = [audio_window(base_samples, start) for start in starts]
        if self.birdnet is not None:
            if sample_rate != 32000:
                samples = resample_poly(samples, 32000, sample_rate).astype(np.float32)
            width = 128000
            source_clips = []
            for start in starts:
                offset = int(32000 * start)
                clip = samples[offset : offset + width]
                source_clips.append(np.pad(clip, (0, max(0, width - len(clip)))))
            use_context = self.transfer.get("use_global_context", False)
            with self.lock:
                chunks = [
                    encode_windows(
                        self.birdnet, source_clips[i : i + 12], self.call_detector, use_context
                    )
                    for i in range(0, len(source_clips), 12)
                ]
            prior, embeddings, context, calls = [
                np.concatenate(parts) if parts[0] is not None else None for parts in zip(*chunks)
            ]
            if self.use_expanded or self.use_review:
                matched = self.birdnet.exact_matched
                original, outside = legacy_inputs(prior, context[:, :2], matched)
                probabilities, noise, novelty, outcomes = score_windows(
                    self.transfer, original, embeddings, outside, matched
                )
                if self.use_expanded:
                    probabilities = transfer_scores(embeddings, prior, self.expanded)
                elif self.audio_variant == "noise_review":
                    outcomes = recover_unknowns(
                        outcomes,
                        novelty,
                        self.transfer["calibration"],
                        wildlife_evidence(prior, context),
                    )
                else:
                    outcomes = review_decisions(probabilities, prior, context, outcomes)
            else:
                probabilities, noise, novelty, outcomes = score_windows(
                    self.transfer, prior, embeddings, context, self.birdnet.matched, calls
                )
            if self.audio_variant == "hybrid":
                original, outside = legacy_inputs(prior, context, self.legacy_matched)
                _, noise, novelty, outcomes = score_windows(
                    self.legacy, original, embeddings, outside, self.legacy_matched
                )
        else:
            features = (
                torch.from_numpy(np.stack([spectrogram(clip) for clip in clips]))
                .unsqueeze(1)
                .to(self.device)
            )
            with self.lock, torch.inference_mode():
                logits, noise_logits, embeddings = self.audio(features)
            probabilities = logits.sigmoid().cpu().numpy()
            noise = noise_logits.sigmoid().cpu().numpy()
            embeddings = embeddings.cpu().numpy()
            novelty, outcomes = assess(
                probabilities,
                embeddings,
                noise,
                self.audio_prototypes,
                self.audio_calibration,
            )
        quality = [audio_quality(clip) for clip in clips]
        # Strongly silent samples are explicitly handled as low-quality false detections.
        for index, value in enumerate(quality):
            if value < 0.025:
                outcomes[index] = "noise"

        def segment_threshold(index, outcome):
            if outcome == "unknown":
                return 0.0
            if self.use_expanded:
                # As in evaluation, keep the leading candidate below the multilabel cutoff.
                return min(self.expanded_threshold, probabilities[index].max())
            if self.audio_variant == "screened_full":
                return min(
                    self.transfer["calibration"]["species_threshold"],
                    float(probabilities[index].max()),
                )
            if self.call_detector:
                return self.transfer["calibration"]["species_threshold"]
            return 0.15

        segments = [
            Segment(
                start=start,
                end=min(duration, start + WINDOW_SECONDS),
                classification=outcome,
                candidates=candidates_from(
                    probabilities[index],
                    self.audio_classes,
                    "audio",
                    limit=4,
                    minimum=segment_threshold(index, outcome),
                ),
                novelty_score=float(novelty[index]),
                noise_score=float(noise[index]),
            )
            for index, (start, outcome) in enumerate(zip(starts, outcomes))
        ]
        useful = [i for i, outcome in enumerate(outcomes) if outcome != "noise"]
        if not useful:
            outcome = "noise"
            useful = list(range(len(outcomes)))
        else:
            known = sum(outcomes[i] == "known" for i in useful)
            unfamiliar = sum(outcomes[i] == "unknown" for i in useful)
            outcome = (
                "known"
                if known >= max(1, unfamiliar * 2)
                else "unknown"
                if unfamiliar > known
                else "ambiguous"
            )
        maxima = probabilities[useful].max(axis=0)
        minimum = min(0.025, maxima.max()) if self.use_expanded else 0.025
        candidates = (
            []
            if outcome == "noise"
            else candidates_from(maxima, self.audio_classes, "audio", minimum=minimum)
        )
        notes = ["Four-second windows, multilabel acoustic predictions."]
        if self.birdnet is not None:
            notes.append("BirdNET 3.0 embeddings and locally calibrated wildlife classifier.")
        if self.audio_variant == "margin_review":
            notes.append(
                "Experimental audio review uses the species margin and mapped BirdNET scores."
            )
        if self.audio_variant == "noise_review":
            notes.append(
                "Experimental noise review can flag a possible unfamiliar animal despite a "
                "high noise score. The original noise and novelty scores are preserved."
            )
        if self.use_expanded:
            notes.append(
                "Experimental external audio classifier with the default rejection policy."
            )
        if self.call_detector is not None:
            notes.append(f"Time-frequency call detector with {self.audio_variant} decision policy.")
        if any(
            len([candidate for candidate in segment.candidates if candidate.confidence >= 0.35]) > 1
            for segment in segments
        ):
            notes.append(
                "Multiple species candidates occur within a recording window; overlapping calls are possible."
            )
        return ModalityEvidence(
            modality="audio",
            classification=outcome,
            candidates=candidates,
            confidence=float(maxima.max()),
            novelty_score=float(novelty[useful].max()),
            noise_score=float(noise.mean()),
            quality=float(np.mean(quality)),
            segments=segments,
            notes=notes,
        )

    def animal_regions(self, image):
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )
        from torchvision.transforms.functional import to_tensor

        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        torch.hub.set_dir(str(MODELS / "torch-cache"))
        cache = MODELS / "torch-cache" / "checkpoints" / weights.url.split("/")[-1]
        if not cache.exists():
            return []
        if self.detector is None:
            self.detector = (
                fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).to(self.device).eval()
            )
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
        with torch.inference_mode():
            output = self.detector([to_tensor(image).to(self.device)])[0]
        regions = []
        crops = []
        for raw_box, label, score in zip(
            output["boxes"].cpu().numpy(),
            output["labels"].cpu().numpy(),
            output["scores"].cpu().numpy(),
        ):
            if float(score) < 0.50 or categories[label] not in wildlife:
                continue
            box = [
                max(0, float(raw_box[0])),
                max(0, float(raw_box[1])),
                min(image.width, float(raw_box[2])),
                min(image.height, float(raw_box[3])),
            ]
            if box[2] - box[0] < 12 or box[3] - box[1] < 12:
                continue
            regions.append(
                ImageRegion(
                    box=[
                        box[0] / image.width,
                        box[1] / image.height,
                        box[2] / image.width,
                        box[3] / image.height,
                    ],
                    category=categories[label],
                    confidence=float(score),
                )
            )
            crops.append(image.crop(tuple(map(int, box))))
            if len(regions) == 6:
                break
        if crops:
            embeddings = embed_images(self.vision_encoder, crops, self.device)
            fitted = list(self.vision_classifier.classes_)
            all_probs = self.vision_classifier.predict_proba(embeddings)
            probs = all_probs[:, [fitted.index(name) for name in self.vision_classes]]
            noise = all_probs[:, fitted.index("__empty__")]
            _, outcomes = assess(
                probs,
                embeddings,
                noise,
                self.vision_prototypes,
                self.vision_calibration,
            )
            for i, region in enumerate(regions):
                if outcomes[i] == "known":
                    region.candidates = candidates_from(
                        probs[i], self.vision_classes, "image", limit=3
                    )
        return regions

    def analyze_image(self, image):
        with self.lock:
            embedding = embed_images(self.vision_encoder, [image], self.device)
        all_probs = self.vision_classifier.predict_proba(embedding)
        fitted = list(self.vision_classifier.classes_)
        probabilities = all_probs[:, [fitted.index(name) for name in self.vision_classes]]
        noise = all_probs[:, fitted.index("__empty__")]
        novelty, outcomes = assess(
            probabilities,
            embedding,
            noise,
            self.vision_prototypes,
            self.vision_calibration,
        )
        quality = image_quality(image)
        outcome = outcomes[0]
        if quality < 0.08 and outcome == "known":
            outcome = "ambiguous"
        candidates = (
            []
            if outcome == "noise"
            else candidates_from(probabilities[0], self.vision_classes, "image")
        )
        with self.lock:
            regions = self.animal_regions(image)
        if regions and outcome == "noise":
            outcome = "ambiguous"
        if len(regions) > 1:
            by_species = {candidate.species: candidate for candidate in candidates}
            for region in regions:
                for candidate in region.candidates:
                    if (
                        candidate.species not in by_species
                        or candidate.confidence > by_species[candidate.species].confidence
                    ):
                        by_species[candidate.species] = candidate
            candidates = sorted(by_species.values(), key=lambda candidate: -candidate.confidence)[
                :5
            ]
        return ModalityEvidence(
            modality="image",
            classification=outcome,
            candidates=candidates,
            confidence=float(probabilities.max()),
            novelty_score=float(novelty[0]),
            noise_score=float(noise[0]),
            quality=quality,
            regions=regions,
            notes=[
                self.vision_name + " and local species classifier.",
                "Image quality may affect identification.",
            ]
            if quality < 0.5
            else [self.vision_name + " and local species classifier."],
        )


_instance = None
_initialization_lock = threading.Lock()


def get_models(device=None):
    global _instance
    target = _resolve_device(device)
    with _initialization_lock:
        if _instance is None or _instance.device != target:
            _instance = WildlifeModels(device=target.type)
        return _instance
