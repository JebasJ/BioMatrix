"""BirdNET 3.0 pretrained bioacoustic embeddings and local-vocabulary scores."""

import os

import numpy as np
import torch
from scipy.signal import resample_poly

from .config import MODELS, SAMPLE_RATE
from .prepare import canonical

# Both local species.csv (yebbul3) and BirdNET label this the Yellow-browed Bulbul.
# Preserve dataset names for joining visual predictions and ecological records.
BIRDNET_ALIASES = {"Iole indica": "Acritillas indica"}


def species_indices(classes, labels, aliases):
    by_name = {canonical(str(label).split("_", 1)[0]): i for i, label in enumerate(labels)}
    return [by_name.get(name, by_name.get(aliases.get(name), -1)) for name in classes]


class BirdnetEncoder:
    def __init__(self, device, classes, aliases=None, *, separate_human=False):
        os.environ.setdefault("BIRDNET_APP_DATA", str(MODELS / "birdnet"))
        import birdnet

        reference = birdnet.load("acoustic", "3.0", "pt")
        self.model_path = reference.model_path
        self.model = torch.jit.load(str(self.model_path), map_location=device).eval()
        self.device = device
        if reference.get_sample_rate() != 32000 or reference.get_segment_size_samples() != 96000:
            raise ValueError("Unexpected BirdNET sample rate or window size")
        # Legacy checkpoints used exact scientific names only.
        self.indices = species_indices(classes, reference.species_list, aliases or {})
        self.exact_matched = np.array(
            [i >= 0 for i in species_indices(classes, reference.species_list, {})]
        )
        self.matched = np.asarray([index >= 0 for index in self.indices])
        all_names = list(reference.species_list)
        noise_names = {
            "Gun",
            "Chainsaw",
            "Aircraft",
            "Boat",
            "Explosion",
            "Engine",
            "Fire",
            "Fireworks",
            "Hammer",
            "Motor vehicle",
            "Music",
            "Power tool",
            "Train",
            "Sawing",
            "Siren",
            "Vehicle horn",
        }
        noise_indices = {
            i for i, label in enumerate(all_names) if str(label).split("_", 1)[0] in noise_names
        }
        self.noise_indices = sorted(noise_indices)
        self.outside_indices = sorted(
            set(range(len(all_names))) - set(self.indices) - noise_indices
        )
        self.human_index = None
        if separate_human:
            self.human_index = all_names.index("Homo sapiens_Human")
            self.outside_indices.remove(self.human_index)
            self.outside_species = [
                str(all_names[i]).split("_", 1)[0] for i in self.outside_indices
            ]

    def context_scores(self, scores):
        """Keep the two classifier inputs intact. Optionally append fauna and human scores."""
        outside = scores[:, self.outside_indices].max(axis=1)
        noise = scores[:, self.noise_indices].max(axis=1)
        if self.human_index is None:
            return np.column_stack((outside, noise))
        human = scores[:, self.human_index]
        return np.column_stack((np.maximum(outside, human), noise, outside, human))

    def encode(self, clips, sample_rate=SAMPLE_RATE, return_context=False, *, global_scores=None):
        from math import gcd

        divisor = gcd(32000, sample_rate)
        arrays = np.stack(
            [
                resample_poly(clip, 32000 // divisor, sample_rate // divisor).astype(np.float32)
                if sample_rate != 32000
                else clip
                for clip in clips
            ]
        )
        # BirdNET is trained with 3-second windows. Pool two overlapping views across our 4-second window.
        width = 96000
        if arrays.shape[1] < width:
            arrays = np.pad(arrays, ((0, 0), (0, width - arrays.shape[1])))
        views = np.concatenate([arrays[:, :width], arrays[:, -width:]], axis=0)
        with torch.inference_mode():
            scores, embeddings = self.model(torch.from_numpy(views).to(self.device))
        scores = scores.cpu().numpy()
        embeddings = embeddings.cpu().numpy()
        count = len(arrays)
        scores = np.maximum(scores[:count], scores[count:])
        if global_scores is not None:
            global_scores.append(scores)
        embeddings = (embeddings[:count] + embeddings[count:]) / 2
        known = np.zeros((len(arrays), len(self.indices)), dtype=np.float32)
        known[:, self.matched] = scores[:, np.asarray(self.indices)[self.matched]]
        if return_context:
            return known, embeddings, self.context_scores(scores)
        return known, embeddings

    def encode_overlap_subviews(self, clips):
        """Pool three 2-second Hann-tapered sub-windows across each 4s clip for secondary callers."""
        arrays = np.stack([np.asarray(clip, dtype=np.float32) for clip in clips])
        if arrays.shape[1] < 128000:
            arrays = np.pad(arrays, ((0, 0), (0, 128000 - arrays.shape[1])))
        n = len(arrays)
        fade = np.ones(64000, dtype=np.float32)
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1600, dtype=np.float32) / 1600.0))
        fade[:1600] = ramp
        fade[-1600:] = ramp[::-1]
        z = np.zeros((n, 16000), dtype=np.float32)
        views = np.concatenate(
            [
                np.concatenate([z, arrays[:, :64000] * fade, z], axis=1),
                np.concatenate([z, arrays[:, 32000:96000] * fade, z], axis=1),
                np.concatenate([z, arrays[:, 64000:128000] * fade, z], axis=1),
            ],
            axis=0,
        )
        with torch.inference_mode():
            scores, _ = self.model(torch.from_numpy(views).to(self.device))
        scores = scores.cpu().numpy()
        pooled = np.maximum.reduce([scores[:n], scores[n : 2 * n], scores[2 * n :]])
        known = np.zeros((n, len(self.indices)), dtype=np.float32)
        known[:, self.matched] = pooled[:, np.asarray(self.indices)[self.matched]]
        return known


def combined_probabilities(classifier, features, prior, matched, weight):
    local = classifier.predict_proba(features)
    result = local.copy()
    result[:, matched] = (1 - weight) * local[:, matched] + weight * prior[:, matched]
    return result


def score_logits(scores):
    from scipy.special import logit

    return logit(np.clip(scores, 1e-6, 1 - 1e-6))


def acoustic_scores(bundle, embeddings, prior, calls):
    """Compare each bird's evidence with its own background score distribution."""
    from scipy.special import expit

    scale = bundle["score_stats"]
    bird = (score_logits(prior) - scale["prior_mean"]) / scale["prior_std"]
    detector = (calls - scale["calls_mean"]) / scale["calls_std"]
    w = bundle["call_weight"]
    score = (1 - w) * bird + w * detector
    if bundle["local_weight"]:
        local = score_logits(bundle["classifier"].predict_proba(embeddings))
        score = score + bundle["local_weight"] * local
    return expit(score - 2)


def outside_score(prior, context):
    """Compare strongest in- and out-of-vocabulary scores on the same raw scale."""
    from scipy.special import expit

    return expit(score_logits(context[:, 0]) - score_logits(prior.max(axis=1)))


class RidgeProbabilityClassifier:
    """L2-normalized Ridge head z-scored on original training and mapped to probabilities."""

    def __init__(self, weight, bias, mean, std):
        self.weight = np.asarray(weight, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def predict_proba(self, features):
        from scipy.special import expit

        x = np.asarray(features, dtype=np.float32)
        norm = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        z = ((x / norm) @ self.weight.T + self.bias - self.mean) / self.std
        return expit(z)
