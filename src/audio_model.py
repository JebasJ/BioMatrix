"""Compact audio encoder with contrastive pretraining and multilabel classification."""

import torch
from torch import nn
from torch.nn import functional as F


class AudioEncoder(nn.Module):
    def __init__(self, num_species):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Linear(128 * 2 * 3, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.species_head = nn.Linear(192, num_species)
        self.noise_head = nn.Linear(192, 1)
        self.projection = nn.Sequential(
            nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 64)
        )

    def forward(self, spectrograms):
        embedding = self.encoder(spectrograms)
        return (
            self.species_head(embedding),
            self.noise_head(embedding).flatten(),
            F.normalize(embedding, dim=1),
        )

    def contrastive_embedding(self, spectrograms):
        return F.normalize(self.projection(self.encoder(spectrograms)), dim=1)


def augment_spectrogram(batch, noise_bank=None):
    """Time/frequency masking and intensity shifts; optional real noise mixing."""
    augmented = batch.clone() * torch.empty(
        (len(batch), 1, 1, 1), device=batch.device
    ).uniform_(0.85, 1.12)
    # Per-example independent masks avoid learning common artificial mask positions.
    for index in range(len(augmented)):
        time_width = int(torch.randint(5, 24, ()).item())
        start = int(torch.randint(max(1, augmented.shape[-1] - time_width), ()).item())
        augmented[index, :, :, start : start + time_width] = 0
        frequency_width = int(torch.randint(2, 8, ()).item())
        start = int(
            torch.randint(max(1, augmented.shape[-2] - frequency_width), ()).item()
        )
        augmented[index, :, start : start + frequency_width, :] = 0
    if noise_bank is not None and len(noise_bank):
        chosen = noise_bank[
            torch.randint(len(noise_bank), (len(batch),), device=batch.device)
        ]
        mix = torch.empty((len(batch), 1, 1, 1), device=batch.device).uniform_(0, 0.23)
        augmented = (1 - mix) * augmented + mix * chosen
    return (augmented + torch.randn_like(augmented) * 0.015).clamp(0, 1)


def contrastive_loss(first, second, temperature=0.15):
    embeddings = torch.cat([first, second])
    similarities = embeddings @ embeddings.T / temperature
    similarities.fill_diagonal_(-1e4)
    targets = (
        torch.arange(len(embeddings), device=embeddings.device) + len(first)
    ) % len(embeddings)
    return F.cross_entropy(similarities, targets)
