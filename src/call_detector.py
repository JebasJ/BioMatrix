"""Short call detector with explicit time and frequency supervision for soundscapes."""

import torch
from torch import nn
from torch.nn import functional as F

# At 32 kHz a 1024-point FFT has 31.25 Hz bins. Keep 0–12 kHz.
RATE = 32000
SAMPLES = RATE * 4
BINS = 384
FRAMES = 200
FREQ_CELLS = BINS // 16
TIME_CELLS = FRAMES // 8


def call_spectra(waveforms):
    """Remove the local stationary spectrum while preserving short spectral peaks."""
    window = torch.hann_window(1024, device=waveforms.device)
    spectrum = torch.stft(waveforms, 1024, 320, window=window, return_complex=True)
    mag = spectrum[:, :BINS, : FRAMES * 2].abs()
    peak = mag.amax(dim=(1, 2), keepdim=True)
    log_mag = torch.log(mag + peak * 0.0001 + 1e-8)
    relative = log_mag - log_mag.median(-1, keepdim=True).values
    return F.max_pool2d(relative.unsqueeze(1), (1, 2)).clamp(-1, 5)


def block(channels, out, pool):
    return nn.Sequential(
        nn.Conv2d(channels, out, 3, padding=1, bias=False),
        nn.BatchNorm2d(out),
        nn.SiLU(),
        nn.Conv2d(out, out, 3, padding=1, bias=False),
        nn.BatchNorm2d(out),
        nn.SiLU(),
        nn.MaxPool2d(pool),
    )


class CallDetector(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            block(16, 24, 2),
            block(24, 48, 2),
            block(48, 64, (2, 1)),
        )
        # Give the detector absolute pitch as well as translation-invariant shapes.
        self.register_buffer("pitch", torch.linspace(-1, 1, FREQ_CELLS).view(1, 1, -1, 1))
        self.head = nn.Sequential(
            nn.Conv2d(65, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(96, num_classes, 1),
        )
        nn.init.constant_(self.head[-1].bias, -3)

    def forward(self, features):
        z = self.local(features)
        pitch = self.pitch.expand(len(z), -1, -1, z.shape[-1])
        return self.head(torch.cat((z, pitch), dim=1))


def predict_calls(model, spectra):
    """Peak score per species across time and pitch, before sigmoid."""
    with torch.inference_mode():
        return model(spectra.float()).amax((2, 3)).cpu().numpy()
