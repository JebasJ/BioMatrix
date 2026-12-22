"""Audio signal processing and image preparation shared by training and inference."""

import subprocess
from functools import lru_cache
from math import gcd

import numpy as np
import soundfile as sf
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.signal import resample_poly

from .config import SAMPLE_RATE, WINDOW_SECONDS

N_FFT = 512
HOP = 256
N_MELS = 64
AUDIO_LENGTH = int(SAMPLE_RATE * WINDOW_SECONDS)


def decode_audio(
    path, max_seconds=None, sample_rate_target=SAMPLE_RATE, *, local_only=False, start_seconds=0
):
    """Decode mono float32 from start_seconds to the absolute max_seconds cutoff."""
    if start_seconds < 0:
        raise ValueError("Negative audio offset")
    trim = int(start_seconds * sample_rate_target)
    try:
        with sf.SoundFile(str(path)) as file:
            sample_rate = file.samplerate
            frames = int(max_seconds * sample_rate) if max_seconds else -1
            # Direct seeking preserves native-rate lossless samples exactly. For resampling,
            # keep the prefix so the filter has the same context at the left boundary.
            if trim and sample_rate == sample_rate_target and file.format in {"FLAC", "WAV"}:
                file.seek(min(trim, len(file)))
                if frames >= 0:
                    frames = max(0, frames - trim)
                trim = 0
            samples = file.read(
                frames=frames,
                dtype="float32",
                always_2d=True,
            ).mean(axis=1)
        if sample_rate != sample_rate_target:
            divisor = gcd(sample_rate, sample_rate_target)
            samples = resample_poly(
                samples, sample_rate_target // divisor, sample_rate // divisor
            ).astype(np.float32)
    except (RuntimeError, ValueError):
        trim = int(start_seconds * sample_rate_target)
        command = ["ffmpeg", "-v", "error"]
        if local_only:
            command += ["-protocol_whitelist", "file,pipe"]
        command += ["-i", str(path)]
        if max_seconds:
            command += ["-t", str(max_seconds)]
        command += ["-ac", "1", "-ar", str(sample_rate_target), "-f", "f32le", "-"]
        try:
            result = subprocess.run(command, capture_output=True, check=True, timeout=90)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise ValueError("Audio file could not be decoded") from exc
        samples = np.frombuffer(result.stdout, dtype="<f4").copy()
    samples = samples[trim:]
    if len(samples) == 0:
        raise ValueError("Audio recording is empty")
    return np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def audio_window(samples, offset=0):
    start = max(0, round(offset * SAMPLE_RATE))
    clip = samples[start : start + AUDIO_LENGTH]
    return np.pad(clip, (0, max(0, AUDIO_LENGTH - len(clip))))[:AUDIO_LENGTH].astype(np.float32)


@lru_cache(maxsize=1)
def mel_filterbank():
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10 ** (mel / 2595.0) - 1.0)
    edges = mel_to_hz(np.linspace(hz_to_mel(50), hz_to_mel(SAMPLE_RATE / 2), N_MELS + 2))
    frequencies = np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    filters = np.maximum(
        0,
        np.minimum(
            (frequencies[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None],
            (edges[2:, None] - frequencies[None, :]) / (edges[2:] - edges[1:-1])[:, None],
        ),
    )
    filters /= np.maximum(filters.sum(axis=1, keepdims=True), 1e-8)
    return filters.astype(np.float32)


def spectrogram(samples):
    clip = audio_window(samples)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(clip, (N_FFT // 2, N_FFT // 2)), N_FFT
    )[::HOP]
    powers = np.abs(np.fft.rfft(frames * np.hanning(N_FFT).astype(np.float32), axis=-1)) ** 2 / (
        N_FFT**2
    )
    mel = mel_filterbank() @ powers.T.astype(np.float32)
    db = 10 * np.log10(np.maximum(mel, 1e-10))
    # Preserve relative spectral structure and a useful absolute energy scale.
    return np.clip((db + 85) / 85, 0, 1).astype(np.float32)


def audio_quality(samples):
    energy = float(np.sqrt(np.mean(samples**2)))
    clipping = float(np.mean(np.abs(samples) >= 0.99))
    return float(np.clip(energy / 0.015, 0, 1) * (1 - min(clipping * 8, 0.8)))


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_quality(image):
    array = np.asarray(ImageOps.grayscale(image.resize((128, 128))), dtype=np.float32) / 255
    detail = np.mean(np.abs(np.diff(array, axis=0))) + np.mean(np.abs(np.diff(array, axis=1)))
    lighting = min(float(array.mean()) / 0.18, (1 - float(array.mean())) / 0.18, 1)
    return float(np.clip(detail / 0.035, 0, 1) * np.clip(lighting, 0, 1))


def augment_image(image, rng):
    image = ImageOps.mirror(image) if rng.random() < 0.5 else image.copy()
    image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.65, 1.3)))
    if rng.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.6, 2.4))))
    if rng.random() < 0.35:
        width, height = image.size
        patch_w, patch_h = int(width * 0.15), int(height * 0.2)
        left, top = (
            int(rng.integers(max(1, width - patch_w))),
            int(rng.integers(max(1, height - patch_h))),
        )
        image.paste((38, 42, 32), (left, top, left + patch_w, top + patch_h))
    return image
