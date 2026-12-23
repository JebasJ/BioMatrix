"""Cache standardized log-mel features and training-only waveform augmentation."""

import json
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .config import PROCESSED, ROOT, SEED
from .features import audio_window, decode_audio, spectrogram
from .prepare import load_manifest


def mix(first, second, gain=0.7):
    scale = np.sqrt(np.mean(first**2) + 1e-9) / np.sqrt(np.mean(second**2) + 1e-9)
    result = first + gain * scale * second
    return (result / max(1, np.abs(result).max())).astype(np.float32)


def main():
    observations = [item for item in load_manifest() if item.modality == "audio"]
    by_path = defaultdict(list)
    for item in observations:
        by_path[item.path].append(item)
    features, metadata, failures = [], [], []
    rng = np.random.default_rng(SEED)
    known_samples, noise_samples = [], []
    with threadpool_limits(limits=1):
        for index, (path, items) in enumerate(by_path.items()):
            try:
                samples = decode_audio(ROOT / path)
            except (ValueError, RuntimeError, OSError) as exc:
                failures.append({"path": path, "error": str(exc)[:200]})
                continue
            for item in items:
                clip = audio_window(samples, item.offset)
                features.append(spectrogram(clip).astype(np.float16))
                metadata.append(item.model_dump())
                if item.split == "train":
                    if item.kind == "known" and rng.random() < 0.22:
                        known_samples.append((clip, item))
                    elif item.kind == "noise" and rng.random() < 0.3:
                        noise_samples.append((clip, item))
            if (index + 1) % 150 == 0:
                print(
                    f"Audio files {index + 1}/{len(by_path)}, windows {len(features)}",
                    flush=True,
                )
        # Synthetic audio comes only from training groups. Both source labels are retained for overlap.
        for index, (clip, item) in enumerate(known_samples[:350]):
            if not noise_samples:
                break
            noise, noise_item = noise_samples[int(rng.integers(len(noise_samples)))]
            snr = float(rng.uniform(3, 18))
            features.append(
                spectrogram(mix(clip, noise, 10 ** (-snr / 20))).astype(np.float16)
            )
            row = item.model_dump()
            row["id"] = f"aug:noise:{index}"
            row["augmentation"] = {
                "type": "noise_mixture",
                "sources": [item.id, noise_item.id],
                "snr_db": snr,
            }
            metadata.append(row)
        for index, (clip, item) in enumerate(known_samples[:300]):
            partner, other = known_samples[int(rng.integers(len(known_samples)))]
            if set(item.labels) == set(other.labels):
                continue
            features.append(
                spectrogram(mix(clip, partner, float(rng.uniform(0.5, 1.1)))).astype(
                    np.float16
                )
            )
            row = item.model_dump()
            row["id"] = f"aug:overlap:{index}"
            row["labels"] = sorted(set(item.labels) | set(other.labels))
            row["augmentation"] = {
                "type": "overlapping_calls",
                "sources": [item.id, other.id],
            }
            metadata.append(row)
    np.save(PROCESSED / "audio_features.npy", np.asarray(features, dtype=np.float16))
    with (PROCESSED / "audio_index.jsonl").open("w") as handle:
        for row in metadata:
            handle.write(json.dumps(row) + "\n")
    (PROCESSED / "audio_decode_failures.json").write_text(
        json.dumps(failures, indent=2)
    )
    print(
        f"Cached {len(features)} windows, including {sum('augmentation' in row for row in metadata)} training-only mixtures; {len(failures)} source decode failures",
        flush=True,
    )


if __name__ == "__main__":
    main()
