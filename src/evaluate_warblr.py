"""Offline recording-level check of the frozen noise policy on Warblr bird presence."""

import hashlib
import io
import json
from collections import Counter

import soundfile as sf
import torch
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from .batch import offline
from .config import DATA
from .evaluate_audio_review import OUT
from .inference import WildlifeModels

PARQUET = DATA / "expansion/datasets/warblr/test.parquet"
SHA256 = "e14af19f607343f3bbcd881161f6238dc78ae2bfeb51babf94444973361e1f85"


def recordings():
    import pyarrow.parquet as pq

    with PARQUET.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Warblr file differs from the frozen test subset")
    ids, digests = set(), set()
    for batch in pq.ParquetFile(PARQUET).iter_batches(
        batch_size=8, columns=["file", "audio", "label"]
    ):
        for row in batch.to_pylist():
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            digest = hashlib.sha256(audio.tobytes()).digest()
            if (
                row["file"] in ids
                or digest in digests
                or rate != 44100
                or audio.ndim != 1
                or row["label"] not in ("absence", "presence")
            ):
                raise ValueError("Repeated or invalid Warblr recording")
            ids.add(row["file"])
            digests.add(digest)
            yield row["label"], resample_poly(audio, 320, 441)


def summarize(decisions):
    """A bird label covers an entire file. Other animals may trigger review too."""
    results = {}
    for label in ("presence", "absence"):
        pairs = [(a, b) for truth, a, b in decisions if truth == label]
        if not pairs:
            raise ValueError("Missing Warblr reference category")
        results[label] = {
            "files": len(pairs),
            "default": dict(Counter(a for a, _ in pairs)),
            "noise_review": dict(Counter(b for _, b in pairs)),
            "newly_detected": sum(a == "noise" and b != "noise" for a, b in pairs),
            "lost_detections": sum(a != "noise" and b == "noise" for a, b in pairs),
            "changed_to_known": sum(a != "known" and b == "known" for a, b in pairs),
        }
    return results


def main():
    torch.set_num_threads(4)
    base = WildlifeModels()
    variant = WildlifeModels(audio_variant="noise_review")
    decisions = []
    for truth, audio in recordings():
        before = base.analyze_audio(audio)
        after = variant.analyze_audio(audio)
        for a, b in zip(before.segments, after.segments, strict=True):
            if a.classification != b.classification and (a.classification, b.classification) != (
                "noise",
                "unknown",
            ):
                raise ValueError("Unexpected segment decision change")
        decisions.append((truth, before.classification, after.classification))
    results = {"sha256": SHA256, **summarize(decisions)}
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "warblr.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
