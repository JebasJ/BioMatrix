"""Download only the pinned Perch 2.0 ONNX graph and its two label lists."""

import hashlib
from pathlib import Path

import requests

DESTINATION = Path(__file__).resolve().parents[1] / "data/expansion/models/perch_v2"
REVISION = "bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480"
BASE = f"https://huggingface.co/Calotriton/perch-v2-onnx/resolve/{REVISION}"
FILES = {
    "labels.csv": (312716, "e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057"),
    "perch_v2_ebird_classes.csv": (
        147890,
        "861aef71b679d8dcf07c0c71375188c46b680bd808c61a539f254dc21319bcc9",
    ),
    "perch_v2.onnx": (
        409148616,
        "bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f",
    ),
}


def verify(path):
    size, expected = FILES[path.name]
    with path.open("rb") as stream:
        if (
            path.stat().st_size != size
            or hashlib.file_digest(stream, "sha256").hexdigest() != expected
        ):
            raise ValueError(f"Invalid Perch file: {path.name}")


def fetch(path):
    if path.exists():
        verify(path)
        return
    size, expected = FILES[path.name]
    tmp = path.with_suffix(".part")
    digest = hashlib.sha256()
    try:
        with requests.get(f"{BASE}/{path.name}", stream=True, timeout=90) as response:
            response.raise_for_status()
            with tmp.open("wb") as stream:
                for block in response.iter_content(1 << 20):
                    if stream.tell() + len(block) > size:
                        raise ValueError("Oversized Perch download")
                    stream.write(block)
                    digest.update(block)
        if tmp.stat().st_size != size or digest.hexdigest() != expected:
            raise ValueError(f"Invalid Perch download: {path.name}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    DESTINATION.mkdir(exist_ok=True, parents=True)
    for name in FILES:
        fetch(DESTINATION / name)
        print("Verified", name, flush=True)
