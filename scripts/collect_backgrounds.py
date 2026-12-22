"""Fetch one fixed microphone per DEMAND environment for evaluation only."""

import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile

import requests
import soundfile as sf
from remotezip import RemoteZip, RemoteZipError

if __package__:
    from .collect_india_audio import ChunkFetcher
else:
    from collect_india_audio import ChunkFetcher

OUT = Path(__file__).resolve().parents[1] / "data/expansion/datasets/demand"
SOURCE = "https://zenodo.org/records/1227121"
INDOOR = (
    "DKITCHEN",
    "DLIVING",
    "DWASHING",
    "OHALLWAY",
    "OMEETING",
    "OOFFICE",
    "PCAFETER",
    "PRESTO",
    "PSTATION",
    "TBUS",
    "TCAR",
    "TMETRO",
)
OUTDOOR = ("NFIELD", "NPARK", "NRIVER", "SPSQUARE", "STRAFFIC")


def fetch(scene):
    path = OUT / f"{scene}.wav"
    url = f"{SOURCE}/files/{scene}_16k.zip?download=1"
    member = f"{scene}/ch01.wav"
    if path.is_file():
        data = path.read_bytes()
    else:
        for attempt in range(4):
            try:
                with RemoteZip(url, timeout=60, fetcher=ChunkFetcher) as archive:
                    data = archive.read(member)
                break
            except (BadZipFile, RemoteZipError, requests.RequestException, OSError):
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
    info = sf.info(io.BytesIO(data))
    if info.samplerate != 16000 or info.channels != 1 or info.frames < 4 * 16000:
        raise ValueError(f"Unexpected audio format for {scene}")
    if not path.exists():
        temp = path.with_suffix(".partial")
        temp.write_bytes(data)
        temp.replace(path)
    print(scene, info.duration, flush=True)
    return {
        "scene": scene,
        "archive": url,
        "member": member,
        "frames": info.frames,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(fetch, INDOOR + OUTDOOR))
    inventory = {
        "source": SOURCE,
        "authors": "Joachim Thiemann, Nobutaka Ito and Emmanuel Vincent",
        "license_in_description": "CC BY-SA 3.0",
        "recordings": rows,
    }
    path = OUT / "inventory.json"
    if path.exists() and json.loads(path.read_text()) != inventory:
        raise ValueError("Changed DEMAND inventory")
    path.write_text(json.dumps(inventory, indent=2) + "\n")


if __name__ == "__main__":
    main()
