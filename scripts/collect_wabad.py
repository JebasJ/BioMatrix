"""Collect WABAD's timed Dong Nai recordings for mixed-call evaluation."""

import csv
import hashlib
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import requests
import soundfile as sf

from scripts.collect_india_audio import OUT as INDIA
from scripts.collect_verified_calls import lock

OUT = INDIA.parent / "wabad"
SOURCE = "https://zenodo.org/records/17293588"
# Published checksums for the three files in the pinned Zenodo release.
FILES = {
    "Pooled annotations.csv": "b9e5d87885ee87b10fd93bee70fab534",
    "Metadata.csv": "074ecdedbeb6dfa18fda3eb69176ae22",
    "DONG.zip": "af60327e7ad4222a39045b24bff409bc",
}


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != FILES[path.name]:
            raise ValueError(f"Archive checksum mismatch for {path.name}")


def download(name):
    path = OUT / name
    if not path.exists():
        partial = OUT / (name + ".part")
        for attempt in range(5):
            offset = partial.stat().st_size if partial.exists() else 0
            try:
                url = f"{SOURCE}/files/{quote(name)}?download=1"
                with requests.get(
                    url, headers={"Range": f"bytes={offset}-"}, timeout=90, stream=True
                ) as res:
                    res.raise_for_status()
                    append = res.status_code == 206
                    if append and not res.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise ValueError("Incorrect download offset")
                    with partial.open("ab" if append else "wb") as f:
                        for chunk in res.iter_content(131072):
                            f.write(chunk)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        with partial.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != FILES[name]:
                raise ValueError(f"Invalid download for {name}")
        partial.replace(path)
    verify(path)


def read_annotations():
    by_name = defaultdict(list)
    with (OUT / "Pooled annotations.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["Site"] != "DONG":
                continue
            name = row["Recording"]
            if not re.fullmatch(r"DONG_\d{8}_\d{6}\.wav", name):
                raise ValueError("Unexpected WABAD recording ID")
            by_name[name].append(
                [
                    float(row["Begin_Time_(s)"]),
                    float(row["End_Time_(s)"]),
                    float(row["Low_Freq_(Hz)"]),
                    float(row["High_Freq_(Hz)"]),
                    row["Species"],
                ]
            )
    return by_name


def inventory():
    annotations = read_annotations()
    results = {}
    with ZipFile(OUT / "DONG.zip") as archive:
        files = [z for z in archive.infolist() if z.filename.endswith(".wav")]
        if sorted(z.filename for z in files) != sorted(f"Recordings/{k}" for k in annotations):
            raise ValueError("Audio and annotation lists differ")
        for info in files:
            name = Path(info.filename).name
            raw = archive.read(info)
            path = OUT / name
            digest = hashlib.sha256(raw).hexdigest()
            if path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Changed WABAD recording {name}")
            else:
                path.write_bytes(raw)
            audio = sf.info(str(path))
            if (
                audio.channels != 1
                or audio.samplerate != 48000
                or abs(audio.frames - 60 * 48000) > 1
            ):
                raise ValueError("Unexpected WABAD format or duration")
            results[name] = {
                "id": name,
                "source": SOURCE,
                "site": "DONG",
                "split": "diagnostic",
                "session": name.rsplit("_", 1)[0],
                "bytes": len(raw),
                "sha256": digest,
                "frames": audio.frames,
                "boxes": annotations[name],
            }
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name)
    items = inventory()
    lock(OUT / "inventory.json", items)
    print(
        "DONG",
        len(items),
        "recordings",
        len({r["session"] for r in items.values()}),
        "site-days",
        sum(len(r["boxes"]) for r in items.values()),
        "annotations",
    )


if __name__ == "__main__":
    main()
