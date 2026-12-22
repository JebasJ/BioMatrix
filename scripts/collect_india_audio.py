"""Fetch a disjoint, time-annotated subset of India Ecoacoustics Type A."""

import csv
import hashlib
import io
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile
from zlib import crc32

import requests
import soundfile as sf
from remotezip import PartialBuffer, RemoteFetcher, RemoteZip, RemoteZipError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/India_Ecoacoustics"
OUT = ROOT / "data/expansion/datasets/india_a"
URL = "https://zenodo.org/records/18743214"
STATES = {
    "karnataka": "Karnataka",
    "tamilNadu": "Tamil_Nadu",
    "maharashtra": "Maharashtra",
    "jharkhand": "Jharkhand",
    "kerala": "Kerala",
    "uttarakhand": "Uttarakhand",
}
# Entire states held back before decoding or scoring. Do not train on these sessions.
HOLDOUT = {"kerala", "jharkhand", "maharashtra", "uttarakhand"}


def key(name):
    return Path(name).stem.partition("_")[2]


def rows(name):
    with (DATA / name).open(newline="") as f:
        yield from csv.DictReader(f)


def inventory():
    classes = set(json.loads((ROOT / "models/birdnet_metrics.json").read_text())["classes"])
    excluded = {
        key(r["media_file_name"])
        for kind in ("A", "B")
        for r in rows(f"collected_type_{kind}_metadata.csv")
    }
    annotations = defaultdict(list)
    for r in rows("type_A_annotations.csv"):
        name = key(r["media_file_name"])
        state, date, _ = name.split("_")
        if (
            state not in STATES
            or name in excluded
            or (state == "tamilNadu" and date.startswith("2020"))
        ):
            continue
        start, end = float(r["begin_time"]), float(r["end_time"])
        if r["validation"] == "0" or not 0 <= start < end:
            continue
        species = " ".join(r["scientific_name"].split()[:2])
        if species == "Acritillas indica":
            species = "Iole indica"
        annotations[name].append([start, end, species, r["validation"]])
    results = {}
    for row in rows("type_A_metadata.csv"):
        name = key(row["media_file_name"])
        labels = annotations.get(name, [])
        if not any(label[2] in classes for label in labels):
            continue
        if name in results:
            raise ValueError("Ambiguous recording key")
        state, date, _ = name.split("_")
        results[name] = {
            "id": name,
            "session": state + "_" + date,
            "state": state,
            "split": "holdout" if state in HOLDOUT else "train",
            "recordist": row["author_names"],
            "date": row["recording_date"],
            "license": "CC BY-NC 4.0",
            "source": URL,
            "annotations": labels,
        }
    return results


class ChunkFetcher(RemoteFetcher):
    """Bound each range request so large audio members survive gateway timeouts."""

    def fetch(self, data_range, stream=False):
        start, end = data_range
        step = 4 * 1024**2
        if end is None or end - start < step:
            return super().fetch(data_range, stream=stream)

        def get(offset):
            last = min(end, offset + step - 1)
            for attempt in range(3):
                try:
                    buf = RemoteFetcher.fetch(self, (offset, last))
                    try:
                        data = buf.read()
                    finally:
                        buf.close()
                    if len(data) != last - offset + 1:
                        raise OSError("Short archive range")
                    return data
                except (OSError, RemoteZipError):
                    if attempt == 2:
                        raise
                    time.sleep(3)

        with ThreadPoolExecutor(3) as pool:
            data = b"".join(pool.map(get, range(start, end + 1, step)))
        return PartialBuffer(io.BytesIO(data), start, len(data), stream=True)


def fetch(state, inventory, *, directory=OUT, archives=STATES):
    url = f"{URL}/files/audio_typeA_{archives[state]}.zip?download=1"
    wanted = [k for k, r in inventory.items() if r["state"] == state]
    for attempt in range(4):
        try:
            with RemoteZip(
                url, timeout=80, initial_buffer_size=262144, fetcher=ChunkFetcher
            ) as archive:
                members = defaultdict(list)
                for z in archive.infolist():
                    if not z.is_dir() and not z.filename.startswith("__MACOSX"):
                        members[key(z.filename)].append(z)
                for name in sorted(wanted):
                    matches = members[name]
                    if len(matches) != 1:
                        raise ValueError(f"{name} has {len(matches)} matching members")
                    member = matches[0]
                    path = directory / name
                    if not path.is_file():
                        blob = archive.read(member)
                        temp = path.with_suffix(".partial")
                        temp.write_bytes(blob)
                        sf.info(str(temp))
                        os.replace(temp, path)
                    content = path.read_bytes()
                    if len(content) != member.file_size or crc32(content) != member.CRC:
                        raise ValueError(f"Archive integrity failure for {name}")
                    inventory[name].update(
                        archive=url,
                        member=member.filename,
                        sha256=hashlib.sha256(content).hexdigest(),
                        bytes=path.stat().st_size,
                    )
            print("Verified", state, len(wanted), flush=True)
            return
        except (
            requests.RequestException,
            BadZipFile,
            OSError,
            RuntimeError,
            RemoteZipError,
        ) as exc:
            print("Retry", state, type(exc).__name__, str(exc)[:120], flush=True)
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = inventory()
    print("Planned", len(items), flush=True)
    (OUT / "plan.json").write_text(json.dumps(items, sort_keys=True))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda state: fetch(state, items), sorted(STATES)))
    if len({r["sha256"] for r in items.values()}) != len(items):
        raise ValueError("Duplicate recording content")
    (OUT / "inventory.json").write_text(json.dumps(items, sort_keys=True))
    print(len(items), "files", sum(r["bytes"] for r in items.values()), "bytes")


if __name__ == "__main__":
    main()
