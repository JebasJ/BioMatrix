"""Small local-only sample of Creative Commons focal recordings via GBIF."""

import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/expansion/datasets/focal"
MEDIA = {"xeno-canto.org", "static.inaturalist.org", "inaturalist-open-data.s3.amazonaws.com"}
LICENSE = re.compile(
    r"https?://creativecommons.org/(licenses/by(-nc)?(-sa)?|publicdomain/zero)/[1-4]\.0/?$"
)
HEADERS = {"User-Agent": "BioMatrix/1.0 (local biodiversity research)"}


def candidate(item, name, query):
    matches = item.get("species") == query or (
        query == "Larvivora brunnea"
        and item.get("species") == "Luscinia brunnea"
        and item.get("scientificName", "").startswith(query + " ")
    )
    if not matches or not item.get("recordedBy") or not item.get("eventDate"):
        return None
    for media in item.get("media", []):
        url = media.get("identifier", "")
        if (
            media.get("type") != "Sound"
            or urlparse(url).hostname not in MEDIA
            or not url.startswith("https://")
        ):
            continue
        if not LICENSE.fullmatch(media.get("license") or ""):
            continue
        return {
            "id": str(item["key"]),
            "species": name,
            "source_species": query,
            "recordist": item["recordedBy"],
            "country": item.get("countryCode"),
            "date": item["eventDate"][:10],
            "dataset": item["datasetKey"],
            "source": item.get("occurrenceID"),
            "url": url,
            "license": media["license"],
            "rights_holder": media.get("rightsHolder") or item["recordedBy"],
        }
    return None


def search(name):
    query = "Acritillas indica" if name == "Iole indica" else name
    cache = OUT / (name + ".json")
    if not cache.exists() or not json.loads(cache.read_text()):
        for attempt in range(3):
            try:
                response = requests.get(
                    "https://api.gbif.org/v1/occurrence/search",
                    headers=HEADERS,
                    params={"scientificName": query, "mediaType": "Sound", "limit": 150},
                    timeout=30,
                )
                response.raise_for_status()
                rows = [
                    r for item in response.json()["results"] if (r := candidate(item, name, query))
                ]
                cache.write_text(json.dumps(rows, indent=2))
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5)
    rows = json.loads(cache.read_text())
    print(name, len(rows), flush=True)
    return rows


def fetch(row, directory=OUT, *, decode_m4a=False):
    if not row["id"].isdigit():
        raise ValueError("Invalid GBIF recording ID")
    path = directory / row["id"]
    fresh = not path.exists()
    try:
        if not path.exists():
            with requests.get(row["url"], stream=True, headers=HEADERS, timeout=25) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_content(131072):
                    data.extend(chunk)
                    if len(data) > 16_000_000:
                        return None
            temp = path.with_suffix(".part")
            temp.write_bytes(data)
            if decode_m4a and urlparse(row["url"]).path.lower().endswith(".m4a"):
                # libsndfile does not read AAC. Decode locally without following media URLs.
                decoded = path.with_suffix(".flac")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
                        "-protocol_whitelist",
                        "file,pipe",
                        "-f",
                        "mov",
                        "-i",
                        str(temp),
                        "-map",
                        "0:a:0",
                        "-map_metadata",
                        "-1",
                        "-t",
                        "181",
                        "-sample_fmt",
                        "s16",
                        "-c:a",
                        "flac",
                        str(decoded),
                    ],
                    timeout=30,
                    check=True,
                )
                decoded.replace(temp)
            sf.info(str(temp))
            temp.replace(path)
        wave, rate = sf.read(str(path), always_2d=True, dtype="int16")
        if not 2 <= len(wave) / rate <= 180 or rate < 16000:
            return None
        return {
            **row,
            "seconds": len(wave) / rate,
            "rate": rate,
            "bytes": path.stat().st_size,
            "pcm_sha256": hashlib.sha256(wave.tobytes()).hexdigest(),
        }
    except (requests.RequestException, RuntimeError, subprocess.SubprocessError) as exc:
        print("Skipped", row["id"], type(exc).__name__, flush=True)
        return None
    finally:
        path.with_suffix(".part").unlink(missing_ok=True)
        if decode_m4a:
            path.with_suffix(".flac").unlink(missing_ok=True)
        if fresh:
            time.sleep(0.5)


def select(groups, limit=8):
    selected = []
    used = set()
    for group in groups:
        authors = set()
        ranked = sorted(group, key=lambda row: (row["country"] != "IN", row["id"]))
        for row in ranked:
            if row["recordist"] in authors or row["url"] in used:
                continue
            authors.add(row["recordist"])
            selected.append(row)
            used.add(row["url"])
            if len(authors) == limit:
                break
    # Interleave species when requesting media.
    return sorted(selected, key=lambda r: r["id"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = json.loads((ROOT / "models/birdnet_metrics.json").read_text())["classes"]
    inventory = OUT / "inventory.json"
    # An experiment already using a cohort must never silently acquire different rows.
    with ThreadPoolExecutor(3) as pool:
        if inventory.exists():
            previous = json.loads(inventory.read_text())
            for old, current in zip(previous, pool.map(fetch, previous), strict=True):
                if current is None or old["pcm_sha256"] != current["pcm_sha256"]:
                    raise ValueError(f"Cannot restore frozen recording {old['id']}")
            print("Verified frozen focal inventory", len(previous))
            return
        plan = select(list(pool.map(search, names)))
        (OUT / "plan.json").write_text(json.dumps(plan, indent=2))
        print(len(plan), "selected", flush=True)
        results = [r for r in pool.map(fetch, plan) if r]
    counts = Counter(r["pcm_sha256"] for r in results)
    clean = [r for r in results if counts[r["pcm_sha256"]] == 1]
    if {r["species"] for r in clean} != set(names):
        raise ValueError("Incomplete focal species coverage. Check skipped media before freezing.")
    inventory.write_text(json.dumps(clean, indent=2))
    print("Verified", len(clean), Counter(r["species"] for r in clean))


if __name__ == "__main__":
    main()
