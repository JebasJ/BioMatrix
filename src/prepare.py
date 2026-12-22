"""Build reproducible source-group splits and manifests from the collected datasets."""

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import DATA, PROCESSED, ROOT, SEED, WINDOW_SECONDS
from .schemas import Observation


def read_rows(relative):
    with (DATA / relative).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def canonical(name):
    return " ".join(name.strip().split()).capitalize()


def relative_path(path):
    return str(path.relative_to(ROOT))


def as_float(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def date_from_ghats(filename):
    fields = Path(filename).stem.split("_")
    try:
        return datetime.strptime(fields[-2] + fields[-1], "%Y%m%d%H%M%S").isoformat()
    except (ValueError, IndexError):
        return None


def strong_windows(
    path,
    annotations,
    group,
    source,
    timestamp=None,
    latitude=None,
    longitude=None,
    license=None,
    source_url=None,
    location_precision=None,
):
    """Extract fixed windows with all annotations intersecting each window."""
    starts = set()
    hop = WINDOW_SECONDS / 2
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        total_duration = sf.info(str(path)).duration
    except RuntimeError:
        total_duration = max(end for _, end, _ in annotations)
    for start, end, _ in annotations:
        first = max(0, math.floor((start - WINDOW_SECONDS + 0.15) / hop) + 1)
        last = max(0, math.floor((end - 0.15) / hop))
        starts.update(index * hop for index in range(first, last + 1))
    for start in sorted(starts):
        if start >= total_duration:
            continue
        labels = sorted(
            {
                name
                for begin, end, name in annotations
                if min(end, start + WINDOW_SECONDS) - max(begin, start)
                >= min(0.15, (end - begin) * 0.5)
            }
        )
        if not labels:
            continue
        yield Observation(
            id=f"{group}:{start:.1f}",
            modality="audio",
            source=source,
            path=relative_path(path),
            group_id=group,
            split="train",
            labels=labels,
            kind="known",
            offset=start,
            duration=min(WINDOW_SECONDS, total_duration - start),
            timestamp=timestamp,
            latitude=latitude,
            longitude=longitude,
            location_precision=location_precision,
            source_id=path.name,
            license=license,
            source_url=source_url,
        )


def collect_audio():
    names = {
        row["Species eBird Code"]: canonical(row["Scientific Name"])
        for row in read_rows("Western_Ghats/species.csv")
    }
    grouped = defaultdict(list)
    for row in read_rows("Western_Ghats/collected_annotations.csv"):
        begin, end = float(row["Start Time (s)"]), float(row["End Time (s)"])
        if end > begin:
            grouped[row["Filename"]].append(
                (begin, end, names[row["Species eBird Code"]])
            )
    observations = []
    for filename, annotations in grouped.items():
        observations.extend(
            strong_windows(
                DATA / "Western_Ghats/audio" / filename,
                annotations,
                f"ghats:{filename}",
                "Western Ghats",
                date_from_ghats(filename),
                10.3,
                77.2,
                "CC BY 4.0",
                "https://zenodo.org/records/16881041",
                "regional",
            )
        )
    grouped = defaultdict(list)
    metadata = {
        row["local_file"]: row
        for row in read_rows("India_Ecoacoustics/collected_type_A_metadata.csv")
    }
    for row in read_rows("India_Ecoacoustics/collected_type_A_annotations.csv"):
        begin, end = as_float(row["begin_time"]), as_float(row["end_time"])
        if (
            begin is not None
            and end is not None
            and end > begin
            and row["scientific_name"]
        ):
            grouped[row["local_file"]].append(
                (begin, end, canonical(row["scientific_name"]))
            )
    for filename, annotations in grouped.items():
        meta = metadata[filename]
        observations.extend(
            strong_windows(
                DATA / "India_Ecoacoustics" / filename,
                annotations,
                "ien:" + meta["recording_id"],
                "India Ecoacoustics Type A",
                meta["recording_date"],
                as_float(meta["latitude"]),
                as_float(meta["longitude"]),
                "CC BY-NC 4.0",
                "https://zenodo.org/records/18743214",
                "reported",
            )
        )
    return observations


def collect_images():
    observations = []
    for row in read_rows("WCS/collected_images.csv"):
        empty = row["species"] == "empty"
        observations.append(
            Observation(
                id="wcs:" + row["id"],
                modality="image",
                source="WCS Camera Traps",
                path="data/WCS/" + row["local_file"],
                group_id="wcs:site:" + row["location"],
                split="train",
                labels=[] if empty else [canonical(row["species"])],
                kind="noise" if empty else "known",
                timestamp=row["datetime"] or None,
                source_id=row["id"],
                license=row["license"],
                source_url=row["url"],
            )
        )
    for row in read_rows("iNaturalist/collected_images.csv"):
        observations.append(
            Observation(
                id="inat:" + row["photo_id"],
                modality="image",
                source="iNaturalist",
                path="data/iNaturalist/" + row["local_file"],
                group_id="inat:" + row["observation_id"],
                split="train",
                labels=[canonical(row["species"])],
                kind="known",
                timestamp=row["observed_on"] or None,
                source_id=row["photo_id"],
                license=row["license"],
                source_url=row["observation_url"],
            )
        )
    return observations


def class_groups(observations):
    result = defaultdict(set)
    for item in observations:
        for name in item.labels:
            result[name].add(item.group_id)
    return result


def choose_classes(audio, image):
    audio_groups, image_groups = class_groups(audio), class_groups(image)
    # Reserve recognizable species represented by multiple independent audio and visual events.
    shared = sorted(
        name
        for name in audio_groups.keys() & image_groups.keys()
        if len(audio_groups[name]) >= 4 and len(image_groups[name]) >= 15
    )
    # Select five spaced through the sorted shared list to keep the selection deterministic.
    holdout = (
        {
            shared[index]
            for index in np.linspace(0, len(shared) - 1, min(5, len(shared)), dtype=int)
        }
        if shared
        else set()
    )
    known_audio = {
        name
        for name, groups in audio_groups.items()
        if len(groups) >= 3 and name not in holdout
    }
    # Some labels only occur in windows shared with a held-out taxon; iteratively discard unsupported classes.
    while True:
        eligible = [item for item in audio if set(item.labels) <= known_audio]
        supported = {
            name for name, groups in class_groups(eligible).items() if len(groups) >= 3
        }
        if supported == known_audio:
            break
        known_audio = supported
    known_image = {
        name
        for name, groups in image_groups.items()
        if len(groups) >= 3 and name not in holdout
    }
    camera = class_groups([item for item in image if item.source == "WCS Camera Traps"])
    candidates = sorted(
        name for name in camera if name in known_image and len(camera[name]) >= 3
    )
    camera_holdout = set(candidates[:: max(1, len(candidates) // 3)][:3])
    known_image -= camera_holdout
    return known_audio, known_image, holdout | camera_holdout


def split_groups(observations, known, seed):
    """Find a source-group partition with good class coverage across three splits."""
    groups = sorted({item.group_id for item in observations})
    columns = sorted(known) + ["__noise__", "__unknown__"]
    indices = {name: index for index, name in enumerate(columns)}
    group_index = {group: index for index, group in enumerate(groups)}
    presence = np.zeros((len(groups), len(columns)), dtype=np.float32)
    size = np.zeros(len(groups), dtype=np.float32)
    for item in observations:
        index = group_index[item.group_id]
        size[index] += 1
        if item.kind == "noise":
            presence[index, indices["__noise__"]] = 1
        elif set(item.labels) <= known:
            for name in item.labels:
                presence[index, indices[name]] = 1
        else:
            presence[index, indices["__unknown__"]] = 1
    totals = presence.sum(axis=0)
    good = totals >= 3
    weights = 1 / np.maximum(totals, 1)
    rng = np.random.default_rng(seed)
    num_train = int(len(groups) * 0.64)
    num_val = max(1, int(len(groups) * 0.18))
    best_score, best_parts = float("inf"), None
    for _ in range(2000):
        permutation = rng.permutation(len(groups))
        parts = [
            permutation[:num_train],
            permutation[num_train : num_train + num_val],
            permutation[num_train + num_val :],
        ]
        counts = np.stack([presence[part].sum(axis=0) for part in parts])
        # Prioritize class coverage, then approximate source-group and item ratios.
        missing = ((counts == 0) * good).astype(float)
        score = (
            missing[0].sum() * 20
            + missing[1:].sum() * 4
            + (
                abs(counts - totals * np.array([[0.64], [0.18], [0.18]])) * weights
            ).sum()
            + sum(
                abs(size[part].sum() / size.sum() - ratio)
                for part, ratio in zip(parts, (0.64, 0.18, 0.18))
            )
            * 5
        )
        if score < best_score:
            best_score, best_parts = score, parts
    split = {
        groups[index]: name
        for name, part in zip(("train", "validation", "test"), best_parts)
        for index in part
    }
    results = []
    for item in observations:
        item.split = split[item.group_id]
        if item.kind != "noise" and not set(item.labels) <= known:
            item.kind = "unknown"
            if item.split == "train":
                continue
        results.append(item)
    return results


def noise_observations():
    observations = []
    rows = read_rows("ESC-50/ESC-50-master/meta/esc50.csv")
    source_folds = defaultdict(set)
    for row in rows:
        source_folds[row["src_file"]].add(row["fold"])
    # A few archived source identifiers cross official folds; quarantine those groups.
    for row in rows:
        if len(source_folds[row["src_file"]]) > 1:
            continue
        biological = int(row["target"]) < 10 or row["category"] in (
            "crickets",
            "chirping_birds",
        )
        fold = int(row["fold"])
        split = "train" if fold <= 3 else "validation" if fold == 4 else "test"
        if biological and split == "train":
            continue
        observations.append(
            Observation(
                id="esc:" + row["filename"],
                modality="audio",
                source="ESC-50",
                path="data/ESC-50/ESC-50-master/audio/" + row["filename"],
                group_id="esc:" + row["src_file"],
                split=split,
                labels=[row["category"]] if biological else [],
                kind="unknown" if biological else "noise",
                duration=WINDOW_SECONDS,
                source_id=row["filename"],
                license="CC BY-NC 3.0",
                source_url="https://github.com/karolpiczak/ESC-50",
            )
        )
    return observations


def unlabelled_observations():
    observations = []
    for path in sorted((DATA / "Western_Ghats/unlabelled").glob("*.flac")):
        duration = sf.info(str(path)).duration
        for offset in np.linspace(0, max(0, duration - WINDOW_SECONDS), 16):
            observations.append(
                Observation(
                    id=f"unlabelled:{path.stem}:{offset:.2f}",
                    modality="audio",
                    source="Western Ghats unlabelled",
                    path=relative_path(path),
                    group_id="unlabelled:" + path.stem,
                    split="unlabelled",
                    kind="unlabelled",
                    offset=float(offset),
                    duration=WINDOW_SECONDS,
                    timestamp=date_from_ghats(path.name),
                    latitude=10.3,
                    longitude=77.2,
                    location_precision="regional",
                    annotation_strength="unlabelled",
                    license="CC BY 4.0",
                    source_url="https://zenodo.org/records/16881041",
                )
            )
    grouped = defaultdict(list)
    for row in read_rows("India_Ecoacoustics/collected_type_B_metadata.csv"):
        grouped[row["recording_id"]].append(row)
    for key, rows in grouped.items():
        row = rows[0]
        path = DATA / "India_Ecoacoustics" / row["local_file"]
        try:
            duration = sf.info(str(path)).duration
        except RuntimeError:
            continue
        # Weak labels describe the full recording, not a specific window. Preserve them for provenance.
        # Use the recordings for representation learning only; class holdout files are quarantined below.
        offset = max(0, (duration - WINDOW_SECONDS) / 2)
        observations.append(
            Observation(
                id="ien-weak:" + key,
                modality="audio",
                source="India Ecoacoustics Type B",
                path=relative_path(path),
                group_id="ien-weak:" + key,
                split="unlabelled",
                kind="unlabelled",
                labels=sorted(
                    {
                        canonical(item["scientific_name"])
                        for item in rows
                        if item["scientific_name"]
                    }
                ),
                offset=offset,
                duration=min(WINDOW_SECONDS, duration),
                timestamp=row["recording_date"] or None,
                latitude=as_float(row["latitude"]),
                longitude=as_float(row["longitude"]),
                location_precision="reported",
                annotation_strength="weak",
                license="CC BY-NC 4.0",
                source_url="https://zenodo.org/records/18927866",
            )
        )
    return observations


def supplemental_audio(known_audio):
    """Additional annotated soundscapes reserved for training after the base split."""
    path = DATA / "Western_Ghats/supplemental_selection.json"
    if not path.exists():
        return []
    selection = json.loads(path.read_text())
    selected = set(selection["filenames"])
    names = {
        row["Species eBird Code"]: canonical(row["Scientific Name"])
        for row in read_rows("Western_Ghats/species.csv")
    }
    grouped = defaultdict(list)
    for row in read_rows("Western_Ghats/annotation.csv"):
        if row["Filename"] not in selected:
            continue
        begin, end = float(row["Start Time (s)"]), float(row["End Time (s)"])
        if end > begin:
            grouped[row["Filename"]].append(
                (
                    begin,
                    end,
                    names.get(
                        row["Species eBird Code"], "Unidentified biological observation"
                    ),
                )
            )
    results = []
    for filename, annotations in grouped.items():
        observations = strong_windows(
            DATA / "Western_Ghats/audio_extra" / filename,
            annotations,
            f"ghats:{filename}",
            "Western Ghats supplemental training",
            date_from_ghats(filename),
            10.3,
            77.2,
            "CC BY 4.0",
            "https://zenodo.org/records/16881041",
            "regional",
        )
        results.extend(item for item in observations if set(item.labels) <= known_audio)
    return results


def load_manifest(path=None):
    with (path or PROCESSED / "manifest.jsonl").open() as handle:
        return [
            Observation.model_validate_json(line) for line in handle if line.strip()
        ]


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    audio, image = collect_audio(), collect_images()
    known_audio, known_image, holdout = choose_classes(audio, image)
    # Split each modality separately; all observations from a recording or camera site stay together.
    labelled = (
        split_groups(audio, known_audio, SEED)
        + split_groups(image, known_image, SEED + 1)
        + noise_observations()
    )
    weak = [
        item
        for item in unlabelled_observations()
        if not item.labels or set(item.labels) <= known_audio
    ]
    observations = labelled + weak + supplemental_audio(known_audio)
    # Remove class names not present in the actual training data, then identify as unknown in other splits.
    classes = {
        modality: sorted(
            {
                label
                for item in observations
                if item.modality == modality
                and item.split == "train"
                and item.kind == "known"
                for label in item.labels
            }
        )
        for modality in ("audio", "image")
    }
    for item in observations:
        if item.kind == "known" and not set(item.labels) <= set(classes[item.modality]):
            item.kind = "unknown"
    ids = set()
    group_split = {}
    for item in observations:
        assert item.id not in ids, item.id
        ids.add(item.id)
        assert (ROOT / item.path).is_file(), item.path
        assert (
            item.group_id not in group_split or group_split[item.group_id] == item.split
        ), item.group_id
        group_split[item.group_id] = item.split
        assert not (item.split == "train" and item.kind == "unknown")
    with (PROCESSED / "manifest.jsonl").open("w") as handle:
        for item in observations:
            handle.write(item.model_dump_json() + "\n")
    counts = Counter((item.modality, item.split, item.kind) for item in observations)
    report = {
        "total": len(observations),
        "classes": classes,
        "held_out_species": sorted(holdout),
        "counts": [
            {"modality": key[0], "split": key[1], "kind": key[2], "count": value}
            for key, value in sorted(counts.items())
        ],
        "source_counts": dict(Counter(item.source for item in observations)),
        "missing_metadata": {
            "timestamp": sum(item.timestamp is None for item in observations),
            "location": sum(
                item.latitude is None or item.longitude is None for item in observations
            ),
        },
        "source_groups": len(group_split),
    }
    (PROCESSED / "audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
