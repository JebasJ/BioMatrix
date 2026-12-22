"""Audit targeted Western Ghats recordings and isolate an extra training manifest."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.collect_targeted_audio import SOURCE, TARGETS, select, session_key

from .config import DATA, PROCESSED
from .prepare import canonical, date_from_ghats, read_rows, strong_windows

ROOT = DATA / "Western_Ghats"
FOLDER = PROCESSED / "targeted"


def selected_files():
    files = json.loads((ROOT / "targeted/selection.json").read_text())["filenames"]
    if not files or files != select(ROOT):
        raise ValueError("Targeted audio conflicts with existing sessions or annotations")
    return files


def audio_digests(files):
    """Catch copied recordings with different names or session identifiers."""
    seen = set()
    for folder in ("audio", "audio_extra", "unlabelled", "external_test"):
        for path in (ROOT / folder).glob("*.flac"):
            with path.open("rb") as handle:
                seen.add(hashlib.file_digest(handle, "sha256").hexdigest())
    result = {}
    for name in files:
        with (ROOT / "targeted" / name).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate recording: {name}")
        seen.add(digest)
        result[name] = digest
    return result


def valid_box(box, duration, rate):
    start, end, low, high, _ = box
    # Some source times are rounded to the nearest tenth of a second.
    return 0 <= start < end <= duration + 0.05 and start < duration and 0 <= low < high <= rate / 2


def power_percentiles(wave, rate, boxes):
    """Compare each target band with equally long intervals in this same recording."""
    width = rate // 50
    frames = wave[: len(wave) // width * width].reshape(-1, width)
    power = np.empty((len(frames), width // 2 + 1), np.float32)
    taper = np.hanning(width).astype(np.float32)
    for i in range(0, len(frames), 512):
        power[i : i + 512] = np.abs(np.fft.rfft(frames[i : i + 512] * taper)) ** 2
    freqs = np.fft.rfftfreq(width, 1 / rate)
    scores = []
    for start, end, low, high, name in boxes:
        if name not in TARGETS:
            continue
        a = int(start * rate / width)
        b = min(len(power), int(np.ceil(end * rate / width)))
        left = max(0, np.searchsorted(freqs, low, side="right") - 1)
        right = min(len(freqs), np.searchsorted(freqs, high) + 1)
        cumulative = np.r_[0.0, power[:, left:right].sum(1).cumsum(dtype=np.float64)]
        size = b - a
        if size <= 0:
            continue
        values = cumulative[size:] - cumulative[:-size]
        score = np.mean(values < values[a]) + 0.5 * np.mean(values == values[a])
        scores.append({"species": name, "start": start, "end": end, "percentile": float(score)})
    return scores


def audit_file(path, boxes, classes):
    wave, rate = sf.read(path, dtype="float32")
    info = sf.info(path)
    if (
        wave.ndim != 1
        or rate != 32000
        or len(wave) != info.frames
        or not len(wave)
        or not np.isfinite(wave).all()
        or not np.any(wave)
    ):
        raise ValueError(f"Invalid or silent recording: {path.name}")
    duration = len(wave) / rate
    valid = [b for b in boxes if valid_box(b, duration, rate)]
    scores = power_percentiles(wave, rate, valid)
    annotations = [(a, b, name) for a, b, _, _, name in valid]
    rows = []
    rejected = Counter()
    for obs in strong_windows(
        path,
        annotations,
        f"targeted:{path.name}",
        "Western Ghats targeted training",
        timestamp=date_from_ghats(path.name),
        license="CC BY 4.0",
        source_url=SOURCE,
    ):
        if not set(obs.labels) <= classes:
            rejected["outside_vocabulary"] += 1
        elif not set(obs.labels).intersection(TARGETS):
            rejected["no_target"] += 1
        else:
            rows.append(obs.model_dump())
    return rows, {
        "seconds": duration,
        "invalid_boxes": len(boxes) - len(valid),
        "valid_boxes": len(valid),
        "windows": len(rows),
        "excluded": dict(rejected),
        "target_calls": scores,
    }


def load_rows():
    files = selected_files()
    report = json.loads((FOLDER / "audit.json").read_text())
    if sorted(report["files"]) != files:
        raise ValueError("Target selection changed. Rerun src.targeted_audio.")
    rows = [json.loads(line) for line in (FOLDER / "manifest.jsonl").read_text().splitlines()]
    if len(rows) != report["windows"] or not rows:
        raise ValueError("Incomplete targeted manifest")
    expected_paths = {f"data/Western_Ghats/targeted/{name}" for name in files}
    seen = set()
    for r in rows:
        filename = Path(r["path"]).name
        if (
            r["split"] != "train"
            or r["kind"] != "known"
            or r["source"] != "Western Ghats targeted training"
            or r["path"] not in expected_paths
            or not set(r["labels"]).intersection(TARGETS)
            or r["id"] != f"targeted:{filename}:{r['offset']:.1f}"
            or r["id"] in seen
        ):
            raise ValueError("Inconsistent targeted training record")
        seen.add(r["id"])
    return rows


def main():
    files = selected_files()
    digests = audio_digests(files)
    classes = set(json.loads((PROCESSED / "audit.json").read_text())["classes"]["audio"])
    if not classes.issuperset(TARGETS):
        raise ValueError("Target species missing from audio vocabulary")
    names = {
        r["Species eBird Code"]: canonical(r["Scientific Name"])
        for r in read_rows("Western_Ghats/species.csv")
    }
    boxes = defaultdict(list)
    for r in read_rows("Western_Ghats/annotation.csv"):
        if r["Filename"] in files:
            boxes[r["Filename"]].append(
                (
                    float(r["Start Time (s)"]),
                    float(r["End Time (s)"]),
                    float(r["Low Freq (Hz)"]),
                    float(r["High Freq (Hz)"]),
                    names.get(r["Species eBird Code"], "Unidentified biological observation"),
                )
            )
    rows, reports = [], {}
    for filename in files:
        windows, reports[filename] = audit_file(
            ROOT / "targeted" / filename, boxes[filename], classes
        )
        reports[filename]["sha256"] = digests[filename]
        rows.extend(windows)
    calls = [c for r in reports.values() for c in r["target_calls"]]
    summary = {
        "source": SOURCE,
        "license": "CC BY 4.0",
        "recordings": len(files),
        "sessions": len({session_key(f) for f in files}),
        "seconds": sum(r["seconds"] for r in reports.values()),
        "valid_boxes": sum(r["valid_boxes"] for r in reports.values()),
        "invalid_boxes": sum(r["invalid_boxes"] for r in reports.values()),
        "windows": len(rows),
        "eligible_sessions": len({session_key(f) for f, r in reports.items() if r["windows"]}),
        "species": {},
    }
    for name in TARGETS:
        scores = [c["percentile"] for c in calls if c["species"] == name]
        summary["species"][name] = {
            "calls": len(scores),
            "windows": sum(name in r["labels"] for r in rows),
            "median_band_power_percentile": float(np.median(scores)) if scores else None,
        }
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (FOLDER / "audit.json").write_text(json.dumps({**summary, "files": reports}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
