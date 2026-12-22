"""Screen local Western Ghats files for near-identical audio under different recording IDs."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import DATA

SCREEN = 0.99
CONFIRM = 0.999


def signature(path):
    """Use short, distributed PCM blocks to limit the cost of all-pairs screening."""
    with sf.SoundFile(path) as stream:
        if stream.channels != 1 or not len(stream):
            raise ValueError(f"Expected nonempty mono audio: {path}")
        width = min(4096, len(stream))
        parts = []
        for offset in np.linspace(0, len(stream) - width, 6, dtype=int):
            stream.seek(int(offset))
            parts.append(stream.read(width))
        samples = np.concatenate(parts)
        samples -= samples.mean()
        return (stream.samplerate, len(stream)), samples / max(np.linalg.norm(samples), 1e-12)


def confirm(first, second):
    """Verify candidate pairs across their complete duration using streaming Pearson correlation."""
    sums = np.zeros(5)
    peak = 0
    with sf.SoundFile(first) as a, sf.SoundFile(second) as b:
        if (a.samplerate, len(a)) != (b.samplerate, len(b)):
            return None
        for x, y in zip(a.blocks(blocksize=65536), b.blocks(blocksize=65536), strict=True):
            sums += [x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]
            peak = max(peak, float(np.max(np.abs(x - y))))
        mx, my, xx, yy, xy = sums / len(a)
    variance = (xx - mx**2) * (yy - my**2)
    if variance <= 0:
        return None
    corr = (xy - mx * my) / np.sqrt(variance)
    if corr < CONFIRM:
        return None
    return {"correlation": float(min(1, corr)), "max_abs_difference": peak}


def scan(paths):
    groups = defaultdict(list)
    for path in sorted(paths):
        key, vector = signature(path)
        groups[key].append((path, vector))
    matches = []
    for group in groups.values():
        matrix = np.stack([v for _, v in group])
        for i, j in zip(*np.where(np.triu(matrix @ matrix.T, 1) >= SCREEN)):
            first, second = group[i][0], group[j][0]
            result = confirm(first, second)
            if result is not None:
                matches.append({"files": [first.name, second.name], **result})
    return matches


def audit(rows, split, additional):
    paths = sorted((DATA / "Western_Ghats").glob("*/WGH_*.flac"))
    by_file = defaultdict(Counter)
    for row, role in zip(rows, split, strict=True):
        if row["source"].startswith("Western Ghats"):
            by_file[Path(row["path"]).name][str(role)] += 1
    for row in additional:
        by_file[Path(row["path"]).name]["additional"] += 1
    names = {p.name for p in paths}
    if len(names) != len(paths) or not set(by_file) <= names:
        raise ValueError("Incomplete or ambiguous local recording inventory")
    pairs = scan(paths)
    blocked = {name for pair in pairs for name in pair["files"]}
    report = {
        "files_checked": len(paths),
        "screen_threshold": SCREEN,
        "confirmation_threshold": CONFIRM,
        "pairs": pairs,
        "windows_by_role": {name: dict(by_file[name]) for name in sorted(blocked)},
    }
    return blocked, report


def quarantine(rows, split, blocked):
    """Do not change labels or drop any evaluation row."""
    repeated = np.array([Path(r["path"]).name in blocked for r in rows])
    return np.where(repeated & (split == "train"), "excluded", split)
