"""Build an isolated audio experiment manifest with independent holdout groups."""

import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf

from .config import DATA, MODELS, PROCESSED, ROOT, SEED
from .prepare import read_rows, strong_windows

EXPANSION = DATA / "expansion"
INDIA = EXPANSION / "datasets/india_a"
FOCAL = EXPANSION / "datasets/focal"
EXPERIMENT = EXPANSION / "experiments/audio_transfer"


def authors(record):
    return {x.strip().casefold() for x in record["recordist"].split(";") if x.strip()}


def partition(india, focal, previous=frozenset()):
    """Quarantine overlapping contributors. Balance focal labels using metadata only."""
    held = {a for r in india if r["split"] == "holdout" for a in authors(r)}
    assignments = {}
    for row in india:
        split = row["split"]
        if split == "holdout" and authors(row) & previous:
            split = "excluded"
        if split == "train" and authors(row) & held:
            split = "excluded"
        assignments[row["id"]] = split
    used = previous | {a for r in india for a in authors(r)}
    pool = []
    for r in focal:
        if authors(r) & used or len(authors(r)) != 1:
            assignments[r["id"]] = "excluded"
        else:
            pool.append(r)
    people = sorted({r["recordist"].casefold() for r in pool})
    species = sorted({r["species"] for r in pool})
    if not people:
        raise ValueError("No eligible focal recordings")
    counts = np.zeros((len(people), len(species)), int)
    for r in pool:
        counts[people.index(r["recordist"].casefold()), species.index(r["species"])] += 1
    total = counts.sum(0)
    target = np.minimum(2, total // 2)
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(5000):
        chosen = rng.random(len(people)) < 0.25
        support = counts[chosen].sum(0)
        cost = (
            1000 * (support == total).sum()
            + 100 * ((support == 0) & (target > 0)).sum()
            + abs(support - target).sum()
        )
        if best is None or cost < best[0]:
            best = cost, chosen
    for row in pool:
        idx = people.index(row["recordist"].casefold())
        assignments[row["id"]] = "holdout" if best[1][idx] else "train"
    if len(assignments) != len(india) + len(focal):
        raise ValueError("Duplicate recording ID")
    train_authors = set()
    held_authors = set()
    for row in india + focal:
        split = assignments[row["id"]]
        if split == "train":
            train_authors.update(authors(row))
        elif split == "holdout":
            held_authors.update(authors(row))
    if train_authors & held_authors:
        raise ValueError("Contributor spans training and holdout")
    return assignments


def windows(record, split, classes):
    if split == "excluded":
        return
    name = record["id"]
    strong = "annotations" in record
    path = (INDIA if strong else FOCAL) / name
    if path.parent not in (INDIA, FOCAL) or path.name != name:
        raise ValueError("Invalid expansion path")
    if strong:
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Changed soundscape {name}")
        annotations = [(a, b, label) for a, b, label, _ in record["annotations"]]
        for clip in strong_windows(path, annotations, "ien:" + name, "India A"):
            known = set(clip.labels) <= set(classes)
            if split == "train" and not known:
                continue
            yield {
                "id": clip.id,
                "split": split,
                "recording": name,
                "source": "strong",
                "group": record["session"],
                "kind": "known" if known else "unknown",
                "labels": clip.labels,
                "path": clip.path,
                "offset": clip.offset,
            }
    else:
        audio, rate = sf.read(str(path), dtype="int16", always_2d=True)
        if hashlib.sha256(audio.tobytes()).hexdigest() != record["pcm_sha256"]:
            raise ValueError(f"Changed focal recording {name}")
        # Focal labels apply to a bag of clips, never to individual windows.
        seconds = len(audio) / rate
        starts = np.linspace(0, max(0, seconds - 4), min(12, int(np.ceil(seconds / 4))))
        for index, start in enumerate(starts):
            yield {
                "id": f"focal:{name}:{index}",
                "split": split,
                "recording": name,
                "source": "focal",
                "group": "focal:" + record["recordist"].casefold(),
                "kind": "weak",
                "labels": [record["species"]],
                "path": str(path.relative_to(ROOT)),
                "offset": float(start),
            }


def pcm_digest(path):
    digest = hashlib.sha256()
    # The focal collector decodes once from the beginning. Block-wise reads may
    # seek within MP3 frames, giving different samples near block boundaries.
    if sf.info(str(path)).format == "MP3":
        samples, _ = sf.read(str(path), dtype="int16", always_2d=True)
        digest.update(samples.tobytes())
        return digest.hexdigest()
    for block in sf.blocks(str(path), blocksize=65536, dtype="int16", always_2d=True):
        digest.update(block.tobytes())
    return digest.hexdigest()


def verify_distinct(india, focal):
    """Detect full-file PCM copies even when the container or filename changes."""
    with (PROCESSED / "audio_index.jsonl").open() as stream:
        paths = {ROOT / r["path"] for r in map(json.loads, stream) if r["split"] != "unlabelled"}
    existing = {pcm_digest(p) for p in paths}
    new = [pcm_digest(INDIA / r["id"]) for r in india] + [r["pcm_sha256"] for r in focal]
    if existing.intersection(new) or len(set(new)) != len(new):
        raise ValueError("Repeated PCM content in new audio cohort")
    return len(paths)


def main():
    classes = json.loads((MODELS / "birdnet_metrics.json").read_text())["classes"]
    india = list(json.loads((INDIA / "inventory.json").read_text()).values())
    focal = json.loads((FOCAL / "inventory.json").read_text())
    previous = {
        name
        for r in read_rows("India_Ecoacoustics/collected_type_A_metadata.csv")
        for name in authors({"recordist": r["author_names"]})
    }
    split = partition(india, focal, previous)
    print("Checked against", verify_distinct(india, focal), "existing audio files", flush=True)
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    lock = EXPERIMENT / "split.json"
    # Freeze assignment and audio fingerprints before any model scores are computed.
    plan = {r["id"]: [split[r["id"]], r.get("pcm_sha256") or r["sha256"]] for r in india + focal}
    if lock.exists() and json.loads(lock.read_text()) != plan:
        raise ValueError("Input cohort differs from frozen split. Use a new experiment directory.")
    lock.write_text(json.dumps(plan, sort_keys=True, indent=2))
    rows = [row for rec in india + focal for row in windows(rec, split[rec["id"]], classes)]
    counts = Counter((r["source"], r["split"], r["kind"]) for r in rows)
    info = {}
    for key, count in sorted(counts.items()):
        cohort = [r for r in rows if (r["source"], r["split"], r["kind"]) == key]
        support = defaultdict(set)
        for row in cohort:
            for label in row["labels"]:
                if label in classes:
                    support[label].add(row["recording"])
        info["_".join(key)] = {
            "clips": count,
            "files": len({r["recording"] for r in cohort}),
            "groups": len({r["group"] for r in cohort}),
            "support": {k: len(v) for k, v in sorted(support.items())},
        }
    (EXPERIMENT / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (EXPERIMENT / "coverage.json").write_text(json.dumps(info, indent=2))
    print(Counter(split.values()), counts)
    for k, v in info.items():
        print(k, v["files"], "files", len(v["support"]), "known species")


if __name__ == "__main__":
    main()
