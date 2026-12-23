"""Check frozen fusion on annotated frames and synchronized camera-trap audio."""

import hashlib
import io
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from src.batch import offline
from src.fusion import fuse
from src.inference import WildlifeModels

from .alerts import OUT, RATE

CLIPS = OUT / "mammalps"
SCIENCE = {
    "chamois": "Rupicapra rupicapra",
    "fox": "Vulpes vulpes",
    "ibex": "Capra ibex",
    "marmot": "Marmota marmota",
    "hare": "Lepus timidus",
    "red_deer": "Cervus elaphus",
    "roe_deer": "Capreolus capreolus",
    "mouflon": "Ovis orientalis",
    "wolf": "Canis lupus",
    "brown_bear": "Ursus arctos",
    "lynx": "Lynx lynx",
    "wild_boar": "Sus scrofa",
}


def ffmpeg(path, *args):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(path), *args],
        capture_output=True,
        check=True,
        timeout=45,
    ).stdout


def frames(annotation, fps):
    """Select one occupied center frame and the longest contiguous empty interval, if any."""
    ordered = annotation["frames"]
    visible = []
    empty = []
    for index, frame in enumerate(ordered):
        if frame["frame_id"] != index:
            raise ValueError("Unexpected annotation frame order")
        species = {
            d["attributes"]["Species"] for d in frame["detections"] if not d.get("outside", False)
        }
        if species:
            visible.append((index, sorted(species)))
        elif not empty or empty[-1][-1] != index - 1:
            empty.append([index])
        else:
            empty[-1].append(index)
    if visible:
        yield visible[len(visible) // 2]
    if empty:
        longest = max(empty, key=len)
        if len(longest) >= 2 * fps:
            yield longest[len(longest) // 2], []


def assessment(item, references):
    guesses = [r.species for r in item.candidates]
    return {
        "decision": item.classification,
        "top": guesses[0] if guesses else None,
        "named": item.classification == "known" and bool(guesses),
        "visible_species_hit": bool(references.intersection(guesses[:1])),
        "conflict": getattr(item, "conflict", False),
    }


def inspect(record, model):
    video = CLIPS / Path(record["video_file_path"]).name
    labels = CLIPS / Path(record["annotation_file_path"]).name
    for filename, key in ((video, "videos_sha256"), (labels, "annotations_sha256")):
        if hashlib.sha256(filename.read_bytes()).hexdigest() != record[key]:
            raise ValueError("MammAlps artifact changed")
    annotation = json.loads(labels.read_text())
    if annotation["info"]["file_id"] != video.stem:
        raise ValueError("Annotation belongs to a different video")
    fps = float(record["fps"])
    audio = np.frombuffer(
        ffmpeg(video, "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"),
        dtype="<f4",
    )
    if abs(len(audio) / RATE - float(record["duration"])) > 1.0:
        raise ValueError(f"Unexpected audio duration: {video.name}")
    for index, visible in frames(annotation, fps):
        output = ffmpeg(
            video,
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-threads",
            "1",
            "-",
        )
        with Image.open(io.BytesIO(output)) as image:
            picture = image.convert("RGB")
        picture.thumbnail((1600, 1600))
        start = min(max(0, round((index / fps - 2) * RATE)), len(audio) - 4 * RATE)
        sound = audio[start : start + 4 * RATE]
        names = {SCIENCE.get(label, label) for label in visible}
        group = (
            "empty_frame"
            if not visible
            else "known_visible"
            if names <= set(model.vision_classes)
            else "unfamiliar_visible"
        )
        acoustic = model.analyze_audio(sound, RATE)
        visual = model.analyze_image(picture)
        yield {
            "video": video.stem,
            "site": annotation["info"]["site_id"],
            "frame": index,
            "frame_seconds": index / fps,
            "audio_start": start / RATE,
            "visible": sorted(names),
            "group": group,
            "audio": assessment(acoustic, names),
            "image": assessment(visual, names),
            "gated": assessment(fuse([acoustic, visual]), names),
            "legacy": assessment(fuse([acoustic, visual], policy="legacy"), names),
        }


def summarize(rows):
    summary = {}
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        summary[group] = {
            "observations": len(subset),
            "methods": {
                method: {
                    "decisions": dict(Counter(r[method]["decision"] for r in subset)),
                    "named": sum(r[method]["named"] for r in subset),
                    "visible_species_hits": sum(r[method]["visible_species_hit"] for r in subset),
                    "conflicts": sum(r[method]["conflict"] for r in subset),
                }
                for method in ("audio", "image", "gated", "legacy")
            },
        }
    return summary


def main():
    torch.set_num_threads(3)
    model = WildlifeModels()
    rows = []
    for case in json.loads((CLIPS / "inventory.json").read_text()):
        rows.extend(inspect(case, model))
    summary = summarize(rows)
    print(summary, flush=True)
    report = {
        "scope": "Frame-level visual annotations. Synchronized audio has no call-event labels.",
        "sites": sorted({r["site"] for r in rows}),
        "clips": len({r["video"] for r in rows}),
        "summary": summary,
        "cases": rows,
    }
    (OUT / "synchronized.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
