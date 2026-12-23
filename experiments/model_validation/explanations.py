"""Measure whether existing score-sensitivity highlights overlap expert annotations."""

import csv
import json
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.collect_wabad import OUT as WABAD
from src.batch import offline
from src.config import PROCESSED, ROOT
from src.features import open_image
from src.inference import WildlifeModels
from src.sensitivity import audio_check, image_check

from .alerts import OUT, minute


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def time_hits(values, boxes):
    return np.array([any(overlap(interval, b[:2]) > 0 for b in boxes) for interval in values])


def patch_hits(crop, grid, boxes):
    a, b, c, d = crop
    x_step, y_step = (c - a) / grid, (d - b) / grid
    result = []
    for y in range(grid):
        for x in range(grid):
            xr, yr = (a + x * x_step, a + (x + 1) * x_step), (b + y * y_step, b + (y + 1) * y_step)
            result.append(
                any(
                    overlap(xr, (l, r)) > 0 and overlap(yr, (t, bottom)) > 0
                    for l, t, r, bottom in boxes
                )
            )
    return np.array(result)


def summarize(cases):
    rows = [case for case in cases if case.get("truth_in_crop", True)]
    informative = [c for c in rows if 0 < c["overlapping_regions"] < c["total_regions"]]
    positive = [c for c in informative if c["best_drop"] > 1e-7]
    return {
        "annotated_correct_predictions": len(cases),
        "truth_in_crop": len(rows),
        "informative": len(informative),
        "positive_highlights": len(positive),
        "hit": sum(c["hit"] for c in positive),
        "uniform_expected_hits": sum(
            c["overlapping_regions"] / c["total_regions"] for c in positive
        ),
        "groups": len({c["group"] for c in positive}),
    }


def audit_audio(model):
    inventory = json.loads((WABAD / "inventory.json").read_text())
    cases = []
    for name, record in sorted(inventory.items()):
        samples = minute(name)
        segments = model.analyze_audio(samples).segments
        for segment in segments:
            if segment.classification != "known" or not segment.candidates:
                continue
            target = segment.candidates[0].species
            if not any(
                b[-1] == target
                and b[1] - b[0] <= 4
                and segment.start <= (b[0] + b[1]) / 2 < segment.end
                for b in record["boxes"]
            ):
                continue
            item = model.analyze_audio(
                samples[round(segment.start * 32_000) : round(segment.end * 32_000)]
            )
            if (
                item.classification != "known"
                or not item.candidates
                or item.candidates[0].species != target
            ):
                raise ValueError("Per-window prediction changed")
            boxes = [
                b
                for b in record["boxes"]
                if b[-1] == target and overlap((segment.start, segment.end), b[:2]) > 0
            ]
            check = audio_check(model, item, {"start": segment.start}, samples)
            if check["target"] != target:
                raise ValueError("Audio explanation target differs from the reference")
            hits = time_hits(check["intervals"], boxes)
            ix = int(np.argmax(check["drops"]))
            cases.append(
                {
                    "id": name,
                    "start": segment.start,
                    "species": target,
                    "group": record["session"],
                    "hit": bool(hits[ix]),
                    "overlapping_regions": int(hits.sum()),
                    "total_regions": len(hits),
                    "highlight": check["intervals"][ix],
                    "best_drop": check["drops"][ix],
                }
            )
    return {"summary": summarize(cases), "cases": cases}


def read_image_boxes(rows):
    with (
        ZipFile(OUT / "wcs_boxes.zip") as archive,
        archive.open("wcs_20220205_bboxes_with_classes.json") as stream,
    ):
        data = json.load(stream)
    categories = {c["id"]: c["name"].casefold() for c in data["categories"]}
    dimensions = {
        im["id"]: (im["width"], im["height"]) for im in data["images"] if im["id"] in rows
    }
    boxes = defaultdict(lambda: defaultdict(list))
    for ann in data["annotations"]:
        key = ann["image_id"]
        if key not in dimensions or ann.get("sequence_level_annotation") or not ann.get("bbox"):
            continue
        x, y, w, h = ann["bbox"]
        width, height = dimensions[key]
        if w <= 0 or h <= 0 or not np.isfinite([x, y, w, h]).all():
            continue
        coords = np.clip((x / width, y / height, (x + w) / width, (y + h) / height), 0, 1)
        if coords[0] < coords[2] and coords[1] < coords[3]:
            boxes[key][categories[ann["category_id"]]].append(coords)
    return dimensions, boxes


def audit_images(model):
    rows = {
        row["source_id"]: row
        for row in map(json.loads, (PROCESSED / "dino_index.jsonl").read_text().splitlines())
        if row["source"] == "WCS Camera Traps" and row["split"] == "test"
    }
    with (ROOT / "data/WCS/collected_images.csv").open() as stream:
        sequences = {row["id"]: row["seq_id"] for row in csv.DictReader(stream)}
    dimensions, boxes = read_image_boxes(rows)
    cases = []
    skipped = defaultdict(int)
    for key in sorted(boxes):
        row = rows[key]
        picture = open_image(ROOT / row["path"])
        if picture.width * dimensions[key][1] != picture.height * dimensions[key][0]:
            # Resized copies can differ by one pixel. Reject orientation or crop changes.
            width, height = dimensions[key]
            if abs(picture.width / picture.height - width / height) > 0.01:
                skipped["changed_aspect_ratio"] += 1
                continue
        item = model.analyze_image(picture)
        if item.classification != "known" or not item.candidates:
            skipped["no_known_prediction"] += 1
            continue
        target = item.candidates[0].species.casefold()
        truth = boxes[key].get(target)
        if not truth:
            skipped["no_box_for_predicted_species"] += 1
            continue
        check = image_check(model, item, picture)
        if check.get("skipped"):
            skipped["multi_region_prediction"] += 1
            continue
        hits = patch_hits(check["crop"], check["grid"], truth)
        ix = int(np.argmax(check["drops"]))
        cases.append(
            {
                "id": key,
                "species": target,
                "group": sequences.get(key, row["group_id"]),
                "hit": bool(hits[ix]),
                "truth_in_crop": bool(hits.any()),
                "overlapping_regions": int(hits.sum()),
                "total_regions": len(hits),
                "highlight": ix,
                "best_drop": check["drops"][ix],
            }
        )
    return {
        "boxed_test_images": len(boxes),
        "skipped": dict(skipped),
        "summary": summarize(cases),
        "cases": cases,
    }


def main():
    torch.set_num_threads(3)
    model = WildlifeModels(device="cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for name, run in (("audio", audit_audio), ("image", audit_images)):
        results[name] = run(model)
        print(name, results[name]["summary"], results[name].get("skipped", {}), flush=True)
    (OUT / "explanations.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
