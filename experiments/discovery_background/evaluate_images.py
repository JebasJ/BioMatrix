"""Test empty-frame suppression on existing DINOv2 discovery cohorts."""

import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.batch import offline
from src.config import MODELS, PROCESSED, ROOT
from src.discovery import capped_unknowns
from src.features import open_image
from src.open_set import unit_vectors
from src.recurrence import pair_scores, reference_pairs
from src.vision_model import embed_images, load_encoder

from .evaluate import OUT, assign, background_basis, evaluate, projection_grid, suppress


def selected(rows, split):
    with np.load(MODELS / f"dino_{split}.npz", allow_pickle=False) as cache:
        subset = [rows[i] for i in cache["indices"]]
        if any(row["split"] != split for row in subset):
            raise ValueError("Unexpected image split")
        take = capped_unknowns(subset, cache["outcomes"], cache["novelty"])
        values = unit_vectors(cache["embeddings"][take]) if "embeddings" in cache else None
    return [subset[i] for i in take], values


def encode(rows, encoder, device):
    return np.concatenate(
        [
            embed_images(
                encoder, [open_image(ROOT / row["path"]) for row in rows[i : i + 24]], device
            )
            for i in range(0, len(rows), 24)
        ]
    )


def fit_basis(rows, encoder, device):
    """Take one empty training frame per camera site before fitting the background basis."""
    by_site = {}
    for r in sorted(rows, key=lambda row: row["id"]):
        if r["split"] == "train" and r["kind"] == "noise" and r["source"] == "WCS Camera Traps":
            by_site.setdefault(r["group_id"], r)
    sites_held = {r["group_id"] for r in rows if r["split"] != "train"}
    if not by_site or sites_held.intersection(by_site):
        raise ValueError("Training background sites and held-out sites must be disjoint")
    return background_basis(encode(list(by_site.values()), encoder, device), 16), len(by_site)


def choose(rows, values, classes, basis):
    if not rows or len(rows) != len(values) or any(r["split"] != "validation" for r in rows):
        raise ValueError("Image grouping selection requires validation-only rows")
    groups = np.asarray([r["group_id"] for r in rows])
    cross, truth = reference_pairs(rows, classes)
    if not truth.any():
        raise ValueError("Need same-label pairs from distinct validation groups")
    trials = []
    for method, (rank, strength) in product(("density", "shared"), projection_grid()):
        result = assign(suppress(values, basis, rank, strength), groups, method)
        trials.append(
            {
                "method": method,
                "rank": rank,
                "strength": strength,
                **pair_scores(result, cross, truth),
            }
        )
    selected = max(trials, key=lambda p: (p["f1"], -p["rank"], -p["strength"]))
    projected = max((p for p in trials if p["rank"]), key=lambda p: (p["f1"], -p["rank"]))
    return selected, projected, trials


def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    rows = [json.loads(line) for line in (PROCESSED / "dino_index.jsonl").read_text().splitlines()]
    classes = json.loads((MODELS / "dino_metrics.json").read_text())["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(device, "dinov2")
    basis, training_sites = fit_basis(rows, encoder, device)
    validation, v = selected(rows, "validation")
    if v is None:
        v = encode(validation, encoder, device)
    winner, projected, trials = choose(validation, v, classes, basis)
    print("Training empty-camera sites", training_sites, "validation winner", winner, flush=True)

    test, x = selected(rows, "test")
    if x is None:
        x = encode(test, encoder, device)
    report = {
        "training_empty_sites": training_sites,
        "winner": winner,
        "projection_for_diagnostic": projected,
        "trials": trials,
        "scope": "Fixed DINOv2 unknown flags and cap. Same-species pairs across independent groups.",
        "validation": evaluate(validation, v, classes, basis, projected),
        "test": evaluate(test, x, classes, basis, projected),
    }
    print(
        "Test",
        {m: result["pairs"] for m, result in report["test"]["methods"].items()},
        flush=True,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_name("images.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
