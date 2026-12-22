"""Fit a call detector using the Western Ghats time-frequency annotations."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .acoustic import window_batches
from .call_detector import FREQ_CELLS, TIME_CELLS, CallDetector, call_spectra
from .config import MODELS, PROCESSED, SEED
from .prepare import canonical, read_rows


def load_inputs():
    rows = [json.loads(l) for l in (PROCESSED / "audio_index.jsonl").read_text().splitlines()]
    with np.load(MODELS / "birdnet_features_mapped.npz") as data:
        selection = data["indices"]
        classes = data["classes"].tolist()
        if not np.array_equal(data["ids"], [rows[i]["id"] for i in selection]):
            raise ValueError("BirdNET and audio metadata are out of sync")
    return [rows[i] for i in selection], classes


def prepare_spectra(rows, device, cache=PROCESSED / "call_spectra.npy"):
    ids = [r["id"] for r in rows]
    index = cache.with_suffix(".json")
    if cache.exists() and index.exists() and json.loads(index.read_text()) == ids:
        return np.load(cache, mmap_mode="r")
    tmp = cache.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="float16", shape=(len(rows), 1, FREQ_CELLS * 16, TIME_CELLS * 8)
    )
    for indices, clips in window_batches(rows, batch_size=32):
        waves = torch.from_numpy(np.stack(clips)).to(device)
        out[indices] = call_spectra(waves).half().cpu().numpy()
    out.flush()
    tmp.replace(cache)
    index.write_text(json.dumps(ids))
    return np.load(cache, mmap_mode="r")


def session(row):
    if row["source"].startswith("Western Ghats"):
        return "ghats:" + ":".join(Path(row["path"]).stem.split("_")[-3:-1])
    return row["group_id"]


def session_splits(rows):
    """Quarantine train windows sharing a site and day with either holdout."""
    groups = np.array([session(r) for r in rows])
    split = np.array([r["split"] for r in rows])
    if set(groups[split == "validation"]) & set(groups[split == "test"]):
        raise ValueError("Validation and test sessions overlap")
    exclude = (split == "train") & np.isin(groups, groups[split != "train"])
    return np.where(exclude, "excluded", split)


def boxes(classes):
    names = {
        r["Species eBird Code"]: canonical(r["Scientific Name"])
        for r in read_rows("Western_Ghats/species.csv")
    }
    labels = defaultdict(list)
    for r in read_rows("Western_Ghats/annotation.csv"):
        name = names.get(r["Species eBird Code"])
        if name in classes:
            labels[r["Filename"]].append(
                (
                    name,
                    float(r["Start Time (s)"]),
                    float(r["End Time (s)"]),
                    float(r["Low Freq (Hz)"]),
                    float(r["High Freq (Hz)"]),
                )
            )
    return labels


def target_map(row, classes, annotations):
    y = np.zeros((len(classes), FREQ_CELLS, TIME_CELLS), np.uint8)
    for name, start, end, low, high in annotations:
        if name not in row["labels"] or end <= start or high <= low or low >= 12000 or high <= 0:
            continue
        a = max(0, start - row["offset"])
        b = min(4, end - row["offset"])
        if b - a < min(0.15, (end - start) * 0.5):
            continue
        lo = int(np.clip(low // 500, 0, FREQ_CELLS - 1))
        hi = int(np.clip(np.ceil(high / 500), lo + 1, FREQ_CELLS))
        y[
            classes.index(name), lo:hi, int(a * TIME_CELLS / 4) : int(np.ceil(b * TIME_CELLS / 4))
        ] = 1
    return y


def detector_inputs(rows, split, ann):
    """Reject stale checkpoints when training labels or session assignments change."""
    digest = hashlib.sha256()
    recordings = set()
    for r, part in zip(rows, split):
        if part not in ("train", "validation") or r["kind"] != "known":
            continue
        digest.update(json.dumps([r["id"], part, r["labels"]]).encode())
        if part == "train" and r["source"].startswith("Western Ghats"):
            recordings.add(Path(r["path"]).name)
    for name in sorted(recordings):
        digest.update(json.dumps([name, ann[name]]).encode())
    return digest.hexdigest()


def fit_detector(rows, classes, spectra, directory, epochs=24):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = session_splits(rows)
    ann = boxes(classes)
    fingerprint = detector_inputs(rows, split, ann)
    indices = [
        i
        for i, r in enumerate(rows)
        if split[i] == "train" and r["source"].startswith("Western Ghats") and r["kind"] == "known"
    ]
    valid = [i for i, r in enumerate(rows) if split[i] == "validation" and r["kind"] == "known"]
    target = np.stack(
        [target_map(rows[i], classes, ann[Path(rows[i]["path"]).name]) for i in indices]
    )
    truth = np.array([[n in rows[i]["labels"] for n in classes] for i in valid])
    X = torch.from_numpy(spectra[indices]).to(device)
    V = torch.from_numpy(spectra[valid]).to(device)
    Y = torch.from_numpy(target).to(device)
    print("Train/val", len(X), len(V), "unlabelled", int((Y.sum((1, 2, 3)) == 0).sum()))
    freq = Y.amax((2, 3)).float().mean(0)
    weights = (freq.mean() / freq.clamp_min(0.01)).sqrt().clamp(0.5, 3)
    model = CallDetector(len(classes)).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    best = -1
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in torch.randperm(len(X), device=device).split(64):
            x = X[idx].float()
            y = Y[idx].float()
            # Time shift both acoustic evidence and its annotation.
            shift = int(torch.randint(-6, 7, ()))
            x = torch.roll(x, shift * 8, -1)
            y = torch.roll(y, shift, -1)
            x *= torch.empty(len(idx), 1, 1, 1, device=device).uniform_(0.75, 1.25)
            x = x + torch.randn_like(x) * 0.12
            if torch.rand(()) < 0.5:
                mix = torch.randperm(len(x), device=device)
                x = torch.maximum(x, x[mix] * 0.85)
                y = torch.maximum(y, y[mix])
            with torch.autocast(device, enabled=device == "cuda", dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last)).float()

            # Focal weights limit the contribution of easy background cells.
            def focal(z, t):
                pt = (z * (1 - 2 * t)).sigmoid()
                return F.binary_cross_entropy_with_logits(z, t, reduction="none") * pt.square()

            dense = focal(logits, y)
            local = (dense * weights[None, :, None, None]).sum() / (y.sum() + 1)
            frame = (focal(logits.amax(2), y.amax(2)) * weights[None, :, None]).sum() / (
                y.amax(2).sum() + 1
            )
            loss = local + frame
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(loss.detach())
        sched.step()
        model.eval()
        with torch.no_grad():
            p = (
                torch.cat([model(z.float()).amax((2, 3)).sigmoid() for z in V.split(64)])
                .cpu()
                .numpy()
            )
        hit = truth[np.arange(len(p)), p.argmax(1)].mean()
        f1 = []
        for t in np.linspace(0.15, 0.85, 29):
            pred = p >= t
            pred[np.arange(len(p)), p.argmax(1)] = True
            f1.append(
                float(
                    (2 * (pred & truth).sum(0) / np.maximum(pred.sum(0) + truth.sum(0), 1))[
                        truth.sum(0) > 0
                    ].mean()
                )
            )
        score = hit + max(f1)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(torch.stack(losses).mean()),
                "validation_top1": float(hit),
                "validation_macro_f1": max(f1),
            }
        )
        print(history[-1], flush=True)
        if score > best:
            best = score
            torch.save(
                {
                    "state": model.state_dict(),
                    "classes": classes,
                    "epoch": epoch + 1,
                    "inputs": fingerprint,
                },
                directory / "call_detector.pt",
            )
    (directory / "call_history.json").write_text(json.dumps(history, indent=2))


def train(epochs=24):
    rows, classes = load_inputs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fit_detector(rows, classes, prepare_spectra(rows, device), MODELS, epochs)


if __name__ == "__main__":
    train()
