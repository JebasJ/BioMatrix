"""CPU experiments on frozen feature encoders. Leave the serving weights alone."""

import hashlib
import json
from time import monotonic

import numpy as np
import torch
from sklearn.metrics import f1_score

from . import lab
from .config import MODELS, PROCESSED, ROOT, SEED
from .vision_model import embed_images


def embed(model, modality, items):
    with model.lock:
        if modality == "image":
            return embed_images(model.vision_encoder, items, model.device)
        clips = [np.pad(x[:128000], (0, max(0, 128000 - len(x)))) for x in items]
        return model.birdnet.encode(clips, 32000)[1]


def fit(run, extras, update):
    mode = run["modality"]
    audio = mode == "audio"
    names = lab.vocabulary()[mode] + ["noise"]
    rows = [
        json.loads(l)
        for l in (PROCESSED / ("audio_index.jsonl" if audio else "dino_index.jsonl"))
        .read_text()
        .splitlines()
    ]
    model = lab.get_models()

    def data(split):
        with np.load(MODELS / (("birdnet" if audio else "dino") + "_" + split + ".npz")) as f:
            subset = [rows[i] for i in f["indices"]]
            if any(x["split"] != split for x in subset):
                raise ValueError("Split mismatch")
            keep = [i for i, x in enumerate(subset) if x["kind"] in ("known", "noise")]
            records = [subset[i] for i in keep]
            if audio:
                features = f["embeddings"][keep]
            else:
                batches = []
                for i in range(0, len(records), 16):
                    images = [lab.open_image(ROOT / r["path"]) for r in records[i : i + 16]]
                    batches.append(embed(model, mode, images))
                    update(
                        status=f"Encoding {split} images {min(i + 16, len(records))}/{len(records)}"
                    )
                features = np.concatenate(batches)
        labels = [(["noise"] if r["kind"] == "noise" else r["labels"]) for r in records]
        return features, labels

    x, labels = data("train")
    v, truth = data("validation")
    if extras:
        update(status="Checking original splits")
        paths = {ROOT / r["path"] for r in rows}
        existing = set()
        sizes = {r["size"] for r in extras}
        for p in paths:
            if p.stat().st_size in sizes:
                existing.add(hashlib.sha256(p.read_bytes()).hexdigest())
        extras = [r for r in extras if r["digest"] not in existing]
        vectors = []
        for i, r in enumerate(extras):
            obj = lab.decode((lab.LAB / r["digest"]).read_bytes(), mode)
            vectors.append(embed(model, mode, [obj]))
            labels.append([r["expected"]])
            update(status=f"Encoding uploads {i + 1}/{len(extras)}")
        if vectors:
            x = np.concatenate([x, *vectors])
    update(status="Training", examples=len(x), added=len(extras), validation=len(v))
    mean = x.mean(0)
    scale = x.std(0).clip(1e-5)

    def tensors(z, y):
        return torch.tensor((z - mean) / scale, dtype=torch.float32), torch.tensor(
            [[n in row for n in names] for row in y], dtype=torch.float32
        )

    X, Y = tensors(x, labels)
    V, T = tensors(v, truth)
    generator = torch.Generator().manual_seed(SEED)
    head = torch.nn.Linear(X.shape[1], len(names))
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=((len(Y) - Y.sum(0)) / Y.sum(0).clamp_min(1)).clamp(1, 12)
    )
    best = -1
    history = []
    folder = lab.LAB / run["id"]
    folder.mkdir()
    for epoch in range(1, run["epochs"] + 1):
        start = monotonic()
        total = 0
        for idx in torch.randperm(len(X), generator=generator).split(128):
            loss = loss_fn(head(X[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        duration = monotonic() - start
        with torch.no_grad():
            logits = head(V)
            top = logits.argmax(1)
            hits = T[torch.arange(len(T)), top].mean().item()
            pred = (logits > 0) if audio else torch.zeros_like(T, dtype=torch.bool)
            pred[torch.arange(len(T)), top] = True
            active = T.sum(0) > 0
            macro = float(
                f1_score(
                    T[:, active].numpy(), pred[:, active].numpy(), average="macro", zero_division=0
                )
            )
        history.append(
            {
                "epoch": epoch,
                "loss": total / len(X),
                "accuracy": hits,
                "f1": macro,
                "rate": len(X) / duration,
            }
        )
        if macro > best:
            best = macro
            torch.save(
                {
                    "state": head.state_dict(),
                    "classes": names,
                    "mean": torch.tensor(mean),
                    "scale": torch.tensor(scale),
                    "epoch": epoch,
                    "uploads": [r["digest"] for r in extras],
                },
                folder / "best.pt",
            )
        update(history=history, best=best)
    (folder / "metrics.json").write_text(json.dumps(dict(run, status="Completed"), indent=2))
