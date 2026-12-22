"""Train and evaluate the acoustic model on independent recording groups."""

import argparse
import copy
import json

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score

from .audio_model import AudioEncoder, augment_spectrogram, contrastive_loss
from .config import MODELS, PROCESSED, SEED
from .open_set import assess, calibrate, class_prototypes, classification_metrics


def batches(indices, size, shuffle=True):
    if shuffle:
        indices = indices[torch.randperm(len(indices), device=indices.device)]
    return indices.split(size)


def predict(model, features, indices, batch_size=128):
    result = [[], [], []]
    model.eval()
    with torch.no_grad():
        for idx in batches(indices, batch_size, False):
            logits, noise, embedding = model(features[idx].float())
            for values, tensor in zip(
                result, (logits.sigmoid(), noise.sigmoid(), embedding)
            ):
                values.append(tensor.cpu().numpy())
    return tuple(np.concatenate(values) for values in result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--ssl-epochs", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    print("Audio training device:", device, flush=True)
    rows = [
        json.loads(line)
        for line in (PROCESSED / "audio_index.jsonl").read_text().splitlines()
    ]
    classes = json.loads((PROCESSED / "audit.json").read_text())["classes"]["audio"]
    features = (
        torch.from_numpy(np.load(PROCESSED / "audio_features.npy"))
        .unsqueeze(1)
        .to(device)
    )
    targets_numpy = np.array(
        [[float(name in row["labels"]) for name in classes] for row in rows],
        dtype=np.float32,
    )
    targets = torch.from_numpy(targets_numpy).to(device)
    kinds = np.array([row["kind"] for row in rows])
    noise = torch.tensor(kinds == "noise", dtype=torch.float32, device=device)
    split = np.array([row["split"] for row in rows])
    index = lambda mask: torch.tensor(np.flatnonzero(mask), device=device)
    train = index(split == "train")
    val = index(split == "validation")
    test = index(split == "test")
    ssl = index((split == "train") | (split == "unlabelled"))
    noise_bank = features[index((split == "train") & (kinds == "noise"))].float()
    model = AudioEncoder(len(classes)).to(device)
    optimizer = torch.optim.AdamW(
        list(model.encoder.parameters()) + list(model.projection.parameters()),
        lr=0.001,
        weight_decay=1e-4,
    )
    ssl_history = []
    for epoch in range(args.ssl_epochs):
        model.train()
        losses = []
        for ids in batches(ssl, 64):
            if len(ids) < 2:
                continue
            inputs = features[ids].float()
            loss = contrastive_loss(
                model.contrastive_embedding(augment_spectrogram(inputs)),
                model.contrastive_embedding(augment_spectrogram(inputs)),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        ssl_history.append(float(np.mean(losses)))
        print(
            f"Audio SSL {epoch + 1}/{args.ssl_epochs} loss {ssl_history[-1]:.4f}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=2e-4)
    weights = (
        (len(train) - targets[train].sum(0)) / targets[train].sum(0).clamp_min(1)
    ).clamp(1, 12)
    train_history = []
    best_score = -1
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for ids in batches(train, 64):
            inputs = augment_spectrogram(features[ids].float(), noise_bank)
            logits, noise_logits, _ = model(inputs)
            loss = F.binary_cross_entropy_with_logits(
                logits, targets[ids], pos_weight=weights
            ) + 0.75 * F.binary_cross_entropy_with_logits(noise_logits, noise[ids])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        probs, noise_probs, _ = predict(model, features, val)
        known = kinds[val.cpu().numpy()] == "known"
        result = probs[known] >= 0.35
        result[np.arange(len(result)), probs[known].argmax(axis=1)] = True
        truth = targets_numpy[val.cpu().numpy()][known]
        active = truth.sum(0) > 0
        macro = f1_score(
            truth[:, active], result[:, active], average="macro", zero_division=0
        )
        noise_f1 = f1_score(
            kinds[val.cpu().numpy()] == "noise", noise_probs >= 0.5, zero_division=0
        )
        score = macro + 0.3 * noise_f1
        train_history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "validation_macro_f1": float(macro),
                "validation_noise_f1": float(noise_f1),
            }
        )
        print(
            f"Audio {epoch + 1}/{args.epochs} loss {np.mean(losses):.4f} val macro F1 {macro:.3f} noise F1 {noise_f1:.3f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    known_train = index((split == "train") & (kinds == "known"))
    _, _, train_emb = predict(model, features, known_train)
    prototypes = class_prototypes(train_emb, targets_numpy[known_train.cpu().numpy()])
    vp, vn, ve = predict(model, features, val)
    calibration = calibrate(vp, ve, vn, kinds[val.cpu().numpy()], prototypes)
    tp, tn, te = predict(model, features, test)
    test_indexes = test.cpu().numpy()
    metrics = classification_metrics(
        tp,
        te,
        tn,
        targets_numpy[test_indexes],
        kinds[test_indexes],
        classes,
        prototypes,
        calibration,
        True,
    )
    novelty, outcomes = assess(tp, te, tn, prototypes, calibration)
    MODELS.mkdir(exist_ok=True)
    torch.save(
        {
            "state": {key: value.cpu() for key, value in model.state_dict().items()},
            "classes": classes,
            "prototypes": prototypes.tolist(),
            "calibration": calibration,
        },
        MODELS / "audio.pt",
    )
    np.savez_compressed(
        MODELS / "audio_test.npz",
        embeddings=te,
        probabilities=tp,
        noise=tn,
        novelty=novelty,
        outcomes=np.array(outcomes),
        indices=test_indexes,
    )
    # Real training and validation evidence supports the Adaption instruction data construction.
    for name, indexes in [("train", train), ("validation", val)]:
        probs, ns, emb = predict(model, features, indexes)
        nov, status = assess(probs, emb, ns, prototypes, calibration)
        np.savez_compressed(
            MODELS / f"audio_{name}.npz",
            probabilities=probs,
            noise=ns,
            novelty=nov,
            outcomes=np.array(status),
            indices=indexes.cpu().numpy(),
        )
    report = {
        "model": "contrastive-pretrained multilabel audio CNN",
        "device": str(device),
        "classes": classes,
        "self_supervised_loss": ssl_history,
        "training_history": train_history,
        "calibration": calibration,
        "test": metrics,
        "training_windows": int(len(train)),
    }
    (MODELS / "audio_metrics.json").write_text(json.dumps(report, indent=2))
    print("Audio held-out test:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
