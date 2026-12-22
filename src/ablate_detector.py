"""Investigate Psilopogon viridis errors and ablate CallDetector without it."""

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import f1_score
from torch.nn import functional as F

from .acoustic import load_detector, window_batches
from .batch import offline
from .birdnet_features import BirdnetEncoder, combined_probabilities, score_logits
from .call_detector import CallDetector, call_spectra, predict_calls
from .config import MODELS, SEED
from .evaluate_acoustic import extra_rows, interval
from .train_calls import boxes, load_inputs, prepare_spectra, session, session_splits, target_map

OUT = MODELS / "detector_ablation"
TARGET_SPECIES = "Psilopogon viridis"


def fit_detector_without_species(rows, classes, spectra, excluded_species, directory, epochs=24):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = session_splits(rows)
    ann = boxes(classes)
    ex_idx = classes.index(excluded_species)
    indices = [
        i
        for i, r in enumerate(rows)
        if split[i] == "train"
        and r["source"].startswith("Western Ghats")
        and r["kind"] == "known"
        and excluded_species not in r["labels"]
    ]
    valid = [
        i
        for i, r in enumerate(rows)
        if split[i] == "validation" and r["kind"] == "known" and excluded_species not in r["labels"]
    ]
    target = np.stack(
        [target_map(rows[i], classes, ann[Path(rows[i]["path"]).name]) for i in indices]
    )
    target[:, ex_idx] = 0
    truth = np.array([[n in rows[i]["labels"] for n in classes] for i in valid])
    truth[:, ex_idx] = False

    X = torch.from_numpy(spectra[indices]).to(device)
    V = torch.from_numpy(spectra[valid]).to(device)
    Y = torch.from_numpy(target).to(device)
    freq = Y.amax((2, 3)).float().mean(0)
    weights = (freq.mean() / freq.clamp_min(0.01)).sqrt().clamp(0.5, 3)
    weights[ex_idx] = 0.0

    model = CallDetector(len(classes)).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    best = -1.0
    history = []
    ckpt_path = directory / "call_detector_no_pv.pt"
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in torch.randperm(len(X), device=device).split(64):
            x = X[idx].float()
            y = Y[idx].float()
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
        p[:, ex_idx] = -1.0
        hit = truth[np.arange(len(p)), p.argmax(1)].mean()
        active = truth.sum(0) > 0
        f1 = []
        for t in np.linspace(0.15, 0.85, 29):
            pred = p >= t
            pred[np.arange(len(p)), p.argmax(1)] = True
            f1.append(
                float(
                    (2 * (pred & truth).sum(0) / np.maximum(pred.sum(0) + truth.sum(0), 1))[
                        active
                    ].mean()
                )
            )
        score = hit + max(f1)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(torch.stack(losses).mean()),
                "validation_top1_non_pv": float(hit),
                "validation_macro_f1_non_pv": max(f1),
            }
        )
        if score > best:
            best = score
            torch.save(
                {
                    "state": model.state_dict(),
                    "classes": classes,
                    "excluded_species": excluded_species,
                    "epoch": epoch + 1,
                    "train_windows": len(indices),
                },
                ckpt_path,
            )
    (directory / "call_history_no_pv.json").write_text(json.dumps(history, indent=2))
    return ckpt_path


def run_detector(model, spectra, device):
    return np.concatenate(
        [
            predict_calls(
                model, torch.as_tensor(spectra[i : i + 64], device=device, dtype=torch.float32)
            )
            for i in range(0, len(spectra), 64)
        ]
    )


def summarize_scores(scores, truth, groups, pv_idx, threshold=0.275):
    top = scores.argmax(1)
    hits = truth[np.arange(len(scores)), top]
    pred = scores >= threshold
    pred[np.arange(len(scores)), top] = True
    active = truth.sum(0) > 0
    pv_mask = truth[:, pv_idx]
    non_pv_mask = ~pv_mask
    return {
        "windows": len(scores),
        "top1_correct": int(hits.sum()),
        "top1": float(hits.mean()),
        "session_top1": float(np.mean([hits[groups == g].mean() for g in np.unique(groups)])),
        "macro_f1": float(
            f1_score(truth[:, active], pred[:, active], average="macro", zero_division=0)
        ),
        "pv_windows": int(pv_mask.sum()),
        "pv_top1_correct": int((pv_mask & (top == pv_idx)).sum()),
        "any_label_hit_on_pv": int(hits[pv_mask].sum()),
        "non_pv_windows": int(non_pv_mask.sum()),
        "non_pv_top1_correct": int(hits[non_pv_mask].sum()) if non_pv_mask.any() else 0,
        "non_pv_top1": float(hits[non_pv_mask].mean()) if non_pv_mask.any() else 0.0,
    }, hits


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, classes = load_inputs()
    split = session_splits(rows)
    pv_idx = classes.index(TARGET_SPECIES)
    spectra = prepare_spectra(rows, device)

    ckpt_no_pv = OUT / "call_detector_no_pv.pt"
    if not ckpt_no_pv.exists():
        print("Training CallDetector without", TARGET_SPECIES, flush=True)
        fit_detector_without_species(rows, classes, spectra, TARGET_SPECIES, OUT, epochs=24)

    cand = joblib.load(MODELS / "acoustic_candidate/birdnet_transfer.joblib")
    det_full = load_detector(cand, device)
    ckpt = torch.load(ckpt_no_pv, map_location="cpu", weights_only=True)
    if (
        ckpt["classes"] != classes
        or ckpt["excluded_species"] != TARGET_SPECIES
        or cand["classes"] != classes
    ):
        raise ValueError("Detector checkpoint does not match ablation")
    expected = sum(
        r["source"].startswith("Western Ghats")
        and r["kind"] == "known"
        and TARGET_SPECIES not in r["labels"]
        and part == "train"
        for r, part in zip(rows, split)
    )
    if ckpt["train_windows"] != expected:
        raise ValueError("Ablation dataset changed")
    screened = joblib.load(MODELS / "birdnet_screened/birdnet_transfer.joblib")
    if screened["classes"] != classes:
        raise ValueError("Screened label order changed")
    det_no_pv = CallDetector(len(classes))
    det_no_pv.load_state_dict(ckpt["state"])
    det_no_pv.to(device).eval()

    with np.load(MODELS / "birdnet_features_mapped.npz") as d:
        id_to_pos = {rid: i for i, rid in enumerate(d["ids"])}
        pos = [id_to_pos[r["id"]] for r in rows]
        prior_all = d["prior"][pos]
        emb_all = d["embeddings"][pos]

    train_known = (split == "train") & np.array([r["kind"] == "known" for r in rows])
    calls_no_pv_train = run_detector(det_no_pv, spectra[train_known], device)
    no_pv_mean = calls_no_pv_train.mean(0)
    no_pv_std = calls_no_pv_train.std(0).clip(0.1)

    def blend_scores(prior, calls, calls_mean, calls_std, call_weight, zero_pv_detector=False):
        z_bird = (score_logits(prior) - cand["score_stats"]["prior_mean"]) / cand["score_stats"][
            "prior_std"
        ]
        z_det = (calls - calls_mean) / calls_std
        if zero_pv_detector:
            z_det = z_det.copy()
            # Keep Psilopogon viridis on bird prior scale when detector omits it
            score = (1.0 - call_weight) * z_bird + call_weight * z_det
            score[:, pv_idx] = z_bird[:, pv_idx]
        else:
            score = (1.0 - call_weight) * z_bird + call_weight * z_det
        return expit(score - 2.0), z_bird, z_det

    # Evaluate on Validation, Original Test, and Additional 48 sessions
    results = {
        "excluded_species": TARGET_SPECIES,
        "no_pv_detector_epoch": int(ckpt["epoch"]),
        "no_pv_detector_train_windows": int(ckpt["train_windows"]),
        "full_detector_train_windows": int(
            (train_known & np.array([r["source"].startswith("Western Ghats") for r in rows])).sum()
        ),
        "prior_stats_pv": {
            "pv_mean": float(cand["score_stats"]["prior_mean"][pv_idx]),
            "pv_std": float(cand["score_stats"]["prior_std"][pv_idx]),
            "median_mean": float(np.median(cand["score_stats"]["prior_mean"])),
            "median_std": float(np.median(cand["score_stats"]["prior_std"])),
        },
        "splits": {},
    }

    # Build split datasets
    ext_rows = extra_rows(classes)
    encoder = BirdnetEncoder(device, classes, cand["aliases"])
    p_ext, x_ext, dc_ext, dnp_ext, ord_ext = [], [], [], [], []
    for idx, clips in window_batches(ext_rows):
        ord_ext.extend(idx)
        waves = torch.from_numpy(np.stack(clips)).to(device)
        sp = call_spectra(waves).half()
        dc_ext.append(predict_calls(det_full, sp))
        dnp_ext.append(predict_calls(det_no_pv, sp))
        prior, embedding = encoder.encode(clips, sample_rate=32000)
        p_ext.append(prior)
        x_ext.append(embedding)
    restore = np.argsort(ord_ext)
    ext_prior = np.concatenate(p_ext)[restore]
    ext_x = np.concatenate(x_ext)[restore]
    ext_dc = np.concatenate(dc_ext)[restore]
    ext_dnp = np.concatenate(dnp_ext)[restore]

    datasets = []
    for part in ("validation", "test"):
        mask = (split == part) & np.array([r["kind"] == "known" for r in rows])
        sub_rows = [r for r, m in zip(rows, mask) if m]
        sub_dc = run_detector(det_full, spectra[mask], device)
        sub_dnp = run_detector(det_no_pv, spectra[mask], device)
        datasets.append(
            (f"original_{part}", sub_rows, prior_all[mask], emb_all[mask], sub_dc, sub_dnp)
        )

    ext_known = np.array([r["kind"] == "known" for r in ext_rows])
    datasets.append(
        (
            "additional_external",
            [r for r, m in zip(ext_rows, ext_known) if m],
            ext_prior[ext_known],
            ext_x[ext_known],
            ext_dc[ext_known],
            ext_dnp[ext_known],
        )
    )

    for split_name, sub_rows, sub_prior, sub_x, sub_dc, sub_dnp in datasets:
        truth = np.array([[n in r["labels"] for n in classes] for r in sub_rows])
        groups = np.array([session(r) for r in sub_rows])
        s_raw = sub_prior
        s_zp, _, z_dc = blend_scores(
            sub_prior,
            sub_dc,
            cand["score_stats"]["calls_mean"],
            cand["score_stats"]["calls_std"],
            0.0,
        )
        s_full, _, _ = blend_scores(
            sub_prior,
            sub_dc,
            cand["score_stats"]["calls_mean"],
            cand["score_stats"]["calls_std"],
            0.2,
        )
        s_noppv, _, z_dnp = blend_scores(
            sub_prior, sub_dnp, no_pv_mean, no_pv_std, 0.2, zero_pv_detector=True
        )
        s_screened = combined_probabilities(
            screened["classifier"],
            sub_x,
            sub_prior,
            np.ones(len(classes), bool),
            screened["weight"],
        )

        # Detector-only on non-pv windows
        non_pv = ~truth[:, pv_idx]
        det_only_full_masked = z_dc.copy()
        det_only_full_masked[:, pv_idx] = -1e9
        det_only_noppv_masked = z_dnp.copy()
        det_only_noppv_masked[:, pv_idx] = -1e9

        split_out = {}
        hits_map = {}
        for variant, sc in [
            ("raw_mapped_prior", s_raw),
            ("z_prior_only_w0", s_zp),
            ("candidate_full_w0.2", s_full),
            ("candidate_no_pv_keep_pv_prior_w0.2", s_noppv),
            ("screened_full", s_screened),
            ("detector_only_full_non_pv_classes", det_only_full_masked),
            ("detector_only_no_pv_non_pv_classes", det_only_noppv_masked),
        ]:
            if variant.startswith("detector_only"):
                # Restrict both variants to non-barbet windows and a consistent score scale.
                summ, hits = summarize_scores(
                    expit(sc[non_pv] - 2), truth[non_pv], groups[non_pv], pv_idx
                )
            else:
                cutoff = (
                    screened["calibration"]["species_threshold"]
                    if variant == "screened_full"
                    else 0.275
                )
                summ, hits = summarize_scores(sc, truth, groups, pv_idx, threshold=cutoff)
                summ["top_predictions_on_pv"] = dict(
                    Counter(classes[i] for i in sc[~non_pv].argmax(1))
                )
            split_out[variant] = summ
            hits_map[variant] = hits

        split_out["paired_bootstrap_95ci_no_pv_vs_full"] = interval(
            hits_map["candidate_no_pv_keep_pv_prior_w0.2"].astype(float)
            - hits_map["candidate_full_w0.2"].astype(float),
            groups,
        )
        split_out["paired_bootstrap_95ci_no_pv_non_pv_only"] = interval(
            hits_map["candidate_no_pv_keep_pv_prior_w0.2"][non_pv].astype(float)
            - hits_map["candidate_full_w0.2"][non_pv].astype(float),
            groups[non_pv],
        )
        split_out["paired_bootstrap_95ci_z_prior_vs_full"] = interval(
            hits_map["z_prior_only_w0"].astype(float)
            - hits_map["candidate_full_w0.2"].astype(float),
            groups,
        )
        results["splits"][split_name] = split_out

    (OUT / "report.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    with offline():
        main()
