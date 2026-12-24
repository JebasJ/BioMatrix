"""Train and evaluate Adaption LoRA v2 for Qwen/Qwen3.5-2B on local RTX 4060 (8 GB VRAM).

Combines models/adaption_source.jsonl (1,650 rows) with normalized validation-only
models/adaption_synthetic_v2.jsonl (200 unique rows, upsampled cleanly on the train
split only), trains a fresh r=16 / alpha=32 LoRA over the exact 96 language-model
projections (192 tensors), and evaluates Base vs LoRA v1 vs LoRA v2 on the exact same
40 strictly held-out test cases used in models/adaption_lora_evaluation.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from . import evaluate as ev_mod
from . import fusion as fus_mod
from .adaption_audit import checks
from .config import DATA, MODELS, PROCESSED, ROOT, SEED
from .evaluate_adaption_lora import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    DEFAULT_ADAPTER_DIR,
    DEFAULT_BASE_DIR,
    DEFAULT_OUTPUT,
    DEFAULT_RUNTIME_DIR,
    _run_arm,
    paired_bootstrap_diff,
    score_response,
    sha256_file,
    summarize_records,
)
from .fusion import fuse
from .schemas import ModalityEvidence

SOURCE_JSONL = MODELS / "adaption_source.jsonl"
SYNTH_V2_JSONL = MODELS / "adaption_synthetic_v2.jsonl"
DEFAULT_V2_ADAPTER_DIR = DATA / "expansion/models/adaption_lora_v2"
DEFAULT_V2_EVAL_OUTPUT = MODELS / "adaption_lora_v2_evaluation.json"

PROMPT_PREFIX = (
    "Review this biodiversity evidence. Return classification, candidate species, "
    "investigation priority from 0 to 1, and an evidence-based explanation as JSON. Evidence: "
)
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
SIMULATED_TAG_RE = re.compile(r"\s*\(simulated\s+[a-z0-9_]+\s+case\)", re.IGNORECASE)


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _modality_signature(mod: dict[str, Any]) -> tuple[Any, ...]:
    return (
        mod["modality"],
        mod["classification"],
        round(float(mod["confidence"]), 5),
        round(float(mod["novelty_score"]), 5),
        round(float(mod["noise_score"]), 5),
        tuple(
            (c["species"], round(float(c["confidence"]), 5)) for c in mod.get("candidates", [])[:2]
        ),
    )


def normalize_synthetic_v2_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a synthetic_v2 row to the exact inference prompt & compact completion schema.

    Removes any shortcut cues ('synthetic slice v2' notes, internal category names in
    scenario/explanation, and decision_margin) without touching the source JSONL on disk.
    """
    raw_ev = json.loads(row["prompt"].split("Evidence: ", 1)[1])
    mods = []
    for mod in raw_ev["modalities"]:
        cleaned = {k: v for k, v in mod.items() if k != "decision_margin"}
        cleaned["notes"] = []
        mods.append(cleaned)
    evidence = {
        "scenario": "simulated evidence" if len(mods) > 1 else "observed recognition evidence",
        "modalities": mods,
        "ecological_context": raw_ev.get("ecological_context", []),
    }
    prompt = PROMPT_PREFIX + json.dumps(evidence, separators=(",", ":"))

    raw_comp = (
        json.loads(row["completion"])
        if isinstance(row["completion"], str)
        else dict(row["completion"])
    )
    explanation = SIMULATED_TAG_RE.sub("", str(raw_comp["explanation"])).strip()
    explanation = re.sub(r"\s+\.", ".", explanation)
    completion_obj = {
        "classification": raw_comp["classification"],
        "candidates": list(raw_comp["candidates"]),
        "investigation_priority": round(float(raw_comp["investigation_priority"]), 3),
        "explanation": explanation,
    }
    res = checks(
        completion_obj,
        completion_obj["classification"],
        completion_obj["candidates"],
        missing=len(mods) == 1,
        uncertain=completion_obj["classification"] in {"unknown", "ambiguous"},
        require_list=True,
    )
    if not (
        all(v for k, v in res.items() if k != "unsupported_claim") and not res["unsupported_claim"]
    ):
        raise AssertionError(f"Normalized synthetic_v2 row failed audit: {res}")

    meta = row.get("metadata", {})
    return {
        "prompt": prompt,
        "completion": json.dumps(completion_obj, separators=(",", ":")),
        "origin": "synthetic_v2",
        "stratum": f"v2:{meta.get('category', completion_obj['classification'])}",
    }


def load_training_pool() -> list[dict[str, Any]]:
    """Load adaption_source.jsonl (1,650) + normalized adaption_synthetic_v2.jsonl (200)."""
    pool: list[dict[str, Any]] = []
    for line in SOURCE_JSONL.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        comp = (
            json.loads(row["completion"])
            if isinstance(row["completion"], str)
            else row["completion"]
        )
        pool.append(
            {
                "prompt": row["prompt"],
                "completion": row["completion"]
                if isinstance(row["completion"], str)
                else json.dumps(comp, separators=(",", ":")),
                "origin": "source",
                "stratum": f"src:{row.get('scenario', 'obs')}:{comp['classification']}",
            }
        )
    for line in SYNTH_V2_JSONL.read_text().splitlines():
        if not line.strip():
            continue
        pool.append(normalize_synthetic_v2_row(json.loads(line)))
    return pool


def reconstruct_v1_heldout_cases(
    v1_eval_path: Path = DEFAULT_OUTPUT,
    tokenizer=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reconstruct the EXACT 40 held-out test cases from models/adaption_lora_evaluation.json.

    Uses cached birdnet_test.npz + dino_test.npz and dino validation reliability so every
    sample ID, prompt, token count, classification, candidate list, and priority matches
    the saved v1 evaluation bit-for-bit regardless of later vision model upgrades.
    """
    v1_eval = json.loads(v1_eval_path.read_text())
    v1_base = v1_eval["cases"]["base"]

    def _load_test_map(
        modality: str, prefix: str
    ) -> dict[str, tuple[dict[str, Any], ModalityEvidence]]:
        index_name = "audio_index.jsonl" if modality == "audio" else f"{prefix}_index.jsonl"
        rows = [json.loads(line) for line in (PROCESSED / index_name).read_text().splitlines()]
        classes = json.loads((MODELS / f"{prefix}_metrics.json").read_text())["classes"]
        with np.load(MODELS / f"{prefix}_test.npz", allow_pickle=False) as data:
            mapping = {}
            for pos, row_idx in enumerate(data["indices"]):
                row = rows[int(row_idx)]
                probs = data["probabilities"][pos]
                outcome = str(data["outcomes"][pos])
                cands = (
                    []
                    if outcome == "noise"
                    else ev_mod.candidates_from(probs, classes, modality, minimum=0.025)
                )
                ev = ModalityEvidence(
                    modality=modality,
                    classification=outcome,
                    candidates=cands,
                    confidence=float(probs.max()),
                    novelty_score=float(data["novelty"][pos]),
                    noise_score=float(data["noise"][pos]),
                    quality=0.8,
                )
                mapping[row["id"]] = (row, ev)
            return mapping

    a_map = _load_test_map("audio", "birdnet")
    i_map = _load_test_map("image", "dino")
    dino_val_f1 = float(
        json.loads((MODELS / "dino_metrics.json").read_text())["validation_macro_f1"]
    )
    bn_val_f1 = float(
        json.loads((MODELS / "birdnet_metrics.json").read_text())["validation_macro_f1"]
    )

    orig_rel = fus_mod.modality_reliability
    fus_mod.modality_reliability = lambda: {
        "audio": max(0.15, bn_val_f1),
        "image": max(0.15, dino_val_f1),
    }
    cases: list[dict[str, Any]] = []
    try:
        for rec in v1_base:
            evs: list[ModalityEvidence] = []
            lat = lon = ts = None
            group_ids: list[str] = []
            for sid, mod in zip(rec["sample_ids"], rec["modalities"], strict=True):
                row, ev = (a_map if mod == "audio" else i_map)[sid]
                assert row["split"] == "test", f"Expected test split for {sid}, got {row['split']}"
                evs.append(ev)
                group_ids.append(row["group_id"])
                if lat is None:
                    lat, lon, ts = row.get("latitude"), row.get("longitude"), row.get("timestamp")
            pred = fuse(evs, lat, lon, ts)
            evidence = {
                "scenario": "simulated evidence"
                if rec["synthetic"]
                else "observed recognition evidence",
                "modalities": [
                    item.model_dump(exclude={"segments", "decision_margin"})
                    for item in pred.modalities
                ],
                "ecological_context": pred.ecological_context,
            }
            prompt = PROMPT_PREFIX + json.dumps(evidence, separators=(",", ":"))
            ref = {
                "classification": pred.classification,
                "candidates": [c.species for c in pred.candidates],
                "investigation_priority": round(float(pred.investigation_priority), 3),
                "explanation": pred.explanation,
            }
            assert ref["classification"] == rec["expected_classification"]
            assert ref["candidates"] == rec["expected_candidates"]
            assert ref["investigation_priority"] == rec["expected_priority"]
            if tokenizer is not None:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ptok = len(tokenizer.encode(rendered))
                assert ptok == rec["prompt_tokens"], (
                    f"Prompt token mismatch on {rec['case_id']}: {ptok} vs {rec['prompt_tokens']}"
                )
            cases.append(
                {
                    "case_id": rec["case_id"],
                    "cohort": rec["cohort"],
                    "subcohort": rec.get("subcohort"),
                    "sample_ids": rec["sample_ids"],
                    "group_ids": group_ids,
                    "modalities": rec["modalities"],
                    "synthetic": rec["synthetic"],
                    "conflict": bool(rec["conflict"]),
                    "prediction": pred,
                    "prompt": prompt,
                    "reference": ref,
                }
            )
    finally:
        fus_mod.modality_reliability = orig_rel

    assert len(cases) == 40
    return cases, v1_eval


def verify_zero_test_leakage(
    train_pool: list[dict[str, Any]], test_cases: list[dict[str, Any]]
) -> dict[str, int]:
    """Verify 0 prompt and 0 modality evidence-signature overlap between training pool and 40 test cases."""
    test_prompts = {c["prompt"] for c in test_cases}
    test_sigs: set[tuple[Any, ...]] = set()
    for c in test_cases:
        ev = json.loads(c["prompt"].split("Evidence: ", 1)[1])
        for mod in ev["modalities"]:
            test_sigs.add(_modality_signature(mod))

    train_prompts = {r["prompt"] for r in train_pool}
    train_sigs: set[tuple[Any, ...]] = set()
    for r in train_pool:
        ev = json.loads(r["prompt"].split("Evidence: ", 1)[1])
        for mod in ev["modalities"]:
            train_sigs.add(_modality_signature(mod))

    prompt_overlap = len(train_prompts & test_prompts)
    sig_overlap = len(train_sigs & test_sigs)
    if prompt_overlap != 0 or sig_overlap != 0:
        raise RuntimeError(
            f"Test leakage detected! prompt_overlap={prompt_overlap}, sig_overlap={sig_overlap}"
        )
    return {
        "unique_train_pool_prompts": len(train_prompts),
        "unique_test_prompts": len(test_prompts),
        "unique_test_modality_signatures": len(test_sigs),
        "prompt_overlap": prompt_overlap,
        "modality_signature_overlap": sig_overlap,
    }


def split_train_and_internal_val(
    pool: list[dict[str, Any]],
    *,
    val_fraction: float = 0.05,
    v2_upsample: int = 4,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Stratified split into train and internal validation BEFORE upsampling synthetic_v2."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for row in pool:
        by_stratum.setdefault(row["stratum"], []).append(row)

    train_base: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for stratum in sorted(by_stratum):
        items = list(by_stratum[stratum])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_fraction)) if len(items) >= 10 else 0
        val_rows.extend(items[:n_val])
        train_base.extend(items[n_val:])

    # Assert zero prompt overlap between train_base and internal val
    assert {r["prompt"] for r in train_base}.isdisjoint({r["prompt"] for r in val_rows})

    train_rows: list[dict[str, Any]] = []
    for row in train_base:
        copies = v2_upsample if row["origin"] == "synthetic_v2" else 1
        train_rows.extend([row] * copies)
    rng.shuffle(train_rows)

    stats = {
        "source_total": sum(r["origin"] == "source" for r in pool),
        "synthetic_v2_total": sum(r["origin"] == "synthetic_v2" for r in pool),
        "internal_val_unique": len(val_rows),
        "internal_val_by_origin": dict(Counter(r["origin"] for r in val_rows)),
        "train_unique_source": sum(r["origin"] == "source" for r in train_base),
        "train_unique_synthetic_v2": sum(r["origin"] == "synthetic_v2" for r in train_base),
        "synthetic_v2_upsample_factor": v2_upsample,
        "train_weighted_rows_per_epoch": len(train_rows),
        "train_weighted_by_origin": dict(Counter(r["origin"] for r in train_rows)),
    }
    return train_rows, val_rows, stats


def _sliced_sft_loss(model, ex: dict[str, list[int]], device):
    """Compute exact assistant-only cross-entropy loss keeping only the K+1 active logits.

    Saves ~1.5-2.0 GiB VRAM on Qwen3.5-2B's 248,320-token vocabulary while producing
    mathematically identical loss and gradients to full-sequence masked cross-entropy.
    """
    import torch
    import torch.nn.functional as F

    input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
    prompt_len = int(ex["prompt_len"])
    k = len(ex["input_ids"]) - prompt_len
    if prompt_len < 1 or k < 1:
        raise ValueError(f"Invalid SFT slicing: prompt_len={prompt_len}, k={k}")
    out = model(input_ids=input_ids, use_cache=False, logits_to_keep=k + 1)
    # logits[0, i] predicts input_ids[0, prompt_len - 1 + i + 1] = input_ids[0, prompt_len + i]
    shift_logits = out.logits[0, :-1, :].float()
    targets = input_ids[0, prompt_len:]
    return F.cross_entropy(shift_logits, targets), k


def tokenize_sft_example(
    tokenizer, prompt: str, completion: str, max_seq_len: int = 1024
) -> dict[str, Any]:
    """Tokenize chat example with exact prompt_len boundary for assistant-only loss."""
    prompt_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_str = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    if len(full_ids) - prompt_len < 1 or prompt_len < 1:
        raise ValueError("Example truncated all assistant completion tokens; raise max_seq_len")
    return {"input_ids": full_ids, "prompt_len": prompt_len}


def _eval_loss(model, val_examples: list[dict[str, Any]], device) -> float:
    import torch

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for ex in val_examples:
            loss, n_sup = _sliced_sft_loss(model, ex, device)
            total_loss += float(loss.item()) * n_sup
            total_tokens += n_sup
    model.train()
    return total_loss / max(1, total_tokens)


def _subset_records(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "all": records,
        "canonical_8": [r for r in records if r["cohort"] == "canonical_8"],
        "heldout_single_20": [r for r in records if r["cohort"] == "heldout_single_20"],
        "single_sensor_28": [r for r in records if len(r["modalities"]) == 1],
        "heldout_multimodal_12": [r for r in records if r["cohort"] == "heldout_multimodal_12"],
        "conflicts_4": [r for r in records if r["conflict"]],
        "mixed_4": [r for r in records if r["case_id"].startswith("pair_mixed:")],
        "unknown_ambiguous_19": [
            r
            for r in records
            if r["expected_classification"] in ("unknown", "ambiguous") or r["conflict"]
        ],
    }


def _paired_comparison(
    ref_records: list[dict[str, Any]],
    new_records: list[dict[str, Any]],
    ref_name: str,
    new_name: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for metric in (
        "strict_json_valid",
        "recoverable_json_valid",
        "schema_exact",
        "classification_preserved",
        "species_preserved",
        "uncertainty_preserved",
        "missing_caveat_preserved",
        "conflict_caveat_preserved",
        "unsupported_claim",
        "modality_contradiction",
        "all_content_checks",
        "all_strict_checks",
        "grounded_guard_accepted",
        "priority_within_0_05",
        "priority_within_0_10",
    ):
        ci = paired_bootstrap_diff(
            [float(r["scores"][metric]) for r in ref_records],
            [float(r["scores"][metric]) for r in new_records],
        )
        out[metric] = {
            ref_name: ci["base"],
            new_name: ci["lora"],
            "delta": ci["delta"],
            "ci95_low": ci["ci95_low"],
            "ci95_high": ci["ci95_high"],
        }
    both_prio = [
        (a["scores"]["priority_abs_error"], b["scores"]["priority_abs_error"])
        for a, b in zip(ref_records, new_records, strict=True)
        if a["scores"]["priority_abs_error"] is not None
        and b["scores"]["priority_abs_error"] is not None
    ]
    if both_prio:
        ci = paired_bootstrap_diff([x[0] for x in both_prio], [x[1] for x in both_prio])
        out["priority_abs_error_paired_valid"] = {
            "paired_count": len(both_prio),
            ref_name: ci["base"],
            new_name: ci["lora"],
            "delta": ci["delta"],
            "ci95_low": ci["ci95_low"],
            "ci95_high": ci["ci95_high"],
        }
    return out


def run_train_and_eval(
    *,
    base_dir: Path = DEFAULT_BASE_DIR,
    v1_adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    v2_adapter_dir: Path = DEFAULT_V2_ADAPTER_DIR,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    v1_eval_path: Path = DEFAULT_OUTPUT,
    output_path: Path = DEFAULT_V2_EVAL_OUTPUT,
    epochs: float = 1.0,
    lr: float = 2e-4,
    grad_accum: int = 16,
    v2_upsample: int = 4,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_len: int = 1024,
    max_new_tokens: int = 768,
    dry_run_steps: int | None = None,
) -> dict[str, Any]:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    if runtime_dir.exists() and str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))

    import peft
    import tokenizers
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    _set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(v1_adapter_dir), local_files_only=True)
    test_cases, v1_eval = reconstruct_v1_heldout_cases(v1_eval_path, tokenizer=tokenizer)
    pool = load_training_pool()
    leakage_audit = verify_zero_test_leakage(pool, test_cases)
    print(f"Leakage audit PASSED: {leakage_audit}", flush=True)

    train_rows, val_rows, data_stats = split_train_and_internal_val(
        pool, val_fraction=0.05, v2_upsample=v2_upsample, seed=SEED
    )
    print(f"Dataset split: {data_stats}", flush=True)

    train_toks = [
        tokenize_sft_example(tokenizer, r["prompt"], r["completion"], max_seq_len=max_seq_len)
        for r in train_rows
    ]
    val_toks = [
        tokenize_sft_example(tokenizer, r["prompt"], r["completion"], max_seq_len=max_seq_len)
        for r in val_rows
    ]
    max_len_seen = max(len(x["input_ids"]) for x in train_toks + val_toks)
    print(
        f"Tokenized {len(train_toks)} train + {len(val_toks)} internal val rows "
        f"(max_seq_len_seen={max_len_seen})",
        flush=True,
    )

    t_load0 = time.perf_counter()
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base_dir),
        dtype=dtype,
        device_map=None,
        use_kernels=False,
        local_files_only=True,
    )
    base_model.config.use_cache = False
    # Move only the text backbone + lm_head to GPU; keep unused frozen vision tower on CPU (~750 MiB VRAM saved).
    if (
        device.type == "cuda"
        and hasattr(base_model, "model")
        and hasattr(base_model.model, "visual")
    ):
        base_model.model.language_model.to(device)
        base_model.lm_head.to(device)
        base_model.model.visual.to("cpu")
    else:
        base_model.to(device)
    if hasattr(base_model, "activation_checkpointing_enable"):
        base_model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        exclude_modules=r"model\.visual.*",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_tensors = len(trainable_params)
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    assert trainable_tensors == 192, (
        f"Expected 192 LoRA tensors matching v1, got {trainable_tensors}"
    )
    load_seconds = round(time.perf_counter() - t_load0, 2)
    print(
        f"Loaded {BASE_MODEL_ID} + fresh LoRA v2 in {load_seconds}s: "
        f"{trainable_tensors} tensors, {trainable_count:,}/{total_count:,} trainable "
        f"({100.0 * trainable_count / total_count:.3f}%)",
        flush=True,
    )

    # Probe base logits on test case 0 before training (adapter weights start at 0 -> exact base)
    probe_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": test_cases[0]["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    probe_inputs = tokenizer(probe_text, return_tensors="pt").to(device)
    model.eval()
    with torch.inference_mode(), model.disable_adapter():
        base_probe_logits = model(**probe_inputs).logits[0, -1].float().cpu()

    init_val_loss = _eval_loss(model, val_toks, device)
    print(f"Initial internal val loss (step 0): {init_val_loss:.4f}", flush=True)

    # Training loop
    n_micro_total = dry_run_steps if dry_run_steps is not None else round(len(train_toks) * epochs)
    n_opt_steps = max(1, math.ceil(n_micro_total / grad_accum))
    warmup_steps = max(1, round(0.05 * n_opt_steps))
    eval_every = max(1, round(n_opt_steps / 5)) if dry_run_steps is None else n_opt_steps

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, n_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    proc = psutil.Process(os.getpid())
    peak_train_rss_mb = proc.memory_info().rss / (1024 * 1024)

    train_log: list[dict[str, Any]] = [
        {"opt_step": 0, "epoch": 0.0, "val_loss": round(init_val_loss, 5)}
    ]
    best_val_loss = init_val_loss
    best_opt_step = 0
    best_state: dict[str, Any] | None = None

    t_train0 = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_loss = 0.0
    accum_count = 0
    rng_ep = random.Random(SEED + 99)
    order: list[int] = []

    for micro_idx in range(n_micro_total):
        if micro_idx % len(train_toks) == 0:
            order = list(range(len(train_toks)))
            rng_ep.shuffle(order)
        ex = train_toks[order[micro_idx % len(train_toks)]]
        loss, _ = _sliced_sft_loss(model, ex, device)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at micro_idx={micro_idx}: {loss}")
        (loss / grad_accum).backward()
        accum_loss += float(loss.item())
        accum_count += 1

        is_step = (micro_idx + 1) % grad_accum == 0 or (micro_idx + 1) == n_micro_total
        if is_step:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            mean_step_loss = accum_loss / max(1, accum_count)
            accum_loss = 0.0
            accum_count = 0
            cur_lr = float(scheduler.get_last_lr()[0])
            ep_now = (micro_idx + 1) / len(train_toks)
            peak_train_rss_mb = max(peak_train_rss_mb, proc.memory_info().rss / (1024 * 1024))

            entry: dict[str, Any] = {
                "opt_step": opt_step,
                "epoch": round(ep_now, 4),
                "train_loss": round(mean_step_loss, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": round(cur_lr, 8),
            }
            if opt_step % eval_every == 0 or opt_step == n_opt_steps:
                vloss = _eval_loss(model, val_toks, device)
                entry["val_loss"] = round(vloss, 5)
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    best_opt_step = opt_step
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                        if "lora_" in k
                    }
                elapsed = time.perf_counter() - t_train0
                vram_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                    if device.type == "cuda"
                    else 0.0
                )
                print(
                    f"[train] step {opt_step}/{n_opt_steps} (ep={ep_now:.2f}) "
                    f"train_loss={mean_step_loss:.4f} val_loss={vloss:.4f} "
                    f"best={best_val_loss:.4f}@{best_opt_step} lr={cur_lr:.2e} "
                    f"vram_peak={vram_mb:.0f}MiB ({elapsed:.1f}s)",
                    flush=True,
                )
            elif opt_step % 15 == 0:
                elapsed = time.perf_counter() - t_train0
                print(
                    f"[train] step {opt_step}/{n_opt_steps} (ep={ep_now:.2f}) "
                    f"train_loss={mean_step_loss:.4f} grad={grad_norm:.2f} "
                    f"lr={cur_lr:.2e} ({elapsed:.1f}s)",
                    flush=True,
                )
            train_log.append(entry)

    train_wall_seconds = round(time.perf_counter() - t_train0, 2)
    train_footprint = {
        "peak_rss_mb": round(peak_train_rss_mb, 1),
        "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0,
        "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0,
    }
    print(
        f"Training finished in {train_wall_seconds}s | best_val_loss={best_val_loss:.4f}@{best_opt_step} "
        f"| footprint={train_footprint}",
        flush=True,
    )

    if dry_run_steps is not None:
        return {
            "dry_run_steps": dry_run_steps,
            "wall_seconds": train_wall_seconds,
            "sec_per_micro_step": round(train_wall_seconds / max(1, dry_run_steps), 4),
            "train_footprint": train_footprint,
            "train_log": train_log,
        }

    # Restore best validation checkpoint before saving & evaluating
    if best_state is not None:
        _missing, unexpected = model.load_state_dict(best_state, strict=False)
        assert not unexpected, f"Unexpected keys restoring best LoRA state: {unexpected}"
        del best_state

    # Free training optimizer states & re-enable KV cache for deterministic inference
    del optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    v2_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(v2_adapter_dir))
    tokenizer.save_pretrained(str(v2_adapter_dir))
    (v2_adapter_dir / "training_log.json").write_text(json.dumps(train_log, indent=2) + "\n")

    # Verify saved adapter tensors
    norms = []
    with safe_open(v2_adapter_dir / "adapter_model.safetensors", framework="pt") as handle:
        saved_keys = list(handle.keys())
        for k in saved_keys:
            norms.append(float(handle.get_tensor(k).float().norm()))

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.to(device)
    model.eval()

    # Probe logit shift vs frozen base
    with torch.inference_mode():
        v2_probe_logits = model(**probe_inputs).logits[0, -1].float().cpu()
    max_logit_delta = float((v2_probe_logits - base_probe_logits).abs().max())
    mean_logit_delta = float((v2_probe_logits - base_probe_logits).abs().mean())
    if max_logit_delta <= 1e-6:
        raise RuntimeError("Trained LoRA v2 produced zero logit delta vs base")

    # Quick 1-case live base parity check vs saved v1_eval base case 0
    with torch.inference_mode(), model.disable_adapter():
        base_check_out = model.generate(
            **probe_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    base_check_text = tokenizer.decode(
        base_check_out[0, probe_inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    base_case0_exact_parity = base_check_text == v1_eval["cases"]["base"][0]["raw_output"]
    print(
        f"Saved LoRA v2 ({len(saved_keys)} tensors, max_logit_delta={max_logit_delta:.4f}, "
        f"base_case0_exact_parity={base_case0_exact_parity})",
        flush=True,
    )

    # Full 40-case deterministic evaluation of LoRA v2 (exact same decoding & scorer as v1!)
    v2_records, v2_eval_footprint = _run_arm(
        "lora_v2", model, tokenizer, test_cases, max_new_tokens
    )

    base_records = v1_eval["cases"]["base"]
    v1_records = v1_eval["cases"]["lora"]

    # Re-score local rules reference on exact same 40 cases
    local_records = []
    for case in test_cases:
        raw = json.dumps(case["reference"], separators=(",", ":"))
        local_records.append(
            {
                "case_id": case["case_id"],
                "cohort": case["cohort"],
                "subcohort": case.get("subcohort"),
                "sample_ids": case["sample_ids"],
                "modalities": case["modalities"],
                "synthetic": case["synthetic"],
                "conflict": case["conflict"],
                "expected_classification": case["reference"]["classification"],
                "expected_candidates": case["reference"]["candidates"],
                "expected_priority": case["reference"]["investigation_priority"],
                "prompt_tokens": 0,
                "generated_tokens": 0,
                "latency_seconds": 0.0,
                "raw_output": raw,
                "scores": score_response(case, raw),
            }
        )

    sub_base = _subset_records(base_records)
    sub_v1 = _subset_records(v1_records)
    sub_v2 = _subset_records(v2_records)
    sub_loc = _subset_records(local_records)

    summary = {
        name: {
            "base": summarize_records(sub_base[name]),
            "lora_v1": summarize_records(sub_v1[name]),
            "lora_v2": summarize_records(sub_v2[name]),
            "local_rules": summarize_records(sub_loc[name]),
        }
        for name in sub_base
    }

    ci_v2_vs_v1 = _paired_comparison(v1_records, v2_records, "lora_v1", "lora_v2")
    ci_v2_vs_base = _paired_comparison(base_records, v2_records, "base", "lora_v2")

    # Failure & divergence diagnostics (v2 vs v1)
    v2_failures = []
    v2_fixed_v1 = []
    v2_regressed_v1 = []
    for v1_r, v2_r in zip(v1_records, v2_records, strict=True):
        item = {
            "case_id": v2_r["case_id"],
            "cohort": v2_r["cohort"],
            "expected_classification": v2_r["expected_classification"],
            "expected_candidates": v2_r["expected_candidates"],
            "expected_priority": v2_r["expected_priority"],
            "v1_scores": {
                k: v1_r["scores"][k]
                for k in (
                    "strict_json_valid",
                    "schema_exact",
                    "classification_preserved",
                    "species_preserved",
                    "missing_caveat_preserved",
                    "conflict_caveat_preserved",
                    "unsupported_claim",
                    "predicted_priority",
                    "priority_abs_error",
                    "all_strict_checks",
                    "grounded_guard_accepted",
                )
            },
            "v2_scores": {
                k: v2_r["scores"][k]
                for k in (
                    "strict_json_valid",
                    "schema_exact",
                    "classification_preserved",
                    "species_preserved",
                    "missing_caveat_preserved",
                    "conflict_caveat_preserved",
                    "unsupported_claim",
                    "predicted_priority",
                    "priority_abs_error",
                    "all_strict_checks",
                    "grounded_guard_accepted",
                )
            },
            "v2_raw_excerpt": v2_r["raw_output"][:500],
        }
        if not v2_r["scores"]["all_strict_checks"]:
            v2_failures.append(item)
        if (
            v2_r["scores"]["grounded_guard_accepted"]
            and not v1_r["scores"]["grounded_guard_accepted"]
        ):
            v2_fixed_v1.append(item)
        if (
            v1_r["scores"]["grounded_guard_accepted"]
            and not v2_r["scores"]["grounded_guard_accepted"]
        ):
            v2_regressed_v1.append(item)

    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "scope": (
            "Offline reproducible training and deterministic 40-case held-out evaluation of "
            "Adaption LoRA v2 (Qwen/Qwen3.5-2B) combining models/adaption_source.jsonl (1,650) "
            "with normalized validation-only models/adaption_synthetic_v2.jsonl (200), compared "
            "apples-to-apples against saved Base and Adaption AutoScientist LoRA v1 records from "
            "models/adaption_lora_evaluation.json. Core PS2 and Ghost Population remain 100% offline "
            "with deterministic local fusion and grounded_text() authoritative."
        ),
        "input_provenance": {
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "source_jsonl_sha256": sha256_file(SOURCE_JSONL),
            "synthetic_v2_jsonl_sha256": sha256_file(SYNTH_V2_JSONL),
            "v1_evaluation_json_sha256": sha256_file(v1_eval_path),
            "base_case0_live_exact_parity": base_case0_exact_parity,
        },
        "leakage_audit": leakage_audit,
        "training": {
            "adapter_dir": str(v2_adapter_dir.relative_to(ROOT)),
            "peft_type": "LORA",
            "rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": TARGET_MODULES,
            "tensor_count": len(saved_keys),
            "trainable_parameters": trainable_count,
            "total_parameters": total_count,
            "nonzero_tensors": sum(n > 0 for n in norms),
            "min_tensor_l2_norm": round(min(norms), 6),
            "max_tensor_l2_norm": round(max(norms), 6),
            "probe_max_abs_logit_delta": round(max_logit_delta, 4),
            "probe_mean_abs_logit_delta": round(mean_logit_delta, 4),
            "dataset_split": data_stats,
            "hyperparameters": {
                "seed": SEED,
                "epochs": epochs,
                "learning_rate": lr,
                "lr_schedule": "cosine_with_5pct_warmup_min_0.05x",
                "weight_decay": 0.01,
                "micro_batch_size": 1,
                "grad_accum_steps": grad_accum,
                "effective_batch_size": grad_accum,
                "optimizer_steps": n_opt_steps,
                "max_seq_len": max_seq_len,
                "max_seq_len_seen": max_len_seen,
                "loss_masking": "assistant_completion_tokens_only",
                "gradient_checkpointing": True,
                "dtype": str(dtype),
            },
            "best_val_loss": round(best_val_loss, 5),
            "best_opt_step": best_opt_step,
            "initial_val_loss": round(init_val_loss, 5),
            "wall_seconds": train_wall_seconds,
            "train_footprint": train_footprint,
            "log_history": train_log,
        },
        "runtime": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "dtype": str(dtype),
            "decoding": {
                "do_sample": False,
                "enable_thinking": False,
                "max_new_tokens": max_new_tokens,
                "seed": SEED,
            },
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
                "tokenizers": tokenizers.__version__,
            },
            "v2_eval_footprint": v2_eval_footprint,
            "v1_eval_footprint": v1_eval["runtime"]["lora_footprint"],
            "base_eval_footprint": v1_eval["runtime"]["base_footprint"],
        },
        "summary": summary,
        "paired_bootstrap_ci_v2_minus_v1": ci_v2_vs_v1,
        "paired_bootstrap_ci_v2_minus_base": ci_v2_vs_base,
        "diagnostics": {
            "v2_strict_failure_count": len(v2_failures),
            "v2_fixed_v1_guarded_count": len(v2_fixed_v1),
            "v2_regressed_v1_guarded_count": len(v2_regressed_v1),
            "v2_fixed_v1_examples": v2_fixed_v1,
            "v2_regressed_v1_examples": v2_regressed_v1,
            "v2_strict_failures_sample": v2_failures[:10],
        },
        "cases": {
            "lora_v2": v2_records,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")

    del model, base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== ALL 40 HELD-OUT CASES (Base vs LoRA v1 vs LoRA v2) ===")
    for arm in ("base", "lora_v1", "lora_v2"):
        s = summary["all"][arm]
        print(
            f"  {arm:8s} | strict_json={s['rates']['strict_json_valid']:.3f} "
            f"schema={s['rates']['schema_exact']:.3f} cls={s['rates']['classification_preserved']:.3f} "
            f"guard={s['rates']['grounded_guard_accepted']:.3f} "
            f"strict_all={s['rates']['all_strict_checks']:.3f} "
            f"conflict={s['conditional_caveats']['conflict_caveat_on_conflict']:.3f} "
            f"missing_1m={s['conditional_caveats']['missing_caveat_on_single']:.3f} "
            f"prio_mae={s['priority']['mae']} r={s['priority']['pearson_r']} "
            f"unsup={s['rates']['unsupported_claim']:.3f} lat={s['timing']['mean_latency_seconds']}s"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--v2-upsample", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--dry-run-steps", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_V2_EVAL_OUTPUT)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_V2_ADAPTER_DIR)
    args = parser.parse_args()
    run_train_and_eval(
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        v2_upsample=args.v2_upsample,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        dry_run_steps=args.dry_run_steps,
        output_path=args.output,
        v2_adapter_dir=args.adapter_dir,
    )


if __name__ == "__main__":
    main()
