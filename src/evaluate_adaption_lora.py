"""Deterministic head-to-head evaluation of Qwen 3.5 2B base vs Adaption LoRA."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from .adaption_audit import checks, decode
from .adaption_explain import grounded_text
from .config import DATA, MODELS, ROOT, SEED
from .evaluate import test_evidence
from .evaluate_adaption import sample_cases
from .fusion import fuse
from .schemas import Prediction

BASE_MODEL_ID = "Qwen/Qwen3.5-2B"
BASE_MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
CHECKPOINT_ARCHIVE = MODELS / "adaption_checkpoint.tar.part"
DEFAULT_OUTPUT = MODELS / "adaption_lora_evaluation.json"
DEFAULT_RUNTIME_DIR = DATA / "expansion/runtime/qwen"
DEFAULT_BASE_DIR = DATA / "expansion/cache/hf_qwen/Qwen3.5-2B"
DEFAULT_ADAPTER_DIR = DATA / "expansion/models/adaption_lora"

CONFLICT_RE = re.compile(
    r"conflict|disagree|mismatch|contradict|inconsistent|differ(?:ent|ing)? species|diverg",
    re.IGNORECASE,
)
EXPECTED_KEYS = {
    "classification",
    "candidates",
    "investigation_priority",
    "explanation",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_prompt(prediction: Prediction, *, synthetic: bool = False) -> str:
    """Build the exact prompt schema used to train the Adaption LoRA."""
    evidence = {
        "scenario": "simulated evidence" if synthetic else "observed recognition evidence",
        "modalities": [item.model_dump(exclude={"segments"}) for item in prediction.modalities],
        "ecological_context": prediction.ecological_context,
    }
    return (
        "Review this biodiversity evidence. Return classification, candidate species, "
        "investigation priority from 0 to 1, and an evidence-based explanation as JSON. Evidence: "
        + json.dumps(evidence, separators=(",", ":"))
    )


def expected_completion(prediction: Prediction) -> dict[str, Any]:
    return {
        "classification": prediction.classification,
        "candidates": [item.species for item in prediction.candidates],
        "investigation_priority": round(float(prediction.investigation_priority), 3),
        "explanation": prediction.explanation,
    }


def _training_prompts_and_groups() -> set[str]:
    source = MODELS / "adaption_source.jsonl"
    if not source.exists():
        return set()
    prompts = set()
    for line in source.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row.get("prompt"), str):
            prompts.add(row["prompt"])
    return prompts


def _in_sample_vs_test_confidence_summary() -> dict[str, Any]:
    """Quantify confidence shift between in-sample training prompts and held-out test data."""
    source = MODELS / "adaption_source.jsonl"
    train_confs = {"audio": [], "image": []}
    if source.exists():
        for line in source.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("scenario") != "observed":
                continue
            ev = decode(row["prompt"].partition("Evidence: ")[2]) or {}
            mods = ev.get("modalities") or []
            if len(mods) == 1 and mods[0].get("classification") == "known":
                m = mods[0].get("modality")
                if m in train_confs:
                    train_confs[m].append(float(mods[0]["confidence"]))
    test_confs = {"audio": [], "image": []}
    for modality in ("audio", "image"):
        for _, ev in test_evidence(modality):
            if ev.classification == "known":
                test_confs[modality].append(float(ev.confidence))

    def stats(values: list[float]) -> dict[str, float | int]:
        arr = np.asarray(values, dtype=float)
        if not len(arr):
            return {"count": 0}
        return {
            "count": len(arr),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "p25": round(float(np.quantile(arr, 0.25)), 4),
            "p75": round(float(np.quantile(arr, 0.75)), 4),
        }

    return {
        "training_observed_known_confidence": {k: stats(v) for k, v in train_confs.items()},
        "heldout_test_known_confidence": {k: stats(v) for k, v in test_confs.items()},
    }


def build_heldout_cases() -> list[dict[str, Any]]:
    """Build 40 strictly held-out test cases with zero overlap with adaption_source.jsonl.

    Includes:
      - 8 canonical held-out single-modality cases from evaluate_adaption.sample_cases()
      - 20 additional stratified single-modality held-out test cases from disjoint groups
      - 12 held-out multimodal test pairs (4 agreeing, 4 conflicting, 4 mixed/uncertain)
    """
    train_prompts = _training_prompts_and_groups()
    cases: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_groups: set[str] = set()

    # 1. Exact 8 canonical held-out single-modality cases
    for row, pred in sample_cases():
        prompt = build_prompt(pred, synthetic=False)
        assert prompt not in train_prompts, f"Leakage detected on canonical case {row['id']}"
        assert row["split"] == "test", f"Expected test split, got {row['split']}"
        used_ids.add(row["id"])
        used_groups.add(row["group_id"])
        cases.append(
            {
                "case_id": f"canonical:{row['id']}",
                "cohort": "canonical_8",
                "sample_ids": [row["id"]],
                "group_ids": [row["group_id"]],
                "modalities": [row["modality"]],
                "synthetic": False,
                "conflict": bool(pred.conflict),
                "prediction": pred,
                "prompt": prompt,
                "reference": expected_completion(pred),
            }
        )

    # 2. Additional 20 stratified single-modality held-out test cases (10 audio, 10 image)
    audio_entries = test_evidence("audio")
    image_entries = test_evidence("image")
    quotas = {"known": 3, "unknown": 3, "noise": 2, "ambiguous": 2}
    rng = np.random.default_rng(SEED + 404)

    for modality, entries in (("audio", audio_entries), ("image", image_entries)):
        for outcome, quota in quotas.items():
            pool = [
                (row, ev)
                for row, ev in entries
                if ev.classification == outcome
                and row["id"] not in used_ids
                and row["group_id"] not in used_groups
            ]
            # Sort deterministically by confidence spread so we cover lower & moderate
            # out-of-sample confidence values (not just 0.99 easy cases).
            pool.sort(key=lambda item: (round(float(item[1].confidence), 4), item[0]["id"]))
            if len(pool) > quota:
                picks = np.linspace(0, len(pool) - 1, quota, dtype=int)
                chosen = [pool[int(i)] for i in picks]
            else:
                chosen = pool
            for row, ev in chosen:
                pred = fuse([ev], row.get("latitude"), row.get("longitude"), row.get("timestamp"))
                prompt = build_prompt(pred, synthetic=False)
                assert prompt not in train_prompts, f"Leakage detected on {row['id']}"
                assert row["split"] == "test"
                used_ids.add(row["id"])
                used_groups.add(row["group_id"])
                cases.append(
                    {
                        "case_id": f"single:{row['id']}",
                        "cohort": "heldout_single_20",
                        "sample_ids": [row["id"]],
                        "group_ids": [row["group_id"]],
                        "modalities": [modality],
                        "synthetic": False,
                        "conflict": bool(pred.conflict),
                        "prediction": pred,
                        "prompt": prompt,
                        "reference": expected_completion(pred),
                    }
                )

    # 3. 12 held-out multimodal pairs (4 agreeing, 4 conflicting, 4 mixed/uncertain)
    audio_by_species: dict[str, list[tuple[dict[str, Any], Any]]] = {}
    image_by_species: dict[str, list[tuple[dict[str, Any], Any]]] = {}
    for row, ev in audio_entries:
        if ev.classification == "known" and ev.candidates:
            audio_by_species.setdefault(ev.candidates[0].species, []).append((row, ev))
    for row, ev in image_entries:
        if ev.classification == "known" and ev.candidates:
            image_by_species.setdefault(ev.candidates[0].species, []).append((row, ev))

    shared_species = sorted(audio_by_species.keys() & image_by_species.keys())
    agree_count = 0
    for sp in shared_species:
        a_row, a_ev = audio_by_species[sp][0]
        i_row, i_ev = image_by_species[sp][0]
        pred = fuse(
            [a_ev, i_ev],
            a_row.get("latitude"),
            a_row.get("longitude"),
            a_row.get("timestamp"),
        )
        if pred.classification == "known" and not pred.conflict:
            prompt = build_prompt(pred, synthetic=True)
            assert prompt not in train_prompts
            cases.append(
                {
                    "case_id": f"pair_agree:{agree_count}:{a_row['id']}+{i_row['id']}",
                    "cohort": "heldout_multimodal_12",
                    "subcohort": "agreeing",
                    "sample_ids": [a_row["id"], i_row["id"]],
                    "group_ids": [a_row["group_id"], i_row["group_id"]],
                    "modalities": ["audio", "image"],
                    "synthetic": True,
                    "conflict": bool(pred.conflict),
                    "prediction": pred,
                    "prompt": prompt,
                    "reference": expected_completion(pred),
                }
            )
            agree_count += 1
            if agree_count == 4:
                break

    # 4 conflicting pairs (decisive audio & image with different top species)
    a_known = [
        (r, e)
        for r, e in audio_entries
        if e.classification == "known" and e.candidates and e.confidence >= 0.55
    ]
    i_known = [
        (r, e)
        for r, e in image_entries
        if e.classification == "known" and e.candidates and e.confidence >= 0.70
    ]
    conflict_count = 0
    for idx in rng.permutation(len(a_known)):
        a_row, a_ev = a_known[int(idx)]
        a_sp = a_ev.candidates[0].species
        for jdx in rng.permutation(len(i_known)):
            i_row, i_ev = i_known[int(jdx)]
            if i_ev.candidates[0].species == a_sp:
                continue
            pred = fuse(
                [a_ev, i_ev],
                a_row.get("latitude"),
                a_row.get("longitude"),
                a_row.get("timestamp"),
            )
            if pred.conflict:
                prompt = build_prompt(pred, synthetic=True)
                assert prompt not in train_prompts
                cases.append(
                    {
                        "case_id": f"pair_conflict:{conflict_count}:{a_row['id']}+{i_row['id']}",
                        "cohort": "heldout_multimodal_12",
                        "subcohort": "conflicting",
                        "sample_ids": [a_row["id"], i_row["id"]],
                        "group_ids": [a_row["group_id"], i_row["group_id"]],
                        "modalities": ["audio", "image"],
                        "synthetic": True,
                        "conflict": True,
                        "prediction": pred,
                        "prompt": prompt,
                        "reference": expected_completion(pred),
                    }
                )
                conflict_count += 1
                break
        if conflict_count == 4:
            break

    # 4 mixed / uncertain pairs (unknown+known, unknown+unknown, noise+known, ambiguous+known)
    a_unknown = [(r, e) for r, e in audio_entries if e.classification == "unknown"]
    i_unknown = [(r, e) for r, e in image_entries if e.classification == "unknown"]
    a_noise = [(r, e) for r, e in audio_entries if e.classification == "noise"]
    i_ambig = [(r, e) for r, e in image_entries if e.classification == "ambiguous"]
    mixed_specs = [
        ("unknown_audio+known_image", a_unknown[1], i_known[0]),
        ("unknown_audio+unknown_image", a_unknown[2], i_unknown[1]),
        ("noise_audio+known_image", a_noise[1], i_known[1]),
        ("known_audio+ambiguous_image", a_known[1], i_ambig[1]),
    ]
    for label, (a_row, a_ev), (i_row, i_ev) in mixed_specs:
        pred = fuse(
            [a_ev, i_ev],
            a_row.get("latitude"),
            a_row.get("longitude"),
            a_row.get("timestamp"),
        )
        prompt = build_prompt(pred, synthetic=True)
        assert prompt not in train_prompts
        cases.append(
            {
                "case_id": f"pair_mixed:{label}:{a_row['id']}+{i_row['id']}",
                "cohort": "heldout_multimodal_12",
                "subcohort": label,
                "sample_ids": [a_row["id"], i_row["id"]],
                "group_ids": [a_row["group_id"], i_row["group_id"]],
                "modalities": ["audio", "image"],
                "synthetic": True,
                "conflict": bool(pred.conflict),
                "prediction": pred,
                "prompt": prompt,
                "reference": expected_completion(pred),
            }
        )

    return cases


SCHEMA_HINT_KEYS = {
    "classification",
    "candidates",
    "candidate_species",
    "investigation_priority",
    "explanation",
    "evidence_based_explanation",
}


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool, bool]:
    """Return (parsed_dict, strict_json_valid, recoverable_json_valid)."""
    cleaned = raw_text.strip()
    strict = decode(cleaned)
    if strict is not None and bool(SCHEMA_HINT_KEYS & strict.keys()):
        return strict, True, True
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    parsed = decode(fenced)
    if parsed is not None and bool(SCHEMA_HINT_KEYS & parsed.keys()):
        return parsed, False, True
    decoder = json.JSONDecoder()
    for pos, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[pos:])
        except ValueError:
            continue
        if isinstance(obj, dict) and bool(SCHEMA_HINT_KEYS & obj.keys()):
            return obj, False, True
    return None, False, False


def normalize_candidates(value: Any) -> list[str] | None:
    if not isinstance(value, list):
        return None
    out: list[str] = []
    for item in value:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and isinstance(item.get("species"), str):
            out.append(item["species"])
        else:
            return None
    return out


def score_response(case: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Score one model response against the deterministic local Prediction."""
    prediction: Prediction = case["prediction"]
    ref = case["reference"]
    expected_cls = ref["classification"]
    expected_cands: list[str] = ref["candidates"]
    expected_prio = float(ref["investigation_priority"])
    single = len(prediction.modalities) == 1
    uncertain = expected_cls in ("unknown", "ambiguous") or bool(prediction.conflict)

    obj, strict_valid, recoverable_valid = extract_json_object(raw_text)
    audit_fields = checks(
        obj,
        expected_cls,
        expected_cands,
        missing=single,
        uncertain=uncertain,
        require_list=True,
    )
    explanation = ""
    if isinstance(obj, dict):
        raw_exp = obj.get("explanation", obj.get("evidence_based_explanation"))
        if isinstance(raw_exp, str):
            explanation = raw_exp.strip()

    raw_cands = None
    if isinstance(obj, dict):
        raw_cands = normalize_candidates(obj.get("candidates", obj.get("candidate_species")))

    candidates_exact = raw_cands == expected_cands if raw_cands is not None else False
    candidates_set = set(raw_cands) == set(expected_cands) if raw_cands is not None else False
    schema_exact = (
        isinstance(obj, dict)
        and EXPECTED_KEYS.issubset(obj.keys())
        and isinstance(obj.get("classification"), str)
        and isinstance(obj.get("candidates"), list)
        and isinstance(obj.get("investigation_priority"), (int, float))
        and not isinstance(obj.get("investigation_priority"), bool)
        and isinstance(obj.get("explanation"), str)
    )

    prio_val: float | None = None
    prio_err: float | None = None
    if isinstance(obj, dict):
        raw_p = obj.get("investigation_priority")
        if (
            isinstance(raw_p, (int, float))
            and not isinstance(raw_p, bool)
            and math.isfinite(float(raw_p))
            and 0.0 <= float(raw_p) <= 1.0
        ):
            prio_val = float(raw_p)
            prio_err = abs(prio_val - expected_prio)

    conflict_preserved = True
    if prediction.conflict:
        conflict_preserved = bool(CONFLICT_RE.search(explanation))

    modality_contradiction = False
    if single and explanation:
        sensor = prediction.modalities[0].modality
        other = "image|visual" if sensor == "audio" else "audio|acoustic"
        present = "audio|acoustic" if sensor == "audio" else "image|visual"
        modality_contradiction = bool(
            re.search(
                rf"\bonly (?:{other})\b|\b(?:{other})[ -]only\b|"
                rf"\b(?:no|without|missing) (?:{present})\b|"
                rf"\b(?:{present})(?: evidence| data)? (?:is )?(?:missing|unavailable|absent)\b",
                explanation,
                re.IGNORECASE,
            )
        )

    grounded_ok = False
    grounded_augmented = False
    grounded_error = None
    if obj is not None and obj.get("classification") == expected_cls and explanation:
        try:
            checked = grounded_text(prediction, explanation)
            grounded_ok = True
            grounded_augmented = checked != explanation
        except ValueError as exc:
            grounded_error = str(exc)

    ref_exp = ref["explanation"].strip()
    exact_template_match = bool(explanation and explanation == ref_exp)
    ref_tokens = set(re.findall(r"[a-z0-9]+", ref_exp.lower()))
    exp_tokens = set(re.findall(r"[a-z0-9]+", explanation.lower()))
    jaccard_to_template = (
        len(ref_tokens & exp_tokens) / len(ref_tokens | exp_tokens)
        if (ref_tokens or exp_tokens)
        else 0.0
    )

    all_content_checks = bool(
        recoverable_valid
        and audit_fields["classification_preserved"]
        and audit_fields["species_preserved"]
        and audit_fields["uncertainty_preserved"]
        and audit_fields["missing_caveat_preserved"]
        and conflict_preserved
        and not audit_fields["unsupported_claim"]
        and not modality_contradiction
        and audit_fields["explanation_present"]
    )
    all_strict_checks = bool(strict_valid and schema_exact and all_content_checks)

    return {
        "strict_json_valid": strict_valid,
        "recoverable_json_valid": recoverable_valid,
        "schema_exact": schema_exact,
        "classification_preserved": bool(audit_fields["classification_preserved"]),
        "species_preserved": bool(audit_fields["species_preserved"]),
        "candidates_exact_match": candidates_exact,
        "candidates_set_match": candidates_set,
        "uncertainty_preserved": bool(audit_fields["uncertainty_preserved"]),
        "missing_caveat_preserved": bool(audit_fields["missing_caveat_preserved"]),
        "conflict_caveat_preserved": conflict_preserved,
        "unsupported_claim": bool(audit_fields["unsupported_claim"]),
        "modality_contradiction": modality_contradiction,
        "explanation_present": bool(audit_fields["explanation_present"]),
        "all_content_checks": all_content_checks,
        "all_strict_checks": all_strict_checks,
        "grounded_guard_accepted": grounded_ok,
        "grounded_guard_augmented": grounded_augmented,
        "grounded_guard_error": grounded_error,
        "predicted_classification": obj.get("classification") if isinstance(obj, dict) else None,
        "predicted_candidates": raw_cands,
        "predicted_priority": prio_val,
        "expected_priority": expected_prio,
        "priority_abs_error": prio_err,
        "priority_within_0_05": bool(prio_err is not None and prio_err <= 0.05),
        "priority_within_0_10": bool(prio_err is not None and prio_err <= 0.10),
        "explanation_chars": len(explanation),
        "explanation_words": len(explanation.split()),
        "exact_template_match": exact_template_match,
        "jaccard_to_template": round(jaccard_to_template, 4),
        "explanation": explanation,
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if not n:
        return {"count": 0}
    bool_keys = [
        "strict_json_valid",
        "recoverable_json_valid",
        "schema_exact",
        "classification_preserved",
        "species_preserved",
        "candidates_exact_match",
        "candidates_set_match",
        "uncertainty_preserved",
        "missing_caveat_preserved",
        "conflict_caveat_preserved",
        "unsupported_claim",
        "modality_contradiction",
        "explanation_present",
        "all_content_checks",
        "all_strict_checks",
        "grounded_guard_accepted",
        "grounded_guard_augmented",
        "priority_within_0_05",
        "priority_within_0_10",
        "exact_template_match",
    ]
    counts = {k: int(sum(bool(r["scores"][k]) for r in records)) for k in bool_keys}
    rates = {k: round(counts[k] / n, 4) for k in bool_keys}

    prio_pairs = [
        (r["scores"]["expected_priority"], r["scores"]["predicted_priority"])
        for r in records
        if r["scores"]["predicted_priority"] is not None
    ]
    if prio_pairs:
        exp_arr = np.array([p[0] for p in prio_pairs], dtype=float)
        pred_arr = np.array([p[1] for p in prio_pairs], dtype=float)
        errs = np.abs(pred_arr - exp_arr)
        mae = float(errs.mean())
        rmse = float(np.sqrt(np.mean((pred_arr - exp_arr) ** 2)))
        pearson = (
            float(np.corrcoef(exp_arr, pred_arr)[0, 1])
            if np.std(exp_arr) > 1e-12 and np.std(pred_arr) > 1e-12
            else None
        )
    else:
        mae = rmse = pearson = None

    latencies = [float(r["latency_seconds"]) for r in records]
    gen_tokens = [int(r["generated_tokens"]) for r in records]

    # Conditional caveat rates over only the applicable cases (not diluted by N/A rows)
    single_recs = [r for r in records if len(r["modalities"]) == 1]
    uncertain_recs = [
        r
        for r in records
        if r["expected_classification"] in ("unknown", "ambiguous") or r["conflict"]
    ]
    conflict_recs = [r for r in records if r["conflict"]]
    conditional_caveats = {
        "single_modality_cases": len(single_recs),
        "missing_caveat_on_single": round(
            sum(bool(r["scores"]["missing_caveat_preserved"]) for r in single_recs)
            / len(single_recs),
            4,
        )
        if single_recs
        else None,
        "uncertain_cases": len(uncertain_recs),
        "uncertainty_on_uncertain": round(
            sum(bool(r["scores"]["uncertainty_preserved"]) for r in uncertain_recs)
            / len(uncertain_recs),
            4,
        )
        if uncertain_recs
        else None,
        "conflict_cases": len(conflict_recs),
        "conflict_caveat_on_conflict": round(
            sum(bool(r["scores"]["conflict_caveat_preserved"]) for r in conflict_recs)
            / len(conflict_recs),
            4,
        )
        if conflict_recs
        else None,
    }

    return {
        "count": n,
        "counts": counts,
        "rates": rates,
        "conditional_caveats": conditional_caveats,
        "priority": {
            "valid_count": len(prio_pairs),
            "mae": round(mae, 4) if mae is not None else None,
            "rmse": round(rmse, 4) if rmse is not None else None,
            "pearson_r": round(pearson, 4) if pearson is not None else None,
        },
        "explanation": {
            "mean_chars": round(
                float(np.mean([r["scores"]["explanation_chars"] for r in records])), 1
            ),
            "mean_words": round(
                float(np.mean([r["scores"]["explanation_words"] for r in records])), 1
            ),
            "mean_jaccard_to_template": round(
                float(np.mean([r["scores"]["jaccard_to_template"] for r in records])), 4
            ),
        },
        "timing": {
            "total_seconds": round(float(sum(latencies)), 2),
            "mean_latency_seconds": round(float(np.mean(latencies)), 3),
            "mean_generated_tokens": round(float(np.mean(gen_tokens)), 1),
            "max_generated_tokens": int(max(gen_tokens)),
            "mean_tokens_per_second": round(float(sum(gen_tokens) / max(1e-6, sum(latencies))), 2),
        },
    }


def paired_bootstrap_diff(
    base_vals: list[float], lora_vals: list[float], n_boot: int = 2000
) -> dict[str, float]:
    b = np.asarray(base_vals, dtype=float)
    l = np.asarray(lora_vals, dtype=float)
    diff = l - b
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "base": round(float(b.mean()), 4),
        "lora": round(float(l.mean()), 4),
        "delta": round(float(diff.mean()), 4),
        "ci95_low": round(float(np.quantile(means, 0.025)), 4),
        "ci95_high": round(float(np.quantile(means, 0.975)), 4),
    }


def _extract_adapter_if_needed(adapter_dir: Path) -> Path:
    if (adapter_dir / "adapter_model.safetensors").exists() and (
        adapter_dir / "adapter_config.json"
    ).exists():
        return adapter_dir
    adapter_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "--zstd", "-xf", str(CHECKPOINT_ARCHIVE), "-C", str(adapter_dir)],
        check=True,
    )
    return adapter_dir


def _verify_adapter_tensors(adapter_dir: Path, base_dir: Path) -> dict[str, Any]:
    from safetensors import safe_open

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    ad_model_cfg = json.loads((adapter_dir / "config.json").read_text())
    base_cfg = json.loads((base_dir / "config.json").read_text())
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text())
    base_keys = set(idx["weight_map"].keys())

    norms = []
    targets = set()
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as handle:
        keys = list(handle.keys())
        for k in keys:
            t = handle.get_tensor(k)
            norms.append(float(t.float().norm()))
            assert k.startswith("base_model.model."), f"Unexpected key prefix: {k}"
            base_k = (
                k.removeprefix("base_model.model.")
                .replace(".lora_A.weight", ".weight")
                .replace(".lora_B.weight", ".weight")
            )
            targets.add(base_k)

    matched = targets & base_keys
    if len(matched) != len(targets):
        raise ValueError(
            f"Adapter mismatch: only {len(matched)}/{len(targets)} target modules in base model"
        )
    text_match = {
        field: base_cfg["text_config"].get(field) == ad_model_cfg["text_config"].get(field)
        for field in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
            "head_dim",
            "layer_types",
        )
    }
    if not all(text_match.values()):
        raise ValueError(f"Base vs adapter text_config mismatch: {text_match}")
    return {
        "archive_path": str(CHECKPOINT_ARCHIVE.relative_to(ROOT)),
        "archive_sha256": sha256_file(CHECKPOINT_ARCHIVE),
        "adapter_base_model_field": cfg.get("base_model_name_or_path"),
        "resolved_base_model_id": BASE_MODEL_ID,
        "resolved_base_revision": BASE_MODEL_REVISION,
        "peft_type": cfg.get("peft_type"),
        "rank": int(cfg["r"]),
        "lora_alpha": int(cfg["lora_alpha"]),
        "lora_dropout": float(cfg["lora_dropout"]),
        "target_modules": cfg.get("target_modules"),
        "tensor_count": len(keys),
        "matched_target_modules": len(matched),
        "total_target_modules": len(targets),
        "nonzero_tensors": sum(n > 0 for n in norms),
        "min_tensor_l2_norm": round(min(norms), 6),
        "max_tensor_l2_norm": round(max(norms), 6),
        "text_config_exact_match": text_match,
    }


def _run_arm(
    arm_name: str,
    model,
    tokenizer,
    cases: list[dict[str, Any]],
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    records = []
    for idx, case in enumerate(cases):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": case["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(rendered, return_tensors="pt").to(device)
        prompt_tokens = int(encoded["input_ids"].shape[1])
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        gen_ids = output[0, prompt_tokens:]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        scores = score_response(case, raw_text)
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_mb)

        records.append(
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
                "prompt_tokens": prompt_tokens,
                "generated_tokens": len(gen_ids),
                "latency_seconds": round(elapsed, 4),
                "raw_output": raw_text,
                "scores": scores,
            }
        )
        if (idx + 1) % 8 == 0 or idx + 1 == len(cases):
            print(
                f"[{arm_name}] {idx + 1}/{len(cases)} "
                f"strict={scores['strict_json_valid']} cls={scores['classification_preserved']} "
                f"prio_err={scores['priority_abs_error']} ({elapsed:.2f}s)",
                flush=True,
            )

    footprint = {
        "peak_rss_mb": round(peak_rss_mb, 1),
        "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0,
        "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0,
    }
    return records, footprint


def run_evaluation(
    base_dir: Path = DEFAULT_BASE_DIR,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    output_path: Path = DEFAULT_OUTPUT,
    max_new_tokens: int = 320,
    limit: int | None = None,
) -> dict[str, Any]:
    if runtime_dir.exists() and str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))

    import peft
    import tokenizers
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    adapter_dir = _extract_adapter_if_needed(adapter_dir)
    verification = _verify_adapter_tensors(adapter_dir, base_dir)
    cases = build_heldout_cases()
    if limit is not None:
        cases = cases[:limit]
    print(
        f"Evaluating {len(cases)} strictly held-out cases ({Counter(c['cohort'] for c in cases)})",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base_dir),
        dtype=dtype,
        device_map=None,
        use_kernels=False,
        local_files_only=True,
    ).to(device)
    model.eval()
    base_load_seconds = round(time.perf_counter() - t_load0, 2)
    print(
        f"Loaded {BASE_MODEL_ID} on {device} ({dtype}) in {base_load_seconds}s "
        f"(VRAM alloc={torch.cuda.memory_allocated(device) / 1e6:.0f} MB)",
        flush=True,
    )

    # Probe base logits on case 0 to verify LoRA genuinely alters forward outputs
    probe_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": cases[0]["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    probe_inputs = tokenizer(probe_text, return_tensors="pt").to(device)
    with torch.inference_mode():
        base_probe_logits = model(**probe_inputs).logits[0, -1].float().cpu()

    base_records, base_footprint = _run_arm("base", model, tokenizer, cases, max_new_tokens)

    # Load LoRA adapter onto exact same base weights (fixing base_model_name_or_path via temp dir)
    t_lora0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="adaption_lora_") as tmp:
        tmp_path = Path(tmp)
        for item in adapter_dir.iterdir():
            if item.name == "adapter_config.json":
                cfg = json.loads(item.read_text())
                cfg["base_model_name_or_path"] = str(base_dir)
                (tmp_path / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
            else:
                (tmp_path / item.name).symlink_to(item.resolve())
        lora_model = PeftModel.from_pretrained(
            model,
            str(tmp_path),
            is_trainable=False,
            local_files_only=True,
        )
    lora_model.eval()
    lora_load_seconds = round(time.perf_counter() - t_lora0, 2)
    with torch.inference_mode():
        lora_probe_logits = lora_model(**probe_inputs).logits[0, -1].float().cpu()
    max_logit_delta = float((lora_probe_logits - base_probe_logits).abs().max())
    mean_logit_delta = float((lora_probe_logits - base_probe_logits).abs().mean())
    if max_logit_delta <= 1e-6:
        raise RuntimeError("LoRA adapter had zero effect on probe logits — check key mapping")
    verification["probe_max_abs_logit_delta"] = round(max_logit_delta, 4)
    verification["probe_mean_abs_logit_delta"] = round(mean_logit_delta, 4)
    print(
        f"Attached LoRA in {lora_load_seconds}s "
        f"(probe max_abs_logit_delta={max_logit_delta:.4f}, mean={mean_logit_delta:.4f})",
        flush=True,
    )

    lora_records, lora_footprint = _run_arm("lora", lora_model, tokenizer, cases, max_new_tokens)

    # Local rules baseline on the exact same 40 held-out cases
    local_records = []
    for case in cases:
        t0 = time.perf_counter()
        raw = json.dumps(case["reference"], separators=(",", ":"))
        elapsed = time.perf_counter() - t0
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
                "latency_seconds": round(elapsed, 6),
                "raw_output": raw,
                "scores": score_response(case, raw),
            }
        )

    cohorts = ["all", "canonical_8", "heldout_single_20", "heldout_multimodal_12"]
    summary = {}
    for cohort in cohorts:
        b_sub = (
            base_records if cohort == "all" else [r for r in base_records if r["cohort"] == cohort]
        )
        l_sub = (
            lora_records if cohort == "all" else [r for r in lora_records if r["cohort"] == cohort]
        )
        loc_sub = (
            local_records
            if cohort == "all"
            else [r for r in local_records if r["cohort"] == cohort]
        )
        summary[cohort] = {
            "base": summarize_records(b_sub),
            "lora": summarize_records(l_sub),
            "local_rules": summarize_records(loc_sub),
        }

    # Paired bootstrap CIs (LoRA - Base) on key metrics across all held-out cases
    paired_ci = {}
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
        "all_content_checks",
        "all_strict_checks",
        "grounded_guard_accepted",
        "priority_within_0_05",
        "priority_within_0_10",
    ):
        paired_ci[metric] = paired_bootstrap_diff(
            [float(r["scores"][metric]) for r in base_records],
            [float(r["scores"][metric]) for r in lora_records],
        )
    # Priority MAE paired comparison over cases where BOTH produced valid priority
    both_prio = [
        (b["scores"]["priority_abs_error"], l["scores"]["priority_abs_error"])
        for b, l in zip(base_records, lora_records)
        if b["scores"]["priority_abs_error"] is not None
        and l["scores"]["priority_abs_error"] is not None
    ]
    if both_prio:
        paired_ci["priority_abs_error_paired_valid"] = {
            "paired_count": len(both_prio),
            **paired_bootstrap_diff([x[0] for x in both_prio], [x[1] for x in both_prio]),
        }

    # Collect concrete failure / divergence examples for transparent reporting
    failures = {
        "lora_failures": [],
        "base_failures": [],
        "lora_better_than_base": [],
        "base_better_than_lora": [],
    }
    for b, l in zip(base_records, lora_records):
        entry = {
            "case_id": b["case_id"],
            "cohort": b["cohort"],
            "expected_classification": b["expected_classification"],
            "expected_candidates": b["expected_candidates"],
            "expected_priority": b["expected_priority"],
            "base_scores": {
                k: b["scores"][k]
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
            "lora_scores": {
                k: l["scores"][k]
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
            "base_raw_excerpt": b["raw_output"][:500],
            "lora_raw_excerpt": l["raw_output"][:500],
        }
        if not l["scores"]["all_strict_checks"]:
            failures["lora_failures"].append(entry)
        if not b["scores"]["all_strict_checks"]:
            failures["base_failures"].append(entry)
        if l["scores"]["all_strict_checks"] and not b["scores"]["all_strict_checks"]:
            failures["lora_better_than_base"].append(entry)
        if b["scores"]["all_strict_checks"] and not l["scores"]["all_strict_checks"]:
            failures["base_better_than_lora"].append(entry)

    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "scope": (
            "Offline deterministic head-to-head evaluation of Qwen/Qwen3.5-2B base vs "
            "Adaption AutoScientist LoRA (models/adaption_checkpoint.tar.part) on strictly "
            "held-out test observations (0 overlap with adaption_source.jsonl). Core PS2 and "
            "Ghost Population inference remains fully offline and independent of this LLM."
        ),
        "model_and_adapter": verification,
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
            "base_load_seconds": base_load_seconds,
            "lora_load_seconds": lora_load_seconds,
            "base_footprint": base_footprint,
            "lora_footprint": lora_footprint,
        },
        "confidence_shift_audit": _in_sample_vs_test_confidence_summary(),
        "summary": summary,
        "paired_bootstrap_ci_lora_minus_base": paired_ci,
        "diagnostics": {
            "lora_failure_count": len(failures["lora_failures"]),
            "base_failure_count": len(failures["base_failures"]),
            "lora_better_strict_count": len(failures["lora_better_than_base"]),
            "base_better_strict_count": len(failures["base_better_than_lora"]),
            "lora_failures": failures["lora_failures"][:10],
            "base_failures": failures["base_failures"][:10],
            "lora_better_examples": failures["lora_better_than_base"][:5],
            "base_better_examples": failures["base_better_than_lora"][:5],
        },
        "cases": {
            "base": base_records,
            "lora": lora_records,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")

    del lora_model, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== SUMMARY (ALL HELD-OUT CASES) ===")
    print(json.dumps(summary["all"], indent=2))
    print("\n=== PAIRED BOOTSTRAP CI (LoRA - Base) ===")
    print(json.dumps(paired_ci, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_evaluation(
        base_dir=args.base_dir,
        adapter_dir=args.adapter_dir,
        runtime_dir=args.runtime_dir,
        output_path=args.output,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
