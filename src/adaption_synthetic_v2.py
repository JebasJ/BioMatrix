"""Generate a clean, out-of-sample-calibrated, conflict-balanced synthetic training slice for Adaption AI LoRA v2.

Targets the exact failure modes measured in models/adaption_lora_evaluation.json
(4/4 multimodal conflict override, noise+known collapse, missing-sensor caveats, and
in-sample 0.995 -> out-of-sample 0.247 audio confidence priority shift) using STRICTLY
validation/out-of-sample observations (ZERO test rows, ZERO test prompts).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import numpy as np

from .adaption_audit import checks
from .adaption_pipeline import BLUEPRINT
from .config import MODELS, PROCESSED, SEED
from .fusion import GATE, decisive, fuse
from .schemas import Candidate, ModalityEvidence

OUT_JSONL = MODELS / "adaption_synthetic_v2.jsonl"
OUT_AUDIT = MODELS / "adaption_synthetic_v2_audit.json"


def _load_validation_evidence(modality: str) -> list[tuple[ModalityEvidence, dict[str, Any]]]:
    """Load strictly validation-split evidence (out-of-sample confidence, ZERO test overlap)."""
    if modality == "audio":
        prefix = "birdnet"
        index_name = "audio_index.jsonl"
    else:
        sel = (
            json.loads((MODELS / "vision_selection.json").read_text())
            if (MODELS / "vision_selection.json").exists()
            else {"prefix": "dino"}
        )
        prefix = sel["prefix"]
        index_name = f"{prefix}_index.jsonl"
    rows = [json.loads(line) for line in (PROCESSED / index_name).read_text().splitlines()]
    classes = json.loads((MODELS / f"{prefix}_metrics.json").read_text())["classes"]
    with np.load(MODELS / f"{prefix}_validation.npz", allow_pickle=False) as arc:
        indices = arc["indices"]
        probs = arc["probabilities"]
        noise = arc["noise"]
        novelty = arc["novelty"]
        outcomes = arc["outcomes"]
    items = []
    for pos, idx in enumerate(indices):
        row = rows[int(idx)]
        if row["split"] != "validation":
            raise ValueError(f"Non-validation row leaked into synthetic v2 generator: {row['id']}")
        p = probs[pos]
        cls = str(outcomes[pos])
        cands = (
            []
            if cls == "noise"
            else [
                Candidate(species=classes[j], confidence=float(p[j]), modalities=[modality])
                for j in np.argsort(-p, kind="stable")[:3]
                if float(p[j]) >= 0.025
            ]
        )
        ev = ModalityEvidence(
            modality=modality,
            classification=cls,
            candidates=cands,
            confidence=float(p.max()),
            novelty_score=float(novelty[pos]),
            noise_score=float(noise[pos]),
            quality=0.80,
            notes=["Out-of-sample validation evidence for Adaption AI synthetic slice v2."],
        )
        items.append((ev, row))
    return items


def _grounded_explanation(prediction, entries: list[ModalityEvidence], category: str) -> str:
    """Build concise, audit-verified, strictly grounded explanation text."""
    names = [c.species for c in prediction.candidates]
    lead = names[0] if names else None
    mods = [e.modality for e in entries]
    single = len(mods) == 1
    parts: list[str] = []

    if prediction.conflict:
        a_sp = (
            entries[0].candidates[0].species if entries[0].candidates else entries[0].classification
        )
        b_sp = (
            entries[1].candidates[0].species if entries[1].candidates else entries[1].classification
        )
        parts.append(
            f"The {entries[0].modality} ({a_sp}) and {entries[1].modality} ({b_sp}) streams conflict on species identity, "
            f"so this observation is held as ambiguous for field review."
        )
    elif prediction.classification == "known" and lead:
        if single:
            other = "image" if mods[0] == "audio" else "audio"
            parts.append(
                f"Observed {mods[0]} evidence supports {lead} (candidates: {', '.join(names)}); "
                f"{other} evidence is unavailable, so single-modality uncertainty remains."
            )
        else:
            noise_mods = [e.modality for e in entries if e.classification == "noise"]
            if noise_mods:
                parts.append(
                    f"Despite background {noise_mods[0]} noise, the complementary sensor supports {lead} "
                    f"(candidates: {', '.join(names)})."
                )
            else:
                parts.append(
                    f"Combined audio and image evidence supports {lead} (candidates: {', '.join(names)})."
                )
    elif prediction.classification == "unknown":
        cand_note = f" Closest known review candidates are {', '.join(names)}." if names else ""
        sensor_note = f" Only {mods[0]} evidence is available." if single else ""
        parts.append(
            f"High novelty score ({prediction.novelty_score:.2f}) flags an unfamiliar signal as an investigation candidate, "
            f"not a confirmed taxonomic discovery.{cand_note}{sensor_note}"
        )
    elif prediction.classification == "noise":
        sensor_note = f" Only {mods[0]} evidence is available." if single else ""
        parts.append(
            f"High background/empty score ({prediction.noise_score:.2f}) indicates non-target environmental noise.{sensor_note}"
        )
    else:
        cand_note = f" Ranked review candidates: {', '.join(names)}." if names else ""
        sensor_note = f" Only {mods[0]} evidence is available." if single else ""
        parts.append(
            f"Observed evidence is uncertain and held as ambiguous for manual review.{cand_note}{sensor_note}"
        )

    parts.append(
        f"Assigned investigation priority {prediction.investigation_priority:.3f} based on calibrated local fusion rules (simulated {category} case)."
    )
    return " ".join(parts)


def _promote_decisive(
    ev: ModalityEvidence, target_conf: float, min_margin: float
) -> ModalityEvidence:
    """Raise lead confidence consistently on BOTH modality and lead candidate so decisive() passes."""
    new_top = round(min(0.99, max(float(ev.candidates[0].confidence), float(target_conf))), 4)
    sec_cap = max(0.0, round(new_top - min_margin - 0.02, 4))
    new_cands = [ev.candidates[0].model_copy(update={"confidence": new_top})]
    for cand in ev.candidates[1:]:
        new_cands.append(
            cand.model_copy(update={"confidence": round(min(float(cand.confidence), sec_cap), 4)})
        )
    return ev.model_copy(update={"confidence": new_top, "candidates": new_cands})


def build_synthetic_v2(*, seed: int = SEED + 2026) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 200 unique, strictly validation-sourced synthetic conflict & confidence-calibrated records."""
    rng = np.random.default_rng(seed)
    audio_val = _load_validation_evidence("audio")
    image_val = _load_validation_evidence("image")

    a_known = [x for x in audio_val if x[0].classification == "known" and x[0].candidates]
    a_unk = [x for x in audio_val if x[0].classification == "unknown"]
    a_amb = [x for x in audio_val if x[0].classification == "ambiguous"]
    a_noise = [x for x in audio_val if x[0].classification == "noise"]

    i_known = [x for x in image_val if x[0].classification == "known" and x[0].candidates]
    i_unk = [x for x in image_val if x[0].classification == "unknown"]
    i_noise = [x for x in image_val if x[0].classification == "noise"]

    records: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    pass_counts = Counter()
    by_cat = Counter()
    by_cls = Counter()
    conf_audio_known: list[float] = []
    priority_by_cls: dict[str, list[float]] = {}
    conflict_both_decisive = 0
    candidate_conf_consistent = 0

    def try_add(category: str, entries: list[ModalityEvidence], row: dict[str, Any]) -> bool:
        nonlocal conflict_both_decisive, candidate_conf_consistent
        pred = fuse(entries, row.get("latitude"), row.get("longitude"), row.get("timestamp"))
        if category == "multimodal_conflict" and not (
            pred.conflict
            and pred.classification == "ambiguous"
            and decisive(entries[0], *GATE[:2])
            and decisive(entries[1], *GATE[2:])
        ):
            return False
        names = [c.species for c in pred.candidates]
        explanation = _grounded_explanation(pred, entries, category)
        evidence = {
            "scenario": f"simulated {category}",
            "modalities": [e.model_dump(exclude={"segments"}) for e in entries],
            "ecological_context": pred.ecological_context,
        }
        prompt = f"{BLUEPRINT}\n\nEvidence: {json.dumps(evidence, sort_keys=True)}"
        if prompt in seen_prompts:
            return False
        completion = {
            "classification": pred.classification,
            "candidates": names,
            "investigation_priority": round(float(pred.investigation_priority), 3),
            "explanation": explanation,
        }
        res = checks(
            completion,
            pred.classification,
            names,
            missing=len(entries) == 1,
            uncertain=pred.classification in {"unknown", "ambiguous"},
            require_list=True,
        )
        conflict_ok = (not pred.conflict) or bool(
            re.search(r"conflict|disagree|ambiguous", explanation, re.IGNORECASE)
        )
        all_ok = (
            all(v for k, v in res.items() if k != "unsupported_claim")
            and (not res["unsupported_claim"])
            and conflict_ok
        )
        if not all_ok:
            raise AssertionError(f"Generated synthetic v2 record failed audit: {category} -> {res}")

        seen_prompts.add(prompt)
        for k, v in res.items():
            if v:
                pass_counts[k] += 1
        pass_counts["conflict_caveat_ok"] += int(conflict_ok)
        pass_counts["all_checks_passed"] += int(all_ok)
        by_cat[category] += 1
        by_cls[pred.classification] += 1
        priority_by_cls.setdefault(pred.classification, []).append(
            float(pred.investigation_priority)
        )
        if category == "multimodal_conflict":
            conflict_both_decisive += 1
            if all(abs(e.confidence - e.candidates[0].confidence) < 1e-6 for e in entries):
                candidate_conf_consistent += 1
        if (
            len(entries) == 1
            and entries[0].modality == "audio"
            and entries[0].classification == "known"
        ):
            conf_audio_known.append(float(entries[0].confidence))
        records.append(
            {
                "prompt": prompt,
                "completion": json.dumps(completion, sort_keys=True),
                "metadata": {
                    "category": category,
                    "source_split": "validation",
                    "conflict": bool(pred.conflict),
                },
            }
        )
        return True

    # 1. 60 explicit decisive multimodal conflicts (both candidate & modality confidence aligned!)
    tries = 0
    while by_cat["multimodal_conflict"] < 60 and tries < 5000:
        tries += 1
        a_ev, a_row = a_known[int(rng.integers(len(a_known)))]
        i_ev, _ = i_known[int(rng.integers(len(i_known)))]
        if a_ev.candidates[0].species == i_ev.candidates[0].species:
            continue
        a_strong = _promote_decisive(a_ev, float(rng.uniform(0.45, 0.88)), GATE[1])
        i_strong = _promote_decisive(i_ev, float(rng.uniform(0.65, 0.96)), GATE[3])
        try_add("multimodal_conflict", [a_strong, i_strong], a_row)

    # 2. 40 mixed noise + known / unknown + known pairs (unique prompts)
    for cat, pool_a, pool_b, target in (
        ("noise_plus_known", a_noise, i_known, 20),
        ("known_plus_noise", a_known, i_noise, 10),
        ("unknown_plus_known", a_unk, i_known, 10),
    ):
        tries = 0
        while by_cat[cat] < target and tries < 2000:
            tries += 1
            a_ev, a_row = pool_a[int(rng.integers(len(pool_a)))]
            i_ev, _ = pool_b[int(rng.integers(len(pool_b)))]
            try_add(cat, [a_ev, i_ev], a_row)

    # 3 & 4. 100 single-sensor out-of-sample cases sampled WITHOUT replacement for unique prompts
    for cat, pool, target in (
        ("oos_single_known_audio", a_known, 35),
        ("oos_single_known_image", i_known, 15),
        ("oos_single_unknown_audio", a_unk, 20),
        ("oos_single_unknown_image", i_unk, 15),
        ("oos_single_ambiguous", a_amb if a_amb else a_unk, 15),
    ):
        order = rng.permutation(len(pool))
        for idx in order:
            if by_cat[cat] >= target:
                break
            ev, row = pool[int(idx)]
            try_add(cat, [ev], row)

    assert len(records) == 200, f"Expected 200 synthetic v2 records, got {len(records)}"
    assert len(seen_prompts) == len(records), "Duplicate prompts detected in synthetic v2 slice"
    assert conflict_both_decisive == 60 and candidate_conf_consistent == 60

    audit = {
        "total_records": len(records),
        "unique_prompts": len(seen_prompts),
        "conflict_both_decisive": conflict_both_decisive,
        "conflict_candidate_confidence_consistent": candidate_conf_consistent,
        "source_split": "validation_only (zero test overlap)",
        "categories": dict(by_cat),
        "classifications": dict(by_cls),
        "audit_pass_counts": dict(pass_counts),
        "all_checks_pass_rate": round(pass_counts["all_checks_passed"] / max(1, len(records)), 4),
        "oos_known_audio_confidence": {
            "count": len(conf_audio_known),
            "mean": round(float(np.mean(conf_audio_known)), 4) if conf_audio_known else None,
            "median": round(float(np.median(conf_audio_known)), 4) if conf_audio_known else None,
        },
        "mean_priority_by_classification": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(priority_by_cls.items())
        },
        "notes": (
            "Training-only synthetic augmentation slice documenting how Adaption AI's Adaptive Data / LoRA v2 "
            "pipeline addresses the 4/4 conflict override, noise+known collapse, missing-sensor caveats, and "
            "in-sample 0.995 -> out-of-sample audio confidence shift measured in models/adaption_lora_evaluation.json. "
            "No LLM retrain was launched; core PS2 and Ghost Population remain 100% offline."
        ),
    }
    return records, audit


def main():
    records, audit = build_synthetic_v2()
    OUT_JSONL.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    OUT_AUDIT.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
