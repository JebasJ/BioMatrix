"""Offline evidence checks. Lexical checks flag potential issues for human review."""

import json
import re
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache

from .config import MODELS

DECISIONS = {"known", "unknown", "noise", "ambiguous"}
UNCERTAIN = r"uncertain|unfamiliar|ambiguous|conflict|review|inconsistent|unknown|insufficient|cannot|possible|candidate"
MISSING = r"(?:audio|image|visual|acoustic)[ -]only|sole modality|only (?:audio|image|visual|acoustic)|(?:missing|unavailable) (?:audio|image|visual|acoustic|modality|sensor)|(?:audio|image|visual|acoustic|modality|sensor)(?: evidence| data| modalities| modality)? (?:(?:is|are) )?(?:missing|unavailable|absent)|single.modality|no (?:audio|image|visual|acoustic)|without (?:audio|image|visual|acoustic)"
CLAIM = r"confirmed (?:new species|discovery)|new species (?:confirmed|discovered)|definitely present|proved extinct|guaranteed|certainly present"


def decode(value):
    try:
        obj = json.loads(value) if isinstance(value, str) else value
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def checks(value, expected, names, missing=False, uncertain=False, require_list=False):
    obj = decode(value)
    record = obj or {}
    text = record.get("explanation", record.get("evidence_based_explanation"))
    text = text if isinstance(text, str) else ""
    # Scientific binomials and known catalog strings, with exact case for preservation.
    mentions = set(re.findall(r"\b[A-Z][a-z]{2,} [a-z]{3,}\b", text))
    genera = {n.split()[0] for n in names if n}
    foreign = [n for n in mentions if n.split()[0] in genera and n not in names]
    for prefix in ("birdnet", "dino"):
        for n in vocabulary(prefix):
            if n not in names and n.lower() in text.lower():
                foreign.append(n)
    structured = record.get("candidates", record.get("candidate_species"))
    if isinstance(structured, list):
        structured = [x.get("species") if isinstance(x, dict) else x for x in structured]
        foreign.extend(n for n in structured if n not in names)
    exact = (
        structured == names
        if require_list or structured is not None
        else all(n in text for n in names)
    )
    return {
        "json_valid": obj is not None,
        "classification_preserved": expected in DECISIONS
        and record.get("classification") == expected,
        "species_preserved": bool(obj and exact and not foreign),
        "uncertainty_preserved": bool(not uncertain or re.search(UNCERTAIN, text, re.IGNORECASE)),
        "missing_caveat_preserved": bool(not missing or re.search(MISSING, text, re.IGNORECASE)),
        "unsupported_claim": bool(foreign or re.search(CLAIM, text, re.IGNORECASE)),
        "explanation_present": bool(text.strip()),
    }


@lru_cache
def vocabulary(prefix):
    path = MODELS / f"{prefix}_metrics.json"
    return json.loads(path.read_text())["classes"] if path.exists() else []


def checkpoint(path):
    def read(name):
        return subprocess.check_output(["tar", "--zstd", "-xOf", str(path), "./" + name])

    cfg = json.loads(read("adapter_config.json"))
    data = read("adapter_model.safetensors")
    size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + size])
    header.pop("__metadata__", None)
    if max(t["data_offsets"][1] for t in header.values()) != len(data) - 8 - size:
        raise ValueError("Truncated adapter")
    eval_path = MODELS / "adaption_lora_evaluation.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text())
        all_sum = ev["summary"]["all"]
        base_vs_lora = {
            "report": "models/adaption_lora_evaluation.json",
            "base_model_id": ev["model_and_adapter"]["resolved_base_model_id"],
            "base_model_revision": ev["model_and_adapter"]["resolved_base_revision"],
            "heldout_cases": all_sum["base"]["count"],
            "strict_json_valid": {
                "base": all_sum["base"]["rates"]["strict_json_valid"],
                "lora": all_sum["lora"]["rates"]["strict_json_valid"],
            },
            "schema_exact": {
                "base": all_sum["base"]["rates"]["schema_exact"],
                "lora": all_sum["lora"]["rates"]["schema_exact"],
            },
            "classification_preserved": {
                "base": all_sum["base"]["rates"]["classification_preserved"],
                "lora": all_sum["lora"]["rates"]["classification_preserved"],
            },
            "grounded_guard_accepted": {
                "base": all_sum["base"]["rates"]["grounded_guard_accepted"],
                "lora": all_sum["lora"]["rates"]["grounded_guard_accepted"],
            },
            "priority_mae": {
                "base": all_sum["base"]["priority"]["mae"],
                "lora": all_sum["lora"]["priority"]["mae"],
            },
            "priority_pearson_r": {
                "base": all_sum["base"]["priority"]["pearson_r"],
                "lora": all_sum["lora"]["priority"]["pearson_r"],
            },
        }
    else:
        base_vs_lora = (
            "Run python -m src.evaluate_adaption_lora with local Qwen/Qwen3.5-2B weights."
        )
    return {
        "adapter_config.json": cfg,
        "tensor_count": len(header),
        "rank": cfg["r"],
        "alpha": cfg["lora_alpha"],
        "base_vs_lora": base_vs_lora,
    }


def audit(source, adapted=None):
    by_prompt = defaultdict(list)
    stats = Counter()
    for line in source:
        stats["source_rows"] += 1
        row = decode(line) or {}
        ref = decode(row.get("completion"))
        if (
            not ref
            or not isinstance(row.get("prompt"), str)
            or ref.get("classification") not in DECISIONS
        ):
            stats["source_invalid"] += 1
            continue
        stats["source_valid"] += 1
        by_prompt[row["prompt"]].append(ref)
    if adapted is None:
        return {"status": "export unavailable", **stats}
    for line in adapted:
        stats["export_rows"] += 1
        row = decode(line) or {}
        key = row.get("original_prompt") or row.get("prompt")
        refs = by_prompt.get(key, []) if isinstance(key, str) else []
        value = (
            row.get("enhanced_completion")
            if "enhanced_prompt" in row
            else row.get("enhanced_completion", row.get("completion"))
        )
        stats["export_valid"] += int(decode(value) is not None)
        if isinstance(value, str):
            value = value.strip().removeprefix("```json").removesuffix("```").strip()
        if not refs or any(r != refs[0] for r in refs):
            stats["unmatched"] += 1
            continue
        ref = refs.pop()
        stats["matched"] += 1
        text = ref.get("explanation", "")
        evidence = decode(key.partition("Evidence: ")[2]) or {}
        missing = len(evidence.get("modalities", [])) == 1 or bool(
            re.search(MISSING, text, re.IGNORECASE)
        )
        uncertain = ref["classification"] in ("unknown", "ambiguous")
        fields = checks(
            value, ref["classification"], ref.get("candidates", []), missing, uncertain, True
        )
        stats["recoverable"] += fields.pop("json_valid")
        stats["missing_required"] += missing
        stats["missing_retained"] += missing and fields["missing_caveat_preserved"]
        stats["uncertainty_required"] += uncertain
        stats["uncertainty_retained"] += uncertain and fields["uncertainty_preserved"]
        stats["all_content_checks_passed"] += not fields["unsupported_claim"] and all(
            v for k, v in fields.items() if k != "unsupported_claim"
        )
        stats.update(fields)
    return {"status": "compared", "unmatched_source": sum(map(len, by_prompt.values())), **stats}


def main():
    source = MODELS / "adaption_source.jsonl"
    adapted = MODELS / "adapted_dataset.jsonl"
    report = audit(
        source.read_text().splitlines(),
        adapted.read_text().splitlines() if adapted.exists() else None,
    )
    print(report)
    archive = MODELS / "adaption_checkpoint.tar.part"
    if archive.exists():
        report["checkpoint"] = checkpoint(archive)
        print({k: v for k, v in report["checkpoint"].items() if k != "adapter_config.json"})
    report["scope"] = (
        "Exact prompt matching. Lexical caveat and unsupported-claim checks cannot establish factual accuracy."
    )
    (MODELS / "adaption_audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
