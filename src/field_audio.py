"""Verify field recordings and evaluate frozen audio policies without training on the holdout."""

import hashlib
import json
from collections import Counter

import numpy as np
import soundfile as sf
import torch
from threadpoolctl import threadpool_limits

from scripts import collect_india_b as india
from scripts import collect_wabad as wabad

from .audio_expansion import pcm_digest
from .audit_timing import CUTOFF, annotation_mask, timing_percentile, waveform_peaks
from .batch import offline
from .config import DATA
from .evaluate_audio_review import existing_audio_hashes
from .features import decode_audio
from .inference import WildlifeModels

OUT = india.OUT.parent.parent / "experiments" / "field_audio"


def prior_hashes():
    """Compare with previous local audio used for fitting and field evaluations."""
    base = india.OUT.parent
    extra = list((base / "session_check").glob("*.flac"))
    extra.extend((base / "ghats_pilot").glob("*.flac"))
    extra.extend((base / "paired_tamil_nadu/unseen").glob("*.flac"))
    extra.extend(
        path for path in (base / "paired_tamil_nadu").glob("tamilNadu_*") if not path.suffix
    )
    for group in ("verified_calls", "frog_check"):
        meta = json.loads((base / group / "inventory.json").read_text())
        extra.extend(
            base / group / key for key in (meta["timed"] if group == "frog_check" else meta)
        )
    # Include the earlier Type B files even when omitted from the classifier index.
    for folder in ("Goa", "Tamil_Nadu"):
        extra.extend(
            p
            for p in (DATA / "India_Ecoacoustics" / folder).rglob("*")
            if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts
        )
    hashes = existing_audio_hashes(extra)
    for group in ("focal_check", "discovery_check", "frog_check"):
        records = json.loads((base / group / "inventory.json").read_text())
        if group == "frog_check":
            records = records["focal"]
        hashes.update(r["pcm_sha256"] for r in records)
    return hashes


def check_audio(folder, records, prior, seen):
    """Decode each full file. Never replace a bad example with a better prediction.

    Mark copies of earlier local audio for exclusion. Reject copies within the new files.
    """
    checks = {}
    for name, r in records.items():
        path = folder / name
        if (
            name != r["id"]
            or path.name != name
            or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]
        ):
            raise ValueError(f"Recording changed: {name}")
        try:
            samples, rate = sf.read(path, dtype="float32")
            digest = pcm_digest(path)
            decoder = "soundfile"
        except sf.LibsndfileError:
            samples = decode_audio(path, sample_rate_target=32000, local_only=True)
            rate = 32000
            pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2")
            digest = hashlib.sha256(pcm.tobytes()).hexdigest()
            decoder = "ffmpeg_32k_mono"
        if not len(samples) or not np.isfinite(samples).all() or np.ptp(samples) == 0:
            raise ValueError(f"Invalid audio: {name}")
        if digest in seen:
            raise ValueError(f"Repeated audio: {name}")
        seen.add(digest)
        checks[name] = {
            "pcm_sha256": digest,
            "repeated_prior": digest in prior,
            "seconds": len(samples) / rate,
            "sample_rate": rate,
            "decoder": decoder,
        }
    return checks


def valid(box):
    a, b, low, high, _ = box
    return 0 <= a < b <= 60 and 0 <= low < high <= 24000


def timed_references(boxes, classes):
    """Use each short event once. Longer boxes veto pure known and unfamiliar labels.

    Known windows contain only local species. Empty windows overlap no annotation.
    """
    refs = []
    for start in range(0, 60, 4):
        active = {n for a, b, _, _, n in boxes if a < start + 4 and b > start}
        labels = {n for a, b, _, _, n in boxes if b - a <= 4 and start <= (a + b) / 2 < start + 4}
        local = sorted(labels & classes)
        other = sorted(labels - classes)
        if local and other:
            kind = "mixed"
        elif other and not active.intersection(classes):
            kind = "unfamiliar"
        elif local and not other and active <= classes:
            kind = "known"
        elif not active:
            kind = "empty"
        else:
            kind = "excluded"
        refs.append({"start": start, "kind": kind, "local": local, "other": other})
    return refs


def evidence_item(evidence, labels):
    ranked = [c.species for c in evidence.candidates]
    return {
        "decision": evidence.classification,
        "candidates": ranked,
        "first_hit": bool(ranked and ranked[0] in labels),
        "retained": bool(set(ranked[:4]).intersection(labels)),
    }


def summary(items):
    return {
        "n": len(items),
        "decisions": dict(Counter(r["decision"] for r in items)),
        "first_hits": sum(r["first_hit"] for r in items),
        "correct_known": sum(r["first_hit"] and r["decision"] == "known" for r in items),
        # Default BirdNET hides candidates below 0.15, so a known window can name no species.
        "wrong_known": sum(
            r["decision"] == "known" and bool(r["candidates"]) and not r["first_hit"] for r in items
        ),
        "known_without_species": sum(
            r["decision"] == "known" and not r["candidates"] for r in items
        ),
        "retained": sum(r["retained"] for r in items),
        "flagged_retained": sum(r["decision"] == "unknown" and r["retained"] for r in items),
    }


def minute(name):
    # Released files differ from 60 seconds by at most one sample at 48 kHz.
    wave = decode_audio(wabad.OUT / name, sample_rate_target=32000, local_only=True)
    return np.pad(wave[:1920000], (0, max(0, 1920000 - len(wave))))


def timed_cases(records, models):
    classes = set(models["baseline"].audio_classes)
    rows = []
    checks = {}
    for name, r in sorted(records.items()):
        wave = minute(name)
        boxes = [b for b in r["boxes"] if valid(b)]
        peaks, duration = waveform_peaks(wave, "cpu")
        rank = timing_percentile(peaks, annotation_mask(boxes, duration))
        checks[name] = {"timing_percentile": rank, "invalid": len(r["boxes"]) - len(boxes)}
        for ref in timed_references(boxes, classes):
            rows.append({"id": name, **ref})
    # Keep every timestamp and file. The timing screen never selects predictions.
    for name in sorted(records):
        wave = minute(name)
        refs = [r for r in rows if r["id"] == name]
        for method, model in models.items():
            for row, segment in zip(refs, model.analyze_audio(wave).segments, strict=True):
                if segment.start != row["start"]:
                    raise ValueError("Incorrect time grid")
                row[method] = evidence_item(segment, row["local"])
    results = {
        "timing_pass": sum((r["timing_percentile"] or 0) >= CUTOFF for r in checks.values()),
        "invalid_boxes": sum(r["invalid"] for r in checks.values()),
        "counts": dict(Counter(r["kind"] for r in rows)),
    }
    for kind in ("mixed", "unfamiliar", "known", "empty"):
        results[kind] = {k: summary([r[k] for r in rows if r["kind"] == kind]) for k in models}
    return {"summary": results, "timing": checks, "cases": rows}


def policies():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    choices = {
        name: WildlifeModels(audio_variant=name)
        for name in ("baseline", "margin_review", "screened_full")
    }
    if any(m.birdnet is None for m in choices.values()):
        raise ValueError("Missing cached BirdNET variants")
    return choices


def validate_plan(plan, inventory):
    if not plan or set(plan) != set(inventory):
        raise ValueError("Incomplete field inventory")
    for key, record in plan.items():
        if any(inventory[key].get(k) != v for k, v in record.items()):
            raise ValueError("Changed recording metadata or partition")


def field_inventory():
    records = json.loads((india.OUT / "inventory.json").read_text())
    plan = india.selection()
    if plan != json.loads((india.OUT / "plan.json").read_text()):
        raise ValueError("Type B selection changed")
    validate_plan(plan, records)
    for name in wabad.FILES:
        wabad.verify(wabad.OUT / name)
    timed = wabad.inventory()
    if timed != json.loads((wabad.OUT / "inventory.json").read_text()):
        raise ValueError("WABAD inventory changed")
    return records, timed


def describe(records, checks):
    return {
        "recordings": len(records),
        "bytes": sum(r["bytes"] for r in records.values()),
        "seconds": sum(checks[name]["seconds"] for name in records),
        "sessions": len({r["session"] for r in records.values()}),
        "sites": len({r["site"] for r in records.values()}),
        "species": dict(Counter(n for r in records.values() for n in r.get("all_labels", []))),
        "decoders": dict(Counter(checks[k]["decoder"] for k in records)),
        "prior_contributor": sum(r.get("prior_contributor", False) for r in records.values()),
    }


def check_partitions(records):
    """Only single-labelled Kerala recordings can supply a positive training bag."""
    train = []
    for r in records.values():
        if r["split"] != india.SPLITS[r["state"]]:
            raise ValueError("Incorrect partition")
        if r["split"] == "development" and r["local"] and len(r["all_labels"]) == 1:
            train.append(r)
    return train


def diagnostic_cases(records, models):
    results = []
    for name, r in records.items():
        if r["split"] != "diagnostic":
            continue
        wave = decode_audio(india.OUT / name, sample_rate_target=32000, local_only=True)
        results.append(
            {
                "id": name,
                **{k: evidence_item(m.analyze_audio(wave), r["labels"]) for k, m in models.items()},
            }
        )
    return {"summary": {k: summary([r[k] for r in results]) for k in models}, "cases": results}


def main():
    from .field_transfer import validation

    records, timed = field_inventory()
    prior = prior_hashes()
    count = len(prior)
    seen = set()
    checks = check_audio(wabad.OUT, timed, prior, seen)
    checks.update(check_audio(india.OUT, records, prior, seen))
    if any(checks[name]["repeated_prior"] for name in timed):
        raise ValueError("WABAD repeats earlier audio")
    # Exclude earlier copies before any prediction. Different metadata can share a waveform.
    excluded = sorted(k for k in records if checks[k]["repeated_prior"])
    records = {k: r for k, r in records.items() if k not in excluded}
    if any(india.SPLITS[k.split("_")[0]] == "holdout" for k in excluded):
        raise ValueError("Holdout repeats earlier audio")
    stats = {"DONG": describe(timed, checks)}
    for state in india.ARCHIVES:
        stats[state] = describe({k: r for k, r in records.items() if r["state"] == state}, checks)
    print("Verified", len(checks), "new recordings against", count, "prior PCM hashes", flush=True)
    print("Excluded earlier copies", excluded, flush=True)
    train = check_partitions(records)
    models = policies()
    fit = validation(train, india.OUT, models["screened_full"])
    for key in ("screened", "plus_kerala"):
        print(key, fit[key]["known_top1_accuracy"], fit[key]["known_macro_f1"], flush=True)
    diagnostic = diagnostic_cases(records, models)
    print("Karnataka", diagnostic["summary"], flush=True)
    field = timed_cases(timed, models)
    print("WABAD", field["summary"], flush=True)
    report = {
        "scope": "No holdout predictions. Type B labels apply to entire files. DONG event midpoints are grouped into four-second windows.",
        "prior_pcm": count,
        "excluded_prior_copies": excluded,
        "sources": stats,
        "checks": checks,
        "validation": fit,
        "karnataka": diagnostic,
        "wabad": field,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with offline(), threadpool_limits(limits=1):
        main()
