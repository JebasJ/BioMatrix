"""Offline selective classification experiment. Never changes production predictions."""

import json
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .adaption_challenges import challenges, load_anchors
from .config import MODELS, SEED
from .evaluate import pairs, split_evidence
from .fusion import fuse

VIEWS = ("audio", "image", "paired")
MIN_RETAINED = 0.95
FEATURES = [
    f"{kind}_{feature}"
    for kind in ("audio", "image")
    for feature in ("present", "known", "confidence", "margin", "noise", "novelty", "support")
] + ["agreement"]


def features(prediction):
    """Candidate-specific evidence only. No sample IDs, species IDs, labels or LLM fields."""
    by_type = {m.modality: m for m in prediction.modalities}
    top = prediction.candidates[0].species if prediction.candidates else None
    values = []
    leaders = []
    for kind in ("audio", "image"):
        item = by_type.get(kind)
        if item is None:
            values.extend([0] * 7)
            continue
        candidates = item.candidates
        if candidates:
            leaders.append(candidates[0].species)
        gap = (candidates[0].confidence if candidates else 0) - (
            candidates[1].confidence if len(candidates) > 1 else 0
        )
        support = next((c.confidence for c in candidates if c.species == top), 0)
        values.extend(
            [
                1,
                int(item.classification == "known"),
                item.confidence,
                gap,
                item.noise_score,
                item.novelty_score,
                support,
            ]
        )
    return values + [int(len(leaders) == 2 and leaders[0] == leaders[1])]


@dataclass
class Case:
    view: str
    kind: str
    decision: str
    correct: bool
    confidence: float
    vector: list


def make_case(entries, target=None):
    prediction = fuse([ev for _, ev in entries])
    if len(entries) == 1:
        row, item = entries[0]
        view = item.modality
        kind = row["kind"]
        names = row["labels"] if kind == "known" else []
    else:
        view = "paired"
        shared = set(entries[0][0]["labels"]).intersection(entries[1][0]["labels"])
        if target is not None and target not in shared:
            raise ValueError("Invalid same-species pair")
        names = shared if target is None else [target]
        kind = "known" if names else "mismatch"
    hit = bool(prediction.candidates and prediction.candidates[0].species in names)
    return Case(
        view, kind, prediction.classification, hit, prediction.confidence, features(prediction)
    )


def load_split(split, seen):
    entries = split_evidence("audio", split) + split_evidence("image", split)
    groups = {row["group_id"] for row, _ in entries}
    if seen.intersection(groups):
        raise ValueError("Source group spans splits")
    seen.update(groups)
    cases = [make_case([entry]) for entry in entries]
    same, different = pairs(split)
    cases.extend(make_case([a, i], name) for name, a, i in same + different)
    return entries, cases, len(groups)


def preference(case):
    """Local preference draft. Hide reference labels, sample IDs and modality identities of taxa."""
    if case.decision != "known":
        raise ValueError("Preference requires a gated known prediction")
    accept, review = '{"decision":"accept"}', '{"decision":"review"}'
    return {
        "prompt": "Should the leading species be accepted or reviewed? "
        + json.dumps(dict(zip(FEATURES, case.vector, strict=True)), sort_keys=True),
        "chosen": accept if case.correct else review,
        "rejected": review if case.correct else accept,
    }


def build_training(training, cases):
    anchors, audit = load_anchors()
    base = [case for case in cases if case.decision == "known"]
    extra = []
    counts = Counter()
    records = []
    seen = set()
    for anchor, kind, entries in challenges(anchors, training):
        ids = tuple(row["id"] for row, _ in entries)
        if ids in seen:
            continue
        seen.add(ids)
        case = make_case(entries)
        counts[kind] += 1
        mixed = any(ev.modality == "audio" and len(row["labels"]) > 1 for row, ev in entries)
        counts["multi_label_audio"] += mixed
        eligible = case.decision == "known"
        records.append(
            {
                "ids": ids,
                "scenario": kind,
                "multi_label_audio": mixed,
                "eligible": eligible,
                "anchor": asdict(anchor),
            }
        )
        if eligible:
            extra.append((case, anchor))
            counts[f"eligible_{kind}"] += 1
    if not extra:
        raise ValueError("No verified training challenges available")
    report = {
        "base_eligible": len(base),
        "audit": audit,
        "challenge_counts": dict(counts),
        "eligible": len(extra),
        "unique_anchors_used": len({a.sample_id for _, a in extra}),
    }
    return base, extra, records, report


def fit(base, extra=(), priority=None):
    """Equal total augmentation weight for both priority arms."""
    rows = base + [case for case, _ in extra]
    weights = np.ones(len(rows))
    if extra:
        factors = np.array([1.0 + getattr(anchor, priority) for _, anchor in extra])
        weights[len(base) :] = factors / factors.mean()
    model = LogisticRegression(random_state=SEED, max_iter=1000)
    model.fit([c.vector for c in rows], [c.correct for c in rows], sample_weight=weights)
    return {"coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def score(case, model):
    if model is None:
        return case.confidence
    return model["intercept"] + sum(
        w * x for w, x in zip(model["coefficients"], case.vector, strict=True)
    )


def calibrate(validation, model):
    """Use the largest cutoff retaining at least 95% of correct validation accepts per view."""
    thresholds = {}
    for view in VIEWS:
        correct = sorted(
            score(c, model)
            for c in validation
            if c.view == view and c.decision == "known" and c.correct
        )
        if not correct:
            raise ValueError(f"No correct validation accepts for {view}")
        thresholds[view] = correct[len(correct) - int(np.ceil(len(correct) * MIN_RETAINED))]
    return thresholds


def decide(case, model, thresholds):
    if case.decision == "known" and thresholds and score(case, model) < thresholds[case.view]:
        return "ambiguous"
    return case.decision


def metrics(cases, model, thresholds):
    result = {}
    for view in VIEWS:
        rows = [c for c in cases if c.view == view]
        for name in ["clean", "mismatch"] if view == "paired" else [view]:
            subset = [
                c
                for c in rows
                if view != "paired" or (name == "mismatch") == (c.kind == "mismatch")
            ]
            accepted = [c for c in subset if decide(c, model, thresholds) == "known"]
            unknown = [c for c in subset if c.kind == "unknown"]
            correct = sum(c.correct for c in accepted)
            known = [c for c in subset if c.kind == "known"]
            # Two-class F1 for the accept/review task among the same original accepts.
            eligible = [c for c in subset if c.decision == "known"]
            result[name] = {
                "accept_review_macro_f1": float(
                    f1_score(
                        [c.correct for c in eligible],
                        [decide(c, model, thresholds) == "known" for c in eligible],
                        labels=[False, True],
                        average="macro",
                        zero_division=0,
                    )
                )
                if view != "paired" and eligible
                else None,
                "count": len(subset),
                "top1_known": sum(c.correct for c in known) / len(known) if known else None,
                "accepted": len(accepted),
                "accepted_correct": correct,
                "accepted_wrong": len(accepted) - correct,
                "coverage": len(accepted) / len(subset),
                "error_among_accepted": 1 - correct / len(accepted) if accepted else None,
                "abstentions": sum(decide(c, model, thresholds) == "ambiguous" for c in subset),
                "unknown_recall": sum(c.decision == "unknown" for c in unknown) / len(unknown)
                if unknown
                else None,
                "false_known_on_unknown": sum(c.kind == "unknown" for c in accepted),
            }
    return result


def experiment():
    seen = set()
    training, cases, n_train = load_split("train", seen)
    base, extra, records, report = build_training(training, cases)
    _, validation, n_val = load_split("validation", seen)
    arms = {
        "gated": None,
        "confidence": None,
        "learned": fit(base),
        "source_priority": fit(base, extra, "original"),
        "adaption_priority": fit(base, extra, "enhanced"),
    }
    cutoffs = {
        name: calibrate(validation, model) if name != "gated" else {}
        for name, model in arms.items()
    }
    # All coefficients and cutoffs are frozen before loading held-out predictions.
    _, test, n_test = load_split("test", seen)
    report.update(
        {
            "scope": "Review-only veto of gated known predictions. In-sample base scores for training. Singles are real. Pairs are simulations. Held-out splits were used in prior project evaluations.",
            "groups": {"train": n_train, "validation": n_val, "test": n_test},
            "features": FEATURES,
            "seed": SEED,
            "minimum_validation_retention": MIN_RETAINED,
            "arms": {},
        }
    )
    for name, model in arms.items():
        report["arms"][name] = {
            "model": model,
            "thresholds": cutoffs[name],
            "validation": metrics(validation, model, cutoffs[name]),
            "test": metrics(test, model, cutoffs[name]),
        }
    drafts = [preference(c) for c, _ in extra]
    report["draft_preferences"] = dict(Counter(json.loads(r["chosen"])["decision"] for r in drafts))
    return report, records, drafts


def main():
    with threadpool_limits(limits=1):
        report, records, drafts = experiment()
    out = MODELS / "decision_experiment"
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "challenges.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "preferences.jsonl").write_text("".join(json.dumps(r) + "\n" for r in drafts))
    print(report["audit"], report["challenge_counts"], flush=True)
    for name, arm in report["arms"].items():
        print(
            name, {k: (v["accepted_correct"], v["accepted_wrong"]) for k, v in arm["test"].items()}
        )


if __name__ == "__main__":
    main()
