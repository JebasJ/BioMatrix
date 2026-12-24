"""Re-score saved image inputs and audit atlas retrieval separately from v1 decisions."""

import json

import joblib
import numpy as np

from .config import MODELS
from .evaluate import split_evidence
from .open_set import unit_vectors
from .vision_bioclip import score_bioclip2_bundle
from .vision_zero_shot import BASE, load_index, visual_review

OUT = BASE / "experiments/fusion_v2"


def audit(split):
    species, matrix, _ = load_index()
    names = [s["scientific_name"] for s in species]
    root = BASE / "experiments/vision_upgrade"
    det = json.loads((root / "ort_detections.json").read_text())
    bundle = joblib.load(MODELS / "bioclip2.joblib")
    entries = split_evidence("image", split)
    ids = [r["id"] for r, _ in entries]
    with np.load(MODELS / f"bioclip2_{split}.npz") as frozen:
        indices = frozen["indices"]
        with np.load(root / "ort_bioclip2_embeddings.npz") as source:
            assert source["ids"][indices].tolist() == ids
            full, crop = [unit_vectors(source[k])[indices] for k in ("full", "crop")]
        md = np.array([det[key]["max_animal_conf"] for key in ids], dtype=np.float32)
        original = score_bioclip2_bundle(bundle, full, crop, md)
        records = []
        for (row, ev), embedding in zip(entries, full, strict=True):
            before = ev.model_dump()
            ev = type(ev)(**(before | visual_review(embedding, ev.classification, ev.candidates)))
            for k in ("classification", "confidence", "candidates", "noise_score", "novelty_score"):
                assert ev.model_dump()[k] == before[k]
            raw = [names[i] for i in np.argsort(-(matrix @ embedding))[:3]]
            records.append(
                dict(
                    id=row["id"],
                    kind=row["kind"],
                    truth=row["labels"],
                    covered=bool(set(row["labels"]) & set(names)),
                    outcome=ev.classification,
                    predicted=ev.candidates[0].species if ev.candidates else None,
                    raw=raw,
                    shown=[h.scientific_name for h in ev.zero_shot_hints],
                    warning=ev.corroboration_warning.model_dump()
                    if ev.corroboration_warning
                    else None,
                    reason=ev.suppressed_reason,
                )
            )
        after = score_bioclip2_bundle(bundle, full, crop, md)
        keys = ["probabilities", "noise", "novelty", "outcomes"]

        def diff(a, b):
            return int(np.count_nonzero(np.asarray(a) != b))

        result = dict(
            records=records,
            changes={k: diff(a, b) for k, a, b in zip(keys, original, after)},
            vs_archive={k: diff(a, frozen[k]) for k, a in zip(keys, original)},
            novelty_max_abs=float(np.abs(original[2] - frozen["novelty"]).max()),
        )
    (OUT / f"visual_{split}.json").write_text(json.dumps(result, indent=2))
    print(split, result["changes"], result["vs_archive"], result["novelty_max_abs"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        audit(split)
