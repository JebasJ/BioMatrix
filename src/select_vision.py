"""Select the visual feature backbone using validation metrics only."""

import json

from .config import MODELS


def main():
    baseline = json.loads((MODELS / "vision_metrics.json").read_text())
    dino = json.loads((MODELS / "dino_metrics.json").read_text())
    scores = {
        "vision": baseline["validation_macro_f1"],
        "dino": dino["validation_macro_f1"],
    }
    bioclip_path = MODELS / "bioclip2_metrics.json"
    if bioclip_path.exists():
        scores["bioclip2"] = json.loads(bioclip_path.read_text())["validation_macro_f1"]
    selected = max(scores, key=scores.get)
    result = {
        "prefix": selected,
        "selection_metric": "validation_macro_f1",
        "resnet": scores["vision"],
        "dinov2": scores["dino"],
    }
    if "bioclip2" in scores:
        result["bioclip2"] = scores["bioclip2"]
    (MODELS / "vision_selection.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
