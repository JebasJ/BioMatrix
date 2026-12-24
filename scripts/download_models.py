"""Download BioMatrix artifacts and optionally fetch selected upstream weights."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import collect_perch

DEFAULT_REPO = "whale2186/BioMatrix-models"
CLAP_CONFIG = ["config.json", "merges.txt", "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"]
CLAP_SHA = "653e7aecee42a8e7a28ab3f6d20b90d47399d74a9565ba039fda20a834085a00"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_checksums(dest, include_lora):
    sums = dest / "SHA256SUMS.txt"
    if not sums.is_file():
        print("No SHA256SUMS.txt supplied by repository")
        return
    for line in sums.read_text().splitlines():
        expected, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe checksum path")
        if not include_lora and relative.parts[0] == "adaption_lora_v2":
            continue
        file = dest / relative
        if not file.is_file() or digest(file) != expected:
            raise ValueError(f"Checksum mismatch or missing file: {name}")
    print("Verified SHA256SUMS.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "models")
    parser.add_argument("--hf-repo", default=DEFAULT_REPO)
    parser.add_argument("--revision", help="Optional revision of the team-trained model repository")
    parser.add_argument("--include-lora", action="store_true")
    parser.add_argument("--include-upstream", action="store_true")
    parser.add_argument("--include-animalclap", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    print(f"Custom: {args.hf_repo} -> {dest}; LoRA: {'included' if args.include_lora else 'excluded'}; verify SHA256SUMS.txt")
    print(f"Perch: Calotriton/perch-v2-onnx@{collect_perch.REVISION} -> {dest / 'perch_v2'} (verified sizes and SHA-256)")
    print(f"BirdNET: official birdnet.load('acoustic', '3.0', 'pt'), BIRDNET_APP_DATA={dest / 'birdnet'}")
    print("BioCLIP-2: imageomics/bioclip-2; export the OpenCLIP visual state_dict and validate strict loading with src.vision_bioclip.BioCLIP2VisionTower:")
    print("  python -c \"import open_clip,torch; from src.vision_bioclip import BioCLIP2VisionTower; m,_,_=open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip-2'); s=m.visual.state_dict(); BioCLIP2VisionTower().load_state_dict(s,strict=True); torch.save(s,'bioclip2_visual.pt')\"")
    print(f"  Move the verified bioclip2_visual.pt to {dest / 'bioclip2_visual.pt'}.")
    print("MegaDetector: agentmorris/MegaDetector v1000.0 md_v1000.0.0-larch.pt; export YOLOv11L to ONNX as megadetector_larch.onnx with 640 input; validate output against src.vision_bioclip.MegaDetectorONNX.")
    print("DINOv2 small and TorchVision ResNet18: src.vision_model.create_encoder(pretrained=True, backbone=...) then torch.save(encoder.state_dict(), destination); see src.train_vision. The classifier heads require their matching encoders.")
    print("AnimalCLAP: risashinoda/animalclap@882c7dbf52921b2cb478c991cc3a9f4b5127b8c8 and laion/clap-htsat-unfused@8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a; optional, ~594 MB; src.animalclap expects data/expansion/models/animalclap.")
    print(f"Fetch Perch and BirdNET: {args.include_upstream}; fetch AnimalCLAP: {args.include_animalclap}; remaining visual exports require manual preparation.")
    if args.dry_run:
        return
    from huggingface_hub import snapshot_download
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=args.hf_repo, revision=args.revision, local_dir=dest, allow_patterns=["*"], ignore_patterns=None if args.include_lora else ["adaption_lora_v2/*"])
    verify_checksums(dest, args.include_lora)
    if args.include_upstream:
        perch = dest / "perch_v2"
        perch.mkdir(parents=True, exist_ok=True)
        for name in collect_perch.FILES:
            collect_perch.fetch(perch / name)
        os.environ["BIRDNET_APP_DATA"] = str(dest / "birdnet")
        import birdnet
        birdnet.load("acoustic", "3.0", "pt")
    if args.include_animalclap:
        clap = dest / "animalclap"
        snapshot_download(repo_id="risashinoda/animalclap", revision="882c7dbf52921b2cb478c991cc3a9f4b5127b8c8", local_dir=clap, allow_patterns=["animalclap_epoch020.pth"])
        if digest(clap / "animalclap_epoch020.pth") != CLAP_SHA:
            raise ValueError("AnimalCLAP checkpoint checksum mismatch")
        snapshot_download(repo_id="laion/clap-htsat-unfused", revision="8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a", local_dir=clap, allow_patterns=CLAP_CONFIG)
        print(f"For src.animalclap, copy {clap} to data/expansion/models/animalclap.")


if __name__ == "__main__":
    main()
