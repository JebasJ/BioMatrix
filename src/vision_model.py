"""Pretrained image feature encoder with lightweight class-balanced classifier."""

import torch
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

from .config import MODELS

IMAGE_TRANSFORM = Compose(
    [
        Resize(256),
        CenterCrop(224),
        ToTensor(),
        Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def create_encoder(pretrained=False, backbone="resnet18"):
    torch.hub.set_dir(str(MODELS / "torch-cache"))
    if backbone == "dinov2":
        import os

        os.environ.setdefault("HF_HOME", str(MODELS / "huggingface"))
        import timm

        encoder = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=pretrained,
            num_classes=0,
            img_size=224,
        )
    else:
        from torchvision.models import ResNet18_Weights, resnet18

        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        encoder.fc = torch.nn.Identity()
    return encoder.eval()


def embed_images(encoder, images, device):
    inputs = torch.stack([IMAGE_TRANSFORM(image) for image in images]).to(device)
    with torch.inference_mode():
        features = encoder(inputs)
    return torch.nn.functional.normalize(features, dim=1).cpu().numpy()


def load_encoder(device, backbone="resnet18"):
    if backbone == "bioclip2":
        from .vision_bioclip import load_bioclip2_visual

        return load_bioclip2_visual(device)
    prefix = "dino" if backbone == "dinov2" else "vision"
    encoder = create_encoder(backbone=backbone)
    encoder.load_state_dict(
        torch.load(MODELS / f"{prefix}_encoder.pt", map_location="cpu", weights_only=True)
    )
    return encoder.to(device).eval()
