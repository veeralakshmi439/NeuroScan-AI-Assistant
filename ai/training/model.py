from __future__ import annotations

import torch.nn as nn
from torchvision import models

SUPPORTED_ARCHITECTURES = ("resnet18", "efficientnet_b0")


def build_model(
    architecture: str = "resnet18",
    num_classes: int = 4,
    pretrained: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    """Build a 2D brain MRI classification model matching the inference contract."""
    arch = architecture.lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported architecture '{architecture}'. Choose one of {SUPPORTED_ARCHITECTURES}."
    )
