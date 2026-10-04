from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class MaskGuidedResNet18(nn.Module):
    """ResNet18 whose classifier is forced through a supervised spatial gate."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.mask_head = nn.Conv2d(512, 1, kernel_size=1)
        self.classifier = nn.Linear(512, 2)

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.stem(images)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        mask_logits = self.mask_head(features)
        attention = torch.sigmoid(mask_logits).clamp_min(1e-4)
        embedding = (features * attention).sum(dim=(2, 3)) / attention.sum(
            dim=(2, 3)
        )
        logits = self.classifier(embedding)
        return logits, mask_logits, embedding


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    denominator = probabilities.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1 - (2 * intersection + 1) / (denominator + 1)).mean()


@torch.no_grad()
def localization_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    predictions = torch.sigmoid(logits) >= 0.5
    truth = targets >= 0.5
    intersection = (predictions & truth).sum(dim=(1, 2, 3)).float()
    union = (predictions | truth).sum(dim=(1, 2, 3)).float()
    dice_denominator = predictions.sum(dim=(1, 2, 3)) + truth.sum(dim=(1, 2, 3))
    return {
        "dice_sum": float(((2 * intersection + 1) / (dice_denominator + 1)).sum()),
        "iou_sum": float(((intersection + 1) / (union + 1)).sum()),
        "n": int(len(logits)),
    }
