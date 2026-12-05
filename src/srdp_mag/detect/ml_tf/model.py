"""ResNet18 + CBAM for time-frequency magnetic-anomaly images.

The architecture follows the plan agreed for this project: a torchvision ResNet18 with
a one-channel stem and a CBAM block after **every** residual block.  Two heads share the
encoder: a soft classification logit (target mass in the window) and a regression of the
closest-approach offset in units of tau.

The model is small enough for a 4 GB GTX 1650 / RTX 4060 at 128x128, and the checkpoint
stores the preprocessing metadata so inference cannot silently use a different STFT.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

try:  # torchvision is an optional dependency of the base package
    from torchvision.models import ResNet18_Weights, resnet18
except Exception:  # pragma: no cover - only hit when torchvision is absent
    ResNet18_Weights = None  # type: ignore[assignment]
    resnet18 = None  # type: ignore[assignment]

__all__ = ["CBAM", "CBAMResNet", "build_model", "count_parameters"]


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        avg = self.mlp(self.avg_pool(x).view(batch, channels))
        peak = self.mlp(self.max_pool(x).view(batch, channels))
        weight = self.sigmoid(avg + peak).view(batch, channels, 1, 1)
        return x * weight


class SpatialAttention(nn.Module):
    def __init__(self, kernel: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        peak = torch.max(x, dim=1, keepdim=True).values
        weight = self.sigmoid(self.conv(torch.cat([avg, peak], dim=1)))
        return x * weight


class CBAM(nn.Module):
    """Convolutional block attention module (channel then spatial)."""

    def __init__(self, channels: int, reduction: int = 16, kernel: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class CBAMResNet(nn.Module):
    def __init__(
        self,
        *,
        arch: str = "resnet18",
        in_channels: int = 1,
        pretrained: bool = False,
        num_classes: int = 1,
    ):
        super().__init__()
        if resnet18 is None:
            raise ImportError("torchvision is required for the ml_tf detector")
        if arch not in ("resnet18", "resnet18_cbam"):
            raise ValueError(f"unsupported arch {arch!r}")
        weights = ResNet18_Weights.DEFAULT if pretrained and ResNet18_Weights else None
        backbone = resnet18(weights=weights)
        backbone.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        if arch == "resnet18_cbam":
            for name in ("layer1", "layer2", "layer3", "layer4"):
                layer = getattr(backbone, name)
                wrapped = nn.Sequential(
                    *[
                        nn.Sequential(block, CBAM(block.conv2.out_channels))
                        for block in layer
                    ]
                )
                setattr(backbone, name, wrapped)

        feature_dim = int(backbone.fc.in_features)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(0.1)
        self.head_cls = nn.Linear(feature_dim, num_classes)
        self.head_offset = nn.Linear(feature_dim, 1)
        self.arch = arch
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.dropout(self.backbone(x))
        logits = self.head_cls(features).squeeze(-1)
        offset = self.head_offset(features).squeeze(-1)
        return logits, offset


def build_model(
    arch: str = "resnet18_cbam",
    in_channels: int = 1,
    pretrained: bool = False,
) -> CBAMResNet:
    return CBAMResNet(
        arch=arch, in_channels=in_channels, pretrained=pretrained, num_classes=1
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_metadata(model: CBAMResNet) -> dict[str, Any]:
    return {
        "arch": model.arch,
        "in_channels": int(model.in_channels),
        "parameters": count_parameters(model),
    }
