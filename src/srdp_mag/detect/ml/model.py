"""A deliberately small 1-D CNN for magnetic anomaly detection.

Parameter budget (~35 k) is chosen so that training fits on a GTX 1650 with 4 GB and
also runs on the CPU-only local machine in a few minutes.

Two heads share the encoder: a classification logit (target present / absent) and a
regression of the closest-approach offset in units of tau, which gives the detector a
localisation output for free.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["MadCNN", "count_parameters"]


class _Block(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2)
        self.norm = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.norm(self.conv(x))))


class MadCNN(nn.Module):
    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.encoder = nn.Sequential(
            _Block(in_channels, 16, 7),
            _Block(16, 32, 7),
            _Block(32, 64, 5),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.head_cls = nn.Linear(32, 1)
        self.head_offset = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(self.pool(self.encoder(x)))
        return self.head_cls(features).squeeze(-1), self.head_offset(features).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
