"""Training loop for the small CNN.

    python scripts/train_ml.py --scenes 40 --epochs 30

Everything is device-agnostic: the same code runs on the local CPU and on the remote
GTX 1650.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from ...core.config import SceneConfig
from .dataset import MadWindowDataset, build_windows
from .model import MadCNN, count_parameters

__all__ = ["TrainConfig", "train"]


@dataclass
class TrainConfig:
    n_scenes: int = 40
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 2e-3
    window: int = 512
    positives_per_scene: int = 10
    negatives_per_scene: int = 10
    val_fraction: float = 0.2
    offset_weight: float = 0.2
    seed: int = 7
    device: str = "auto"


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(
    scene_cfg: SceneConfig | None = None,
    config: TrainConfig | None = None,
    out_path: str | Path = "artifacts/cnn_mad.pt",
    progress=None,
) -> dict:
    scene_cfg = scene_cfg or SceneConfig()
    config = config or TrainConfig()
    device = _device(config.device)

    specs = build_windows(
        scene_cfg,
        n_scenes=config.n_scenes,
        window=config.window,
        positives_per_scene=config.positives_per_scene,
        negatives_per_scene=config.negatives_per_scene,
        seed=config.seed,
        progress=(lambda i, n: progress(f"scene {i}/{n}", i, n)) if progress else None,
    )
    if not specs:
        raise RuntimeError("no training windows were generated")

    dataset = MadWindowDataset(specs)
    n_val = max(1, int(len(dataset) * config.val_fraction))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(config.seed)
    )
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False)

    model = MadCNN().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)
    bce = nn.BCEWithLogitsLoss()
    smooth_l1 = nn.SmoothL1Loss()

    history: list[dict] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        for x, y, offset in train_loader:
            x, y, offset = x.to(device), y.to(device), offset.to(device)
            optimiser.zero_grad()
            logits, offset_pred = model(x)
            loss = bce(logits, y) + config.offset_weight * smooth_l1(offset_pred, offset)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            running += float(loss.item()) * len(y)
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                correct += int(((logits > 0).float() == y).sum().item())
                total += int(y.numel())
        record = {
            "epoch": epoch,
            "train_loss": running / max(len(train_set), 1),
            "val_accuracy": correct / max(total, 1),
        }
        history.append(record)
        if progress is not None:
            progress(f"epoch {epoch} loss {record['train_loss']:.4f} acc {record['val_accuracy']:.3f}", epoch, config.epochs)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "window": config.window,
            "parameters": count_parameters(model),
        },
        out,
    )
    return {
        "model_path": str(out),
        "parameters": count_parameters(model),
        "device": str(device),
        "windows": len(dataset),
        "history": history,
    }
