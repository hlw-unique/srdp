"""Training loop for the time-frequency attention ResNet.

Typical GPU-machine use::

    python scripts/train_ml_tf.py train --dataset artifacts/ml_tf/dataset \
        --out artifacts/ml_tf/resnet18_cbam.pt --device cuda --epochs 40

The loop is device agnostic.  On a 4 GB card use ``--batch 64`` at 128x128; if memory is
tight, ``--batch 32``.  Validation monitors AUC rather than accuracy because the labels
are soft target-mass values, not hard 0/1 classes.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.utils.data import DataLoader

from .dataset import TFDataset, load_manifest, SPLIT_CODES
from .model import build_model, count_parameters

__all__ = ["TrainConfig", "train", "evaluate_windows", "auc_score"]


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    offset_weight: float = 0.2
    patience: int = 8
    num_workers: int = 0
    device: str = "auto"
    amp: bool = True
    seed: int = 7
    arch: str = "resnet18_cbam"
    pretrained: bool = False
    auto_pos_weight: bool = True
    monitor: str = "val_auc"


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC for hard labels derived from the soft target mass."""
    y = np.asarray(labels, dtype=float) >= 0.5
    s = np.asarray(scores, dtype=float)
    if y.size == 0 or y.all() or not y.any():
        return float("nan")
    ranks = rankdata(s)
    n_pos = float(y.sum())
    n_neg = float(y.size - n_pos)
    return float((ranks[y].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _make_loader(dataset, config: TrainConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=config.num_workers > 0,
    )


def _run_epoch(model, loader, device, bce, smooth_l1, config, optimiser=None, scaler=None):
    training = optimiser is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    labels: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    offsets_true: list[np.ndarray] = []
    offsets_pred: list[np.ndarray] = []

    use_amp = bool(config.amp and device.type == "cuda")
    context = torch.amp.autocast(device_type=device.type, enabled=use_amp)

    for x, y, offset in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        offset = offset.to(device, non_blocking=True)
        if training:
            optimiser.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), context:
            logits, offset_pred = model(x)
            loss = bce(logits, y)
            positive = y > 0.05
            if bool(positive.any()):
                loss = loss + config.offset_weight * smooth_l1(
                    offset_pred[positive], offset[positive]
                )
        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimiser)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimiser.step()

        batch = int(y.numel())
        total_loss += float(loss.item()) * batch
        total += batch
        with torch.no_grad():
            probs.append(torch.sigmoid(logits).detach().float().cpu().numpy())
            labels.append(y.detach().float().cpu().numpy())
            mask = positive.detach()
            if bool(mask.any()):
                offsets_true.append(offset[mask].detach().float().cpu().numpy())
                offsets_pred.append(offset_pred[mask].detach().float().cpu().numpy())

    y_all = np.concatenate(labels) if labels else np.zeros(0)
    p_all = np.concatenate(probs) if probs else np.zeros(0)
    metrics = {
        "loss": total_loss / max(total, 1),
        "auc": auc_score(y_all, p_all),
        "accuracy": float(np.mean((p_all >= 0.5) == (y_all >= 0.5))) if y_all.size else float("nan"),
    }
    if offsets_true:
        errors = np.abs(np.concatenate(offsets_pred) - np.concatenate(offsets_true))
        metrics["offset_mae_tau"] = float(np.mean(errors))
    else:
        metrics["offset_mae_tau"] = float("nan")
    return metrics


def train(
    dataset_dir: str | Path,
    out_path: str | Path = "artifacts/ml_tf/resnet18_cbam.pt",
    config: TrainConfig | None = None,
    *,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict:
    config = config or TrainConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = _device(config.device)
    directory = Path(dataset_dir)
    manifest = load_manifest(directory)

    train_set = TFDataset(directory, "train")
    val_set = TFDataset(directory, "val")
    if len(train_set) == 0 or len(val_set) == 0:
        raise RuntimeError("dataset must contain non-empty train and val splits")
    train_loader = _make_loader(train_set, config, shuffle=True)
    val_loader = _make_loader(val_set, config, shuffle=False)

    model = build_model(
        arch=config.arch,
        in_channels=1,
        pretrained=config.pretrained,
    ).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(config.epochs, 1))

    y_train = np.asarray(train_set.labels["y"], dtype=np.float64)[train_set.index]
    pos_weight = None
    if config.auto_pos_weight:
        mean_y = float(np.mean(y_train)) if y_train.size else 0.5
        mean_y = min(max(mean_y, 1e-4), 0.9999)
        weight = (1.0 - mean_y) / mean_y
        pos_weight = torch.tensor([min(max(weight, 1.0), 20.0)], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    smooth_l1 = nn.SmoothL1Loss()

    use_amp = bool(config.amp and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)  # type: ignore[attr-defined]

    best_score = -math.inf
    best_epoch = 0
    best_metrics: dict = {}
    history: list[dict] = []
    stale = 0

    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_epoch(
            model, train_loader, device, bce, smooth_l1, config,
            optimiser=optimiser, scaler=scaler,
        )
        val_metrics = _run_epoch(model, val_loader, device, bce, smooth_l1, config)
        scheduler.step()

        record = {
            "epoch": epoch,
            "lr": float(optimiser.param_groups[0]["lr"]),
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)

        monitor = val_metrics.get("auc", float("nan"))
        if not np.isfinite(monitor):
            monitor = -val_metrics["loss"]
        if monitor > best_score + 1e-6:
            best_score = float(monitor)
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            stale = 0
            checkpoint = {
                "state_dict": model.state_dict(),
                "arch": model.arch,
                "in_channels": int(model.in_channels),
                "preprocess": manifest["preprocess"],
                "image_mean": float(train_set.image_mean),
                "image_std": float(train_set.image_std),
                "hot_n_sigma": float(manifest["config"].get("n_hot_sigma", 4.0)),
                "label_definition": manifest.get("label_definition"),
                "train_config": asdict(config),
                "dataset": {
                    "windows": manifest.get("windows"),
                    "counts": manifest.get("counts"),
                    "preprocess": manifest.get("preprocess"),
                },
                "epoch": epoch,
                "metrics": best_metrics,
                "parameters": count_parameters(model),
            }
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, out)
        else:
            stale += 1

        if progress is not None:
            progress(
                f"epoch {epoch} loss {record['train_loss']:.4f} "
                f"val_auc {record['val_auc']:.3f}",
                epoch,
                config.epochs,
            )
        if stale >= config.patience:
            if progress is not None:
                progress(f"early stop at epoch {epoch}", epoch, config.epochs)
            break

    return {
        "model_path": str(out_path),
        "device": str(device),
        "parameters": count_parameters(model),
        "train_windows": len(train_set),
        "val_windows": len(val_set),
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
    }


def evaluate_windows(
    model_path: str | Path,
    dataset_dir: str | Path,
    split: str = "test",
    *,
    device: str = "auto",
    max_items: int | None = None,
) -> dict:
    """Window-level metrics on a cached split (secondary to record-level Pd)."""
    from .infer import load_model

    detector = load_model(model_path, device=device)
    dataset = TFDataset(dataset_dir, split, max_items=max_items)
    if len(dataset) == 0:
        return {"windows": 0}
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    labels: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    offsets_true: list[np.ndarray] = []
    offsets_pred: list[np.ndarray] = []
    for x, y, offset in loader:
        logits, offset_pred = detector.predict(x)
        probs.append(torch.sigmoid(logits).numpy())
        labels.append(y.numpy())
        positive = y > 0.05
        if bool(positive.any()):
            offsets_true.append(offset[positive].numpy())
            offsets_pred.append(offset_pred[positive].numpy())
    y_all = np.concatenate(labels)
    p_all = np.concatenate(probs)
    result = {
        "windows": int(y_all.size),
        "auc": auc_score(y_all, p_all),
        "accuracy": float(np.mean((p_all >= 0.5) == (y_all >= 0.5))),
        "positive_rate": float(np.mean(y_all >= 0.5)),
    }
    if offsets_true:
        result["offset_mae_tau"] = float(
            np.mean(np.abs(np.concatenate(offsets_pred) - np.concatenate(offsets_true)))
        )
    return result
