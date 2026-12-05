"""Sliding-window inference with the trained CNN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..obf import Detection
from .model import MadCNN

__all__ = ["load_model", "ml_detect"]


def load_model(path: str | Path, device: str = "cpu") -> tuple[MadCNN, int]:
    checkpoint = torch.load(Path(path), map_location=device)
    window = int(checkpoint.get("window", 512))
    model = MadCNN().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, window


def ml_detect(
    signal: np.ndarray,
    sample_rate_hz: float,
    model_path: str | Path = "artifacts/cnn_mad.pt",
    *,
    threshold: float = 0.5,
    step_fraction: float = 0.25,
    min_separation_s: float = 5.0,
    batch: int = 64,
) -> list[Detection]:
    """Score every window and return thresholded detections.

    Scores are sigmoid probabilities of "a target is centred in this window".
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, window = load_model(model_path, device)
    x = np.asarray(signal, dtype=float)
    n = len(x)
    if n < window:
        return []

    step = max(1, int(round(window * step_fraction)))
    starts = list(range(0, n - window + 1, step))
    if not starts:
        return []

    chunks = np.stack([x[s : s + window] for s in starts]).astype(np.float32)
    scale = chunks.std(axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    chunks = (chunks / scale)[:, None, :]

    scores = np.empty(len(starts))
    with torch.no_grad():
        for start in range(0, len(starts), batch):
            block = torch.from_numpy(chunks[start : start + batch]).to(device)
            logits, _ = model(block)
            scores[start : start + batch] = torch.sigmoid(logits).cpu().numpy()

    centres = np.array([s + window // 2 for s in starts])
    t_axis = np.arange(n) / sample_rate_hz
    score_curve = np.zeros(n)
    for value, centre in zip(scores, centres):
        score_curve[centre] = max(score_curve[centre], float(value))

    detections: list[Detection] = []
    above = np.flatnonzero(scores > threshold)
    for index in above:
        centre = centres[index]
        if any(abs(centre - d.index) < min_separation_s * sample_rate_hz for d in detections):
            continue
        detections.append(
            Detection(
                index=int(centre),
                time_s=float(t_axis[centre]),
                score=float(scores[index]),
                threshold=float(threshold),
                tau_s=0.0,
            )
        )
    return detections
