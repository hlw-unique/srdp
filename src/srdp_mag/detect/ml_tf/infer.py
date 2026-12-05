"""Sliding-window inference for the time-frequency detector.

The checkpoint is the source of truth for preprocessing.  A model trained with
``nfft=256, hop=8, band=0.02-0.6 Hz`` will refuse to run with a different transform
because the images would be meaningless to it.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..obf import Detection
from .model import build_model
from .tf import compute_tf, prepare_record

__all__ = ["MlTfDetector", "load_model", "ml_tf_detect"]

_CACHE: dict[tuple[str, float, str], "MlTfDetector"] = {}
_LOCK = threading.Lock()


def _resolve_device(name: str) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MlTfDetector:
    def __init__(self, checkpoint: dict[str, Any], device: torch.device):
        self.device = device
        self.preprocess: dict[str, Any] = dict(checkpoint["preprocess"])
        self.image_mean = float(checkpoint.get("image_mean", 0.0))
        self.image_std = float(checkpoint.get("image_std", 1.0)) or 1.0
        self.threshold_null = checkpoint.get("threshold_null")
        self.metrics = checkpoint.get("metrics", {})
        self.model = build_model(
            arch=checkpoint.get("arch", "resnet18_cbam"),
            in_channels=int(checkpoint.get("in_channels", 1)),
            pretrained=False,
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device).eval()

    @property
    def window(self) -> int:
        return int(self.preprocess.get("window", 512))

    def predict(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            logits, offset = self.model(batch.to(self.device))
        return logits.detach().float().cpu(), offset.detach().float().cpu()


def load_model(path: str | Path = "artifacts/ml_tf/resnet18_cbam.pt", device: str = "auto") -> MlTfDetector:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"time-frequency checkpoint not found: {resolved}. "
            "Run scripts/train_ml_tf.py on the GPU machine and copy the .pt file here."
        )
    key = (str(resolved), float(resolved.stat().st_mtime), device)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        checkpoint = torch.load(resolved, map_location="cpu", weights_only=False)
        detector = MlTfDetector(checkpoint, _resolve_device(device))
        _CACHE[key] = detector
        return detector


def _empty(signal_length: int, threshold: float, window: int, fs: float) -> dict:
    return {
        "detections": [],
        "score": np.zeros(signal_length),
        "threshold": float(threshold),
        "window_samples": int(window),
        "window_s": float(window / fs) if fs else 0.0,
        "tf_image": None,
    }


def _pick_peaks(
    score: np.ndarray,
    threshold: float,
    fs: float,
    tau_s: float,
    min_separation_s: float,
    centre_of: np.ndarray,
) -> list[Detection]:
    above = np.asarray(score) > float(threshold)
    if not np.any(above):
        return []
    padded = np.concatenate([[False], above, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    runs = list(zip(edges[0::2], edges[1::2]))
    candidates: list[Detection] = []
    for start, stop in runs:
        index = int(start + int(np.argmax(score[start:stop])))
        value = float(score[index])
        if centre_of[index] > 0:
            index = int(centre_of[index])
        candidates.append(
            Detection(
                index=index,
                time_s=float(index / fs),
                score=value,
                threshold=float(threshold),
                tau_s=float(tau_s),
            )
        )
    candidates.sort(key=lambda d: -d.score)
    kept: list[Detection] = []
    for candidate in candidates:
        if any(abs(candidate.time_s - other.time_s) < min_separation_s for other in kept):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda d: d.index)


def _tf_snapshot(
    image: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    window_start_s: float,
    score: float,
    max_side: int = 64,
) -> dict:
    stride_f = max(1, int(np.ceil(image.shape[0] / max_side)))
    stride_t = max(1, int(np.ceil(image.shape[1] / max_side)))
    small = image[::stride_f, ::stride_t]
    return {
        "values": [[float(v) for v in row] for row in small],
        "freq_hz": [float(v) for v in freqs[::stride_f]],
        "time_s": [float(window_start_s + v) for v in times[::stride_t]],
        "score": float(score),
    }


def ml_tf_detect(
    signal: np.ndarray,
    fs: float,
    tau_s: float,
    cfg: Any = None,
    *,
    valid: np.ndarray | None = None,
) -> dict:
    """Score every valid window and return OBF-compatible detections.

    ``cfg`` is a :class:`~srdp_mag.core.config.MlTfConfig` (or any object with the same
    attributes).  The checkpoint supplies the preprocessing; the config supplies the
    runtime choices (threshold, step, batch, device).
    """
    data = np.asarray(signal, dtype=float)
    if data.ndim > 1:
        data = data[:, 0]
    n = int(data.size)

    model_path = getattr(cfg, "model_path", "artifacts/ml_tf/resnet18_cbam.pt")
    device = getattr(cfg, "device", "auto")
    step_fraction = float(getattr(cfg, "step_fraction", 0.25))
    threshold = float(getattr(cfg, "threshold", 0.5))
    min_separation_s = float(getattr(cfg, "min_separation_s", 5.0))
    batch_size = int(getattr(cfg, "batch", 64))
    threshold_mode = str(getattr(cfg, "threshold_mode", "fixed"))

    detector = load_model(model_path, device=device)
    meta = detector.preprocess
    window = int(meta.get("window", 512))
    if threshold_mode == "null_calibrated" and detector.threshold_null is not None:
        threshold = float(detector.threshold_null)
    if n < window:
        return _empty(n, threshold, window, fs)

    filtered, record_sigma = prepare_record(data, fs, meta)
    step = max(1, int(round(step_fraction * max(tau_s, 1e-6) * fs)))
    starts = list(range(0, n - window + 1, step))
    if valid is not None:
        starts = [s for s in starts if bool(np.all(valid[s : s + window]))]
    if not starts:
        return _empty(n, threshold, window, fs)

    images = []
    for start in starts:
        tf = compute_tf(
            filtered[start : start + window], fs, meta, scale=record_sigma
        )
        images.append((tf.image - detector.image_mean) / detector.image_std)
    stack = torch.from_numpy(np.stack(images).astype(np.float32))[:, None, :, :]

    probs: list[np.ndarray] = []
    for offset in range(0, len(starts), batch_size):
        logits, _ = detector.predict(stack[offset : offset + batch_size])
        probs.append(torch.sigmoid(logits).numpy())
    scores = np.concatenate(probs) if probs else np.zeros(0)

    t_axis = np.arange(n) / fs
    score = np.zeros(n)
    centre_of = np.zeros(n, dtype=int)
    best_value = -np.inf
    best_start = 0
    for value, start in zip(scores, starts):
        stop = start + window
        better = value > score[start:stop]
        score[start:stop] = np.where(better, value, score[start:stop])
        centre_of[start:stop] = np.where(better, start + window // 2, centre_of[start:stop])
        if value > best_value:
            best_value, best_start = float(value), int(start)

    if valid is not None:
        score = np.where(valid, score, 0.0)

    detections = _pick_peaks(score, threshold, fs, tau_s, min_separation_s, centre_of)

    snapshot = None
    if best_value > -np.inf:
        tf = compute_tf(
            filtered[best_start : best_start + window], fs, meta, scale=record_sigma
        )
        snapshot = _tf_snapshot(
            tf.image, tf.freqs_hz, tf.times_s, best_start / fs, best_value
        )

    return {
        "detections": detections,
        "score": score,
        "threshold": float(threshold),
        "window_samples": window,
        "window_s": window / fs,
        "tf_image": snapshot,
        "window_scores": np.asarray(scores),
        "window_starts": np.asarray(starts),
    }
