"""Baselines the OBF must beat: short-time energy and a plain threshold."""

from __future__ import annotations

import numpy as np

from .obf import _detrend, _pick_peaks, chi2_threshold

__all__ = ["energy_detect"]


def energy_detect(
    signal: np.ndarray,
    fs: float,
    *,
    window_s: float = 8.0,
    pfa: float = 1e-3,
    step_fraction: float = 0.25,
    min_separation_s: float = 5.0,
    valid: np.ndarray | None = None,
) -> dict:
    """Sliding-window energy detector - the classical non-coherent baseline.

    The statistic is ``sum(x^2)/sigma^2``; it integrates the same samples as the OBF
    but knows nothing about the shape of a dipole anomaly, which is exactly the
    processing gain the OBF provides.
    """
    x = np.asarray(signal, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, channels = x.shape
    window = int(np.clip(round(window_s * fs), 16, n))
    step = max(1, int(round(window * step_fraction)))
    if window + step >= n:
        window = max(16, int(n // 2))

    # The energy statistic is sum(x^2)/sigma^2 ~ chi2(n*C) under white noise, so the
    # exact quantile is the right threshold - reusing the OBF's Monte-Carlo threshold
    # here would be an order of magnitude too low.
    threshold = chi2_threshold(pfa, window * channels)

    score = np.zeros(n)
    counts = np.zeros(n)
    t_axis = np.arange(n) / fs

    # A *global* noise variance, exactly as the OBF does.  Estimating it inside each
    # window makes the detector blind: the target then inflates its own normalisation
    # and the statistic stays at n samples regardless of how strong the target is.
    blocks: list[tuple[int, np.ndarray]] = []
    variances: list[float] = []
    for start in range(0, n - window + 1, step):
        if valid is not None and not np.all(valid[start : start + window]):
            continue
        block = _detrend(x[start : start + window])
        blocks.append((start, block))
        variances.append(float(np.mean(np.var(block, axis=0))))
    sigma2 = float(np.median(variances)) if variances else 1.0
    if not np.isfinite(sigma2) or sigma2 <= 0.0:
        sigma2 = 1e-30

    for start, block in blocks:
        value = float(np.sum(block**2) / sigma2)
        score[start : start + window] += value
        counts[start : start + window] += 1.0
    counts[counts == 0] = 1.0
    score /= counts
    if valid is not None:
        score = np.where(valid, score, 0.0)

    detections = _pick_peaks(score, threshold, t_axis, np.zeros(n), min_separation_s)
    return {
        "detections": detections,
        "score": score,
        "threshold": float(threshold),
        "window_samples": window,
        "window_s": window / fs,
        "channels": channels,
    }

