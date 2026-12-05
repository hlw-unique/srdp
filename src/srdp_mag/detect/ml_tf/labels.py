"""Hot-value labels for the time-frequency detector.

The label is derived from the *true* target field, not from an ad-hoc distance kernel:

    p(t) = s(t)^2 / sum_{|t - t_cpa| <= n_hot * tau} s(t)^2

so ``p`` peaks at the closest approach, is (numerically) zero outside the hot region
and sums to one on the sampled grid.  A window label is the target mass it contains:

    y = sum_{t in window} p(t)

which is a soft presence probability in [0, 1].  Negative windows get ``y = 0``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "target_energy_pdf",
    "window_labels",
    "hot_value_curve",
    "LABEL_DEFINITION",
]

LABEL_DEFINITION = (
    "p(t)=s(t)^2/sum_{|t-t_cpa|<=n_hot*tau}s(t)^2, integral=1; "
    "window label y=sum_{t in window}p(t)"
)


def target_energy_pdf(
    t: np.ndarray,
    target: np.ndarray,
    t_cpa: float,
    tau: float,
    n_hot_sigma: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(p, hot_region_mask)`` for one scene.

    ``p`` sums to one over the hot region.  The mask is ``|t - t_cpa| <= n * tau``.
    If the target field is identically zero (a null scene) ``p`` is all zeros.
    """
    time = np.asarray(t, dtype=float)
    signal = np.asarray(target, dtype=float)
    if signal.shape != time.shape:
        raise ValueError("target and t must have the same shape")
    if tau <= 0:
        raise ValueError("tau must be positive")
    region = np.abs(time - float(t_cpa)) <= float(n_hot_sigma) * float(tau)
    energy = np.where(region, signal * signal, 0.0)
    total = float(np.sum(energy))
    if not np.isfinite(total) or total <= 0.0:
        return np.zeros_like(time, dtype=float), region
    return energy / total, region


def hot_value_curve(
    t: np.ndarray,
    target: np.ndarray,
    t_cpa: float,
    tau: float,
    n_hot_sigma: float = 4.0,
) -> np.ndarray:
    """Convenience wrapper returning only ``p(t)``."""
    return target_energy_pdf(t, target, t_cpa, tau, n_hot_sigma)[0]


def window_labels(
    p: np.ndarray,
    starts: np.ndarray,
    window: int,
) -> np.ndarray:
    """Sum ``p`` inside every window; result is clipped to [0, 1]."""
    values = np.empty(len(starts), dtype=float)
    for index, start in enumerate(np.asarray(starts, dtype=int)):
        values[index] = float(np.sum(p[start : start + int(window)]))
    return np.clip(values, 0.0, 1.0)
