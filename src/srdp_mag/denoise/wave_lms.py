"""Least-mean-squares adaptive suppression of wave-induced noise.

The reference is the sea-surface elevation at the aircraft footprint, which is what a
radio altimeter or a wave buoy could supply.  The magnetic noise at altitude is a
*linear, frequency-dependent* filter of that elevation, so a short FIR can only
suppress the part of the spectrum whose transfer function it can match - measuring how
much it manages is the point of the experiment.

Two reference modes are supported:

``surface``   physically available reference (default)
``clairvoyant`` the true wave field, i.e. an upper bound that no real system reaches
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["nlms", "apply_wave_lms"]


@dataclass
class LmsResult:
    cleaned: np.ndarray
    prediction: np.ndarray
    weights: np.ndarray
    suppression_db: float


def nlms(reference: np.ndarray, desired: np.ndarray, taps: int, mu: float) -> LmsResult:
    """Normalised LMS adaptive line canceller.

    ``prediction[n]`` estimates the component of ``desired`` that is linearly
    predictable from the last ``taps`` samples of ``reference``.
    """
    x = np.asarray(reference, dtype=float)
    d = np.asarray(desired, dtype=float)
    if x.shape != d.shape:
        raise ValueError("reference and desired must have the same shape")
    taps = int(max(taps, 1))
    if len(x) <= taps:
        raise ValueError("record shorter than the filter")

    scale = float(np.std(x)) or 1.0
    xn = x / scale
    weights = np.zeros(taps)
    prediction = np.zeros_like(d)
    for n in range(taps, len(d)):
        window = xn[n - taps + 1 : n + 1][::-1]
        y = float(weights @ window)
        prediction[n] = y
        error = d[n] - y
        norm = float(window @ window) + 1e-9
        weights += mu * error * window / norm

    cleaned = d - prediction
    p_before = float(np.sum(d[taps:] ** 2))
    p_after = float(np.sum(cleaned[taps:] ** 2))
    suppression = (
        float(10.0 * np.log10(p_before / p_after)) if p_after > 0 and p_before > 0 else 0.0
    )
    return LmsResult(cleaned=cleaned, prediction=prediction, weights=weights, suppression_db=suppression)


def apply_wave_lms(
    signal: np.ndarray,
    reference: np.ndarray,
    taps: int,
    mu: float,
) -> LmsResult:
    """Convenience wrapper with a usable error message."""
    return nlms(reference, signal, taps, mu)
