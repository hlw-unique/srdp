"""Geomagnetic daily variation (Sq) and its correction.

A quiet-day variation is well represented by one or two Gaussian bumps on top of a
slow drift; this is the model used by 郭云飞等《高斯函数拟合的地磁日变规律分析及改正》。
The reference station record is synthesised with instrument noise, and the correction
must recover the clean curve to well below the target signal amplitude.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from ..core.config import DiurnalConfig
from ..core.rng import stream

__all__ = ["gaussian_diurnal_nt", "synthesize_diurnal", "DiurnalFit", "fit_diurnal"]


def gaussian_diurnal_nt(hours: np.ndarray, cfg: DiurnalConfig) -> np.ndarray:
    """Noise-free daily variation [nT]."""
    h = np.asarray(hours, dtype=float)

    def bump(amplitude: float, centre: float, width: float) -> np.ndarray:
        return amplitude * np.exp(-0.5 * ((h - centre) / width) ** 2)

    return (
        bump(cfg.amplitude_nt, cfg.peak_time_h, cfg.width_h)
        + bump(cfg.secondary_amplitude_nt, cfg.secondary_peak_time_h, cfg.secondary_width_h)
        + cfg.trend_nt_per_h * (h - h.mean())
    )


def synthesize_diurnal(
    cfg: DiurnalConfig, t_seconds: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(station_record_nt, truth_nt)`` along the flight.

    The station record is what a ground observatory near the survey area would
    deliver: the clean variation plus its own instrument noise.  The truth is what
    the correction should recover.
    """
    hours = cfg.start_local_time_h + np.asarray(t_seconds, dtype=float) / 3600.0
    truth = gaussian_diurnal_nt(hours, cfg)
    if not cfg.enabled:
        return np.zeros_like(truth), np.zeros_like(truth)
    # A diurnal correction is always *relative*: the constant part of the daily
    # variation is indistinguishable from an error in the reference field F0 and is
    # absorbed into it.  Keep only the variation over the flight.
    truth = truth - truth[0]
    noise = stream(seed, "diurnal_station").normal(scale=cfg.station_noise_nt, size=truth.shape)
    return truth + noise, truth


@dataclass
class DiurnalFit:
    """Fitted daily variation model, evaluated in local hours."""

    model: str
    params: np.ndarray
    residual_rms_nt: float
    meta: dict = field(default_factory=dict)

    def predict(self, hours: np.ndarray) -> np.ndarray:
        h = np.asarray(hours, dtype=float)
        if self.model == "gaussian":
            return _gaussian_model(h, self.params)
        if self.model == "spline":
            return _spline_predict(h, self.params, self.meta)
        raise ValueError(f"unknown diurnal model {self.model!r}")


def _gaussian_model(h: np.ndarray, p: np.ndarray) -> np.ndarray:
    off, trend, a1, mu1, s1, a2, mu2, s2 = p
    return (
        off
        + trend * (h - h.mean())
        + a1 * np.exp(-0.5 * ((h - mu1) / s1) ** 2)
        + a2 * np.exp(-0.5 * ((h - mu2) / s2) ** 2)
    )


def _spline_predict(h: np.ndarray, p: np.ndarray, meta: dict) -> np.ndarray:
    from scipy.interpolate import UnivariateSpline

    spline = UnivariateSpline(meta["knots_h"], p, k=3, s=meta["smoothing"])
    return spline(h)


def fit_diurnal(hours: np.ndarray, record_nt: np.ndarray, model: str = "gaussian") -> DiurnalFit:
    """Fit the station record with the configured model."""
    h = np.asarray(hours, dtype=float)
    y = np.asarray(record_nt, dtype=float)
    if h.shape != y.shape:
        raise ValueError("hours and record must have the same shape")
    if model == "none":
        return DiurnalFit("gaussian", np.zeros(8), float(np.std(y)))
    if model == "spline":
        from scipy.interpolate import UnivariateSpline

        span = float(h.max() - h.min()) if h.size > 1 else 0.0
        smoothing = max(span * 0.02, 1e-6) * float(np.var(y)) * len(y)
        knots = np.linspace(float(h.min()), float(h.max()), 24)
        spline = UnivariateSpline(h, y, k=3, s=smoothing)
        resid = y - spline(h)
        return DiurnalFit(
            "spline",
            spline(h),
            float(np.sqrt(np.mean(resid**2))),
            {"knots_h": h.copy(), "smoothing": smoothing, "knot_grid": knots},
        )

    span_cut = len(y) // 2
    spread = float(np.std(y)) or 1.0
    p0 = np.array(
        [
            float(np.mean(y)),
            0.0,
            float(np.max(y) - np.median(y)),
            float(h[np.argmax(y)]) if np.any(y) else 12.0,
            2.5,
            0.0,
            float(h[span_cut]) if span_cut < h.size else 15.0,
            3.0,
        ]
    )
    lower = np.array([-np.inf, -np.inf, -5 * spread, h.min() - 6, 0.05,
                      -5 * spread, h.min() - 6, 0.05])
    upper = np.array([np.inf, np.inf, 5 * spread, h.max() + 6, 24.0,
                      5 * spread, h.max() + 6, 24.0])
    try:
        result = least_squares(
            lambda p: _gaussian_model(h, p) - y,
            x0=np.clip(p0, lower + 1e-9, upper - 1e-9),
            bounds=(lower, upper),
            loss="soft_l1",
            max_nfev=4000,
        )
        params, resid = result.x, result.fun
    except Exception:  # pragma: no cover - fall back to a smoothed curve
        params = p0
        resid = y - _gaussian_model(h, params)
    return DiurnalFit(
        "gaussian",
        params,
        float(np.sqrt(np.mean(resid**2))),
        {"amplitude_nt": float(params[2])},
    )
