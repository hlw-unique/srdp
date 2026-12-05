"""Orthonormal-basis-function (OBF) matched filter.

Theory
------
For a dipole passed at constant velocity along a straight, level track the total-field
anomaly is *exactly*

    dT(u) = (a0 + a1 u + a2 u^2) / (1 + u^2)^(5/2),     u = (t - t_cpa) / tau

with ``tau = R_cpa / v``.  So the signal lives in the three-dimensional subspace
spanned by the Anderson functions ``g0, g1, g2`` (basis functions ``1, u, u^2`` times
the envelope).  After Gram-Schmidt we have an orthonormal basis ``P`` and the
generalised likelihood ratio test under white noise is

    lambda = ||P x||^2 / sigma^2  ~  chi2_3 under H0.

``tau`` is unknown (it depends on the miss distance and the depth), so the detector
runs a bank of scales; the maximum over the bank is calibrated by Monte Carlo, which
makes it a constant-false-alarm-rate test.

Nothing here uses a sinusoidal carrier: that is a common misreading of the OBF method.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.stats import chi2

__all__ = [
    "anderson_basis",
    "obf_statistic",
    "obf_detect",
    "calibrate_threshold",
    "Detection",
]


@dataclass
class Detection:
    index: int
    time_s: float
    score: float
    threshold: float
    tau_s: float

    def as_dict(self) -> dict:
        return {
            "index": int(self.index),
            "time_s": float(self.time_s),
            "score": float(self.score),
            "threshold": float(self.threshold),
            "tau_s": float(self.tau_s),
        }


def anderson_basis(t: np.ndarray, tau: float, centre: float) -> np.ndarray:
    """Orthonormal ``(N, 3)`` basis on the sampled times ``t``."""
    u = (np.asarray(t, dtype=float) - centre) / float(tau)
    envelope = (1.0 + u**2) ** -2.5
    raw = np.column_stack([envelope, u * envelope, u * u * envelope])
    q, _ = np.linalg.qr(raw)
    return q


def obf_statistic(
    window: np.ndarray, tau: float, fs: float, n_channels: int = 1
) -> float:
    """``lambda = ||P x||^2 / sigma^2`` for one window and one scale."""
    x = np.asarray(window, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    t = np.arange(n) / fs
    centre = t[n // 2]
    basis = anderson_basis(t, tau, centre)

    sigma2 = _robust_variance(x, fs)
    projection = basis.T @ x
    return float(np.sum(projection**2) / max(sigma2, 1e-30))


def _robust_variance(x: np.ndarray, fs: float = 1.0) -> float:
    """Noise variance of a (already detrended) window, with iterative clipping.

    The first-difference/MAD estimator that is often used for this is *wrong* for
    smooth coloured noise: a sinusoid or a manoeuvre transient has tiny first
    differences but large amplitude, so MAD underestimates sigma by orders of
    magnitude and every window looks like a detection.  Clipped variance measures the
    actual noise power and stays robust when a strong target occupies the window.
    """
    data = np.asarray(x, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    variance = np.var(data, axis=0)
    for _ in range(3):
        sigma = float(np.sqrt(np.mean(variance))) or 1e-30
        mask = np.abs(data) <= 4.0 * sigma
        counts = np.maximum(mask.sum(axis=0), 1)
        variance = np.sum((data * mask) ** 2, axis=0) / counts
    value = float(np.mean(variance))
    if not np.isfinite(value) or value <= 0.0:
        value = float(np.var(data)) or 1e-30
    return value


@lru_cache(maxsize=64)
def _calibrate_cached(
    n_samples: int,
    fs_rounded: float,
    tau_bank: tuple[float, ...],
    pfa: float,
    n_channels: int,
    n_mc: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    values = np.empty(n_mc)
    for i in range(n_mc):
        x = rng.standard_normal((n_samples, n_channels))
        values[i] = max(obf_statistic(x, tau, fs_rounded, n_channels) for tau in tau_bank)
    return float(np.quantile(values, 1.0 - pfa))


def calibrate_threshold(
    n_samples: int,
    fs: float,
    tau_bank: list[float],
    pfa: float = 1e-3,
    n_channels: int = 1,
    n_mc: int = 400,
    seed: int = 12345,
) -> float:
    """Monte-Carlo threshold for the *maximum over the scale bank*.

    With a single scale the exact ``chi2_3`` (or ``chi2_9`` for three channels)
    quantile would do; the bank breaks that, so the null distribution is simulated
    once per (window length, bank, channel count) and cached.
    """
    return _calibrate_cached(
        int(n_samples),
        float(fs),
        tuple(float(x) for x in tau_bank),
        float(pfa),
        int(n_channels),
        int(n_mc),
        int(seed),
    )


def obf_detect(
    signal: np.ndarray,
    fs: float,
    tau_bank_s: list[float],
    *,
    window_sigma: float = 4.0,
    pfa: float = 1e-3,
    step_fraction: float = 0.25,
    threshold: float | None = None,
    min_separation_s: float = 5.0,
    detrend: bool = True,
    valid: np.ndarray | None = None,
    threshold_mode: str = "mc",
) -> dict:
    """Scan the record with the OBF matched filter.

    Parameters
    ----------
    signal : (N,) or (N, C)
        Detector input; ``C`` channels are projected independently and their energies
        summed (a chi-square with ``3C`` degrees of freedom).
    tau_bank_s : list of float
        Scales to test, in seconds.

    Returns
    -------
    dict with ``detections``, ``score`` (per sample, the maximum over the window that
    covers that sample), ``threshold`` and the window geometry.
    """
    x = np.asarray(signal, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, channels = x.shape
    if not tau_bank_s:
        raise ValueError("tau_bank_s must not be empty")

    nominal = float(np.median(tau_bank_s))
    window = int(round(2.0 * window_sigma * nominal * fs))
    window = int(np.clip(window, 16, n))
    if window < 8:
        raise ValueError("record too short for an OBF window")
    # The basis is built around the window centre, so the window must be centred on
    # the anomaly: a misalignment of one tau loses about a third of the signal energy.
    # Stepping by a quarter of tau keeps the centring error below ~3 % of the energy.
    step = max(1, int(round(step_fraction * nominal * fs)))

    score = np.zeros(n)
    counts = np.zeros(n)
    best_tau = np.zeros(n)
    centre_of = np.zeros(n, dtype=int)
    t_axis = np.arange(n) / fs

    # A single global noise variance is used for every window.  Estimating it window
    # by window makes a very smooth stretch (e.g. the calibration leg) look like a
    # detection because the ratio ||Px||^2/sigma^2 explodes when sigma is tiny.
    blocks: list[tuple[int, np.ndarray]] = []
    variances: list[float] = []
    for start in range(0, n - window + 1, step):
        if valid is not None and not np.all(valid[start : start + window]):
            # A window that straddles the calibration/measurement boundary sees the
            # manoeuvre transient and the fit's edge effect; it is not a valid test.
            continue
        block = x[start : start + window]
        if detrend:
            block = _detrend(block)
        blocks.append((start, block))
        variances.append(_robust_variance(block, fs))
    if not variances:
        variances = [_robust_variance(block, fs) for _, block in blocks]
    sigma2 = float(np.median(variances)) if variances else 1.0
    if not np.isfinite(sigma2) or sigma2 <= 0.0:
        sigma2 = 1e-30

    local_t = np.arange(window) / fs
    window_stats: list[float] = []
    for start, block in blocks:
        best = -np.inf
        best_scale = nominal
        for tau in tau_bank_s:
            basis = anderson_basis(local_t, tau, local_t[window // 2])
            value = float(np.sum((basis.T @ block) ** 2) / sigma2)
            if value > best:
                best, best_scale = value, tau
        stop = start + window
        # keep the strongest test that covers each sample instead of averaging, so a
        # short anomaly is not diluted by neighbouring windows
        better = best > score[start:stop]
        score[start:stop] = np.where(better, best, score[start:stop])
        best_tau[start:stop] = np.where(better, best_scale, best_tau[start:stop])
        # remember *which* window centre produced the score: that centre, not the
        # first sample of the resulting plateau, is the estimated anomaly position
        centre_of[start:stop] = np.where(better, start + window // 2, centre_of[start:stop])
        window_stats.append(best)

    if valid is not None:
        score = np.where(valid, score, 0.0)

    if threshold is None:
        if threshold_mode == "data" and len(window_stats) >= 8:
            # Cell-averaging CFAR on the observed record: the residual after
            # compensation is *coloured*, so a white-noise threshold would false-alarm
            # constantly.  Setting the threshold at the (1 - 1/M) order statistic gives
            # roughly one false alarm per record regardless of the noise colour.
            stats = np.sort(np.asarray(window_stats))
            m = len(stats)
            index = max(0, int(np.floor(m - m * max(pfa, 1.0 / m))) - 1)
            threshold = float(stats[min(index, m - 1)])
        else:
            threshold = calibrate_threshold(
                window, fs, tau_bank_s, pfa=pfa, n_channels=channels, n_mc=400
            )

    detections = _pick_peaks(score, threshold, t_axis, best_tau, min_separation_s, centre_of)
    return {
        "detections": detections,
        "score": score,
        "threshold": float(threshold),
        "window_samples": window,
        "window_s": window / fs,
        "tau_bank_s": list(tau_bank_s),
        "pfa": pfa,
        "channels": channels,
    }


def _detrend(block: np.ndarray) -> np.ndarray:
    n = block.shape[0]
    t = np.arange(n, dtype=float)
    design = np.column_stack([np.ones(n), t])
    coeffs, *_ = np.linalg.lstsq(design, block, rcond=None)
    return block - design @ coeffs


def _window_statistic(block: np.ndarray, local_t: np.ndarray, tau: float) -> float:
    centre = local_t[len(local_t) // 2]
    basis = anderson_basis(local_t, tau, centre)
    sigma2 = _robust_variance(block, 1.0)
    projection = basis.T @ block
    return float(np.sum(projection**2) / max(sigma2, 1e-30))


def _pick_peaks(
    score: np.ndarray,
    threshold: float,
    t_axis: np.ndarray,
    tau: np.ndarray,
    min_separation_s: float,
    centre_of: np.ndarray | None = None,
) -> list[Detection]:
    """One detection per contiguous run above the threshold.

    Working on runs (rather than on strict local maxima) matters because the score is
    a max over overlapping windows: a single strong window produces a flat plateau,
    and every sample of that plateau would otherwise count as a "peak".
    """
    above = np.asarray(score) > threshold
    if not np.any(above):
        return []
    padded = np.concatenate([[False], above, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    runs = list(zip(edges[0::2], edges[1::2]))

    candidates: list[Detection] = []
    for start, stop in runs:
        index = int(start + int(np.argmax(score[start:stop])))
        score_value = float(score[index])
        if centre_of is not None and centre_of[index] > 0:
            # report the centre of the winning window, not the start of the plateau
            index = int(centre_of[index])
        candidates.append(
            Detection(
                index=index,
                time_s=float(t_axis[index]),
                score=score_value,
                threshold=float(threshold),
                tau_s=float(tau[index]),
            )
        )

    candidates.sort(key=lambda d: -d.score)
    kept: list[Detection] = []
    for candidate in candidates:
        if any(abs(candidate.time_s - other.time_s) < min_separation_s for other in kept):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda d: d.index)


def chi2_threshold(pfa: float, dof: int) -> float:
    """Exact single-scale threshold (used in documentation and sanity checks)."""
    return float(chi2.ppf(1.0 - pfa, dof))
