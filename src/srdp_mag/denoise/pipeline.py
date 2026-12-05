"""Denoising pipeline: diurnal -> TL -> wave, or any order the config asks for.

Each stage is a small, independently testable function; the pipeline only sequences
them and keeps the diagnostic record that the report and the UI display.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.config import DenoiseConfig
from ..sim.scene import SceneResult
from .diurnal_correct import correct_diurnal
from .tl_compensate import fit_scalar_tl, fit_vector_tl
from .wave_lms import nlms

__all__ = ["DenoiseResult", "run_denoise"]


@dataclass
class DenoiseResult:
    dt_raw_nt: np.ndarray
    dt_clean_nt: np.ndarray
    target_nt: np.ndarray
    b_clean_body: np.ndarray | None = None
    stages: list[dict] = field(default_factory=list)
    snr_raw_db: float = float("nan")
    snr_eff_db: float = float("nan")
    window: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def _snr_db(signal: np.ndarray, noise: np.ndarray, mask: np.ndarray) -> float:
    ps = float(np.sum(signal[mask] ** 2))
    pn = float(np.sum(noise[mask] ** 2))
    if ps <= 0 or pn <= 0:
        return float("nan")
    return float(10.0 * np.log10(ps / pn))


def run_denoise(scene: SceneResult, cfg: DenoiseConfig, n_sigma: float = 4.0) -> DenoiseResult:
    """Apply the configured stages and report per-stage improvement."""
    b0_hat_body = scene.b_earth_body.mean(axis=0)
    b0_hat_body = b0_hat_body / np.linalg.norm(b0_hat_body)
    f0_nt = float(np.linalg.norm(scene.b0_enu) * 1e9)

    b = np.asarray(scene.b_measured_body, dtype=float)
    dt_raw = np.linalg.norm(b, axis=1) - f0_nt * 1e-9
    target_nt = scene.dt["target"] * 1e9
    mask = np.abs(scene.t - scene.trajectory.t_cpa) <= n_sigma * scene.trajectory.tau

    stages: list[dict] = []
    dt_s = float(scene.t[1] - scene.t[0])

    for stage in cfg.order:
        if stage == "diurnal" and cfg.diurnal_enabled:
            result = correct_diurnal(
                b,
                scene.diurnal_station_nt,
                scene.t,
                scene.cfg.diurnal,
                b0_hat_body,
                model=cfg.diurnal_model,
            )
            b_before = b
            b = result.field
            stages.append(
                {
                    "stage": "diurnal",
                    "model": cfg.diurnal_model,
                    "amplitude_nt": float(np.ptp(result.correction_nt)),
                    "residual_rms_nt": result.fit.residual_rms_nt,
                    "applied_nt_rms": float(
                        np.sqrt(np.mean((np.linalg.norm(b_before, axis=1) - np.linalg.norm(b, axis=1)) ** 2)) * 1e9
                    ),
                }
            )
        elif stage == "tl" and cfg.tl_enabled:
            fit_mask = _tl_fit_mask(scene, cfg)
            if cfg.tl_terms == 18:
                fit, compensated = fit_vector_tl(
                    b,
                    scene.b_earth_body,
                    dt_s,
                    scene.cfg.aircraft.eddy_lag_s,
                    fit_mask=fit_mask,
                    lam=cfg.tl_lambda,
                )
                b = compensated
                detail = {
                    "stage": "tl",
                    "variant": fit.variant,
                    "n_terms": fit.n_terms,
                    "improvement_ratio": fit.improvement_ratio,
                    "residual_before_nt": fit.residual_before_rms_nt,
                    "residual_after_nt": fit.residual_after_rms_nt,
                    "condition_number": fit.condition_number,
                    "rank": fit.rank,
                    "fit_samples": fit.meta.get("fit_samples"),
                }
            else:
                fit = fit_scalar_tl(
                    b,
                    scene.b_earth_body,
                    dt_s,
                    scene.cfg.aircraft.eddy_lag_s,
                    fit_mask=fit_mask,
                    lam=cfg.tl_lambda,
                )
                u = b / np.linalg.norm(b, axis=1, keepdims=True)
                correction = _scalar_tl_correction(scene, fit, dt_s)  # tesla
                b = b - correction[:, None] * u
                detail = {
                    "stage": "tl",
                    "variant": fit.variant,
                    "n_terms": fit.n_terms,
                    "improvement_ratio": fit.improvement_ratio,
                    "residual_before_nt": fit.residual_before_rms_nt,
                    "residual_after_nt": fit.residual_after_rms_nt,
                    "condition_number": fit.condition_number,
                    "rank": fit.rank,
                    "fit_samples": fit.meta.get("fit_samples"),
                }
            stages.append(detail)
        elif stage == "wave" and cfg.wave_enabled:
            reference = _wave_reference(scene, cfg)
            dt_now = (np.linalg.norm(b, axis=1) - f0_nt * 1e-9) * 1e9
            lms = nlms(reference, dt_now, cfg.wave_lms_taps, cfg.wave_lms_mu)
            b = b - (lms.prediction * 1e-9)[:, None] * b0_hat_body[None, :]
            stages.append(
                {
                    "stage": "wave",
                    "taps": cfg.wave_lms_taps,
                    "mu": cfg.wave_lms_mu,
                    "suppression_db": lms.suppression_db,
                    "reference": cfg.wave_reference,
                }
            )

    dt_clean = np.linalg.norm(b, axis=1) - f0_nt * 1e-9

    residual_nt = dt_clean * 1e9 - target_nt
    return DenoiseResult(
        dt_raw_nt=dt_raw * 1e9,
        dt_clean_nt=dt_clean * 1e9,
        target_nt=target_nt,
        b_clean_body=b,
        stages=stages,
        snr_raw_db=_snr_db(target_nt, dt_raw * 1e9 - target_nt, mask),
        snr_eff_db=_snr_db(target_nt, residual_nt, mask),
        window=mask,
        meta={
            "f0_nt": f0_nt,
            "order": list(cfg.order),
            "residual_rms_nt": float(np.sqrt(np.mean(residual_nt[mask] ** 2))),
        },
    )


def _tl_fit_mask(scene: SceneResult, cfg: DenoiseConfig) -> np.ndarray:
    segment = scene.trajectory.segment
    source = cfg.tl_fit_source
    has_calibration = bool(np.any(segment == 0))
    if source == "calibration" or (source == "auto" and has_calibration):
        if not has_calibration:
            raise ValueError("tl_fit_source='calibration' but the scene has no calibration leg")
        return segment == 0
    return np.ones_like(segment, dtype=bool)


def _scalar_tl_correction(scene: SceneResult, fit, dt_s: float) -> np.ndarray:
    """Project the fitted 16-term coefficients back onto the direction cosines."""
    from .tl_compensate import design_matrix_scalar_16

    matrix, _ = design_matrix_scalar_16(
        scene.b_earth_body, dt_s, scene.cfg.aircraft.eddy_lag_s
    )
    return matrix @ fit.coefficients


def _wave_reference(scene: SceneResult, cfg: DenoiseConfig) -> np.ndarray:
    if cfg.wave_reference == "clairvoyant":
        return scene.dt["wave"]
    ref = scene.wave_reference
    if ref is None:
        raise ValueError("scene has no wave reference; disable the wave stage")
    return np.asarray(ref, dtype=float)
