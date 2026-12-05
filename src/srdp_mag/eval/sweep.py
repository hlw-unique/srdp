"""Monte-Carlo evaluation: detection probability versus effective SNR.

Protocol (docs/02_EXPERIMENTS.md)
---------------------------------
* one scene per trial, geometry randomised (miss distance, target depth, heading, seed)
* the scene is generated once at its *physical* moment and denoised once
* the requested **effective** SNR is then imposed by rescaling the target component of
  the denoised residual - this is the SNR the detector actually sees, and it avoids
  the nonsense of inflating the moment to overcome the *uncompensated* interference
* every detector runs on two inputs: the raw measured field and the denoised field
* a trial counts as a detection when a peak falls within ``+/- tolerance_tau * tau``
* the false-alarm rate is measured on target-free scenes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core.config import SceneConfig
from ..denoise.pipeline import run_denoise
from ..detect.registry import DetectorInput, run_detector
from ..sim.scene import Scene
from .metrics import match_detections

__all__ = ["SweepConfig", "run_snr_sweep", "TrialOutcome"]


@dataclass
class SweepConfig:
    snr_grid_db: list[float] = field(
        default_factory=lambda: [-20.0, -15.0, -12.0, -10.0, -6.0, -3.0, 0.0]
    )
    n_trials: int = 20
    n_null_trials: int = 20
    pfa: float = 1e-3
    window_sigma: float = 4.0
    tau_bank: list[float] = field(
        default_factory=lambda: [0.4, 0.55, 0.75, 1.0, 1.35, 1.8, 2.4]
    )
    pipelines: list[str] = field(default_factory=lambda: ["raw", "denoised"])
    detectors: list[str] = field(default_factory=lambda: ["obf", "energy", "vector_obf"])
    randomize_geometry: bool = True
    tolerance_tau: float = 2.0
    seed: int = 2026


@dataclass
class TrialOutcome:
    snr_db: float
    detector: str
    pipeline: str
    hit: bool
    false_alarms: int
    snr_eff_db: float
    dt_peak_nt: float
    tau_s: float


def _randomise(cfg: SceneConfig, rng: np.random.Generator) -> SceneConfig:
    new = cfg.model_copy(deep=True)
    new.trajectory.cpa_m = float(rng.uniform(80.0, 400.0))
    new.trajectory.heading_deg = float(rng.uniform(0.0, 360.0))
    new.target.depth_m = float(rng.uniform(30.0, 120.0))
    new.target.remanence_direction = "random"
    new.seed = int(rng.integers(0, 2**31 - 1))
    return new


def _detect(
    signal: np.ndarray,
    detector: str,
    fs: float,
    tau: float,
    sweep: SweepConfig,
    valid,
    detection,
):
    return run_detector(
        detector,
        DetectorInput(
            signal=signal,
            fs=fs,
            tau_s=float(tau),
            tau_bank_s=[tau * f for f in sweep.tau_bank],
            valid=valid,
            detection=detection,
        ),
    )["detections"]


def _rescale(signal_noise: np.ndarray, target: np.ndarray, scale: float) -> np.ndarray:
    return signal_noise + scale * target


def run_snr_sweep(
    base_cfg: SceneConfig,
    sweep: SweepConfig | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict:
    """Run the sweep and return a JSON-serialisable summary."""
    sweep = sweep or SweepConfig()
    rng = np.random.default_rng(sweep.seed)
    outcomes: list[TrialOutcome] = []
    total = sweep.n_trials
    done = 0

    for _ in range(sweep.n_trials):
        cfg = base_cfg.model_copy(deep=True)
        if sweep.randomize_geometry:
            cfg = _randomise(cfg, rng)
        cfg.snr.mode = "none"
        cfg.detection.obf.pfa = float(sweep.pfa)
        cfg.detection.obf.window_sigma = float(sweep.window_sigma)
        scene = Scene(cfg).run()
        den = run_denoise(scene, cfg.denoise, n_sigma=sweep.window_sigma)
        fs = scene.sample_rate_hz
        tau = scene.trajectory.tau
        tolerance = sweep.tolerance_tau * tau
        mask = scene.detection_window(sweep.window_sigma)

        target_nt = den.target_nt
        residual_nt = den.dt_clean_nt - target_nt
        valid = scene.trajectory.segment == 1

        target_vec = scene.vectors_body["target"] * 1e9
        noise_vec_clean = (den.b_clean_body - scene.b_earth_body) * 1e9 - target_vec
        noise_vec_raw = (scene.b_measured_body - scene.b_earth_body) * 1e9 - target_vec

        ps = float(np.sum(target_nt[mask] ** 2))
        pn = float(np.sum(residual_nt[mask] ** 2))
        if ps <= 0 or pn <= 0:
            continue

        for snr in sweep.snr_grid_db:
            scale = float(np.sqrt(10.0 ** (snr / 10.0) * pn / ps))
            scalar_raw = _rescale(noise_vec_raw @ _field_direction(scene), target_nt, scale)
            scalar_clean = _rescale(residual_nt, target_nt, scale)
            vector_raw = _rescale(noise_vec_raw, target_vec, scale)
            vector_clean = _rescale(noise_vec_clean, target_vec, scale)

            for detector in sweep.detectors:
                for pipeline in sweep.pipelines:
                    if pipeline == "raw":
                        signal = vector_raw if detector == "vector_obf" else scalar_raw
                    else:
                        signal = vector_clean if detector == "vector_obf" else scalar_clean
                    detections = _detect(signal, detector, fs, tau, sweep, valid, cfg.detection)
                    hit, false_alarms = match_detections(
                        detections, scene.trajectory.t_cpa, tolerance
                    )
                    outcomes.append(
                        TrialOutcome(
                            snr_db=float(snr),
                            detector=detector,
                            pipeline=pipeline,
                            hit=bool(hit),
                            false_alarms=int(false_alarms),
                            snr_eff_db=float(snr),
                            dt_peak_nt=float(np.max(np.abs(den.target_nt)) * scale),
                            tau_s=float(tau),
                        )
                    )
        done += 1
        if progress is not None:
            progress("trial", done, total)
        if cancel is not None and cancel():
            break

    null_outcomes = _run_null_trials(base_cfg, sweep, rng)

    return {
        "sweep": {
            "snr_grid_db": list(sweep.snr_grid_db),
            "n_trials": sweep.n_trials,
            "n_null_trials": sweep.n_null_trials,
            "pfa": sweep.pfa,
            "window_sigma": sweep.window_sigma,
            "tau_bank": list(sweep.tau_bank),
            "snr_definition": "SNR_eff = 10log10(sum s^2 / sum r^2) over the +/- window_sigma*tau window",
        },
        "curves": _aggregate(outcomes),
        "null_false_alarm": null_outcomes,
        "trials": [o.__dict__ for o in outcomes],
    }


def _field_direction(scene) -> np.ndarray:
    b0 = scene.b_earth_body.mean(axis=0)
    return b0 / np.linalg.norm(b0)


def _run_null_trials(base_cfg: SceneConfig, sweep: SweepConfig, rng) -> dict:
    """Empirical false-alarm rate on target-free scenes."""
    alarms: dict[str, list[int]] = {}
    for _ in range(sweep.n_null_trials):
        cfg = base_cfg.model_copy(deep=True)
        if sweep.randomize_geometry:
            cfg = _randomise(cfg, rng)
        cfg.target.moment_override_am2 = 0.0
        cfg.snr.mode = "none"
        cfg.detection.obf.pfa = float(sweep.pfa)
        cfg.detection.obf.window_sigma = float(sweep.window_sigma)
        scene = Scene(cfg).run()
        den = run_denoise(scene, cfg.denoise, n_sigma=sweep.window_sigma)
        fs = scene.sample_rate_hz
        tau = scene.trajectory.tau
        valid = scene.trajectory.segment == 1
        for detector in sweep.detectors:
            for pipeline in sweep.pipelines:
                if detector == "vector_obf":
                    base = den.b_clean_body if pipeline == "denoised" else scene.b_measured_body
                    signal = (base - scene.b_earth_body) * 1e9
                else:
                    signal = den.dt_clean_nt if pipeline == "denoised" else scene.dt_measured * 1e9
                detections = _detect(signal, detector, fs, tau, sweep, valid, cfg.detection)
                alarms.setdefault(f"{detector}|{pipeline}", []).append(len(detections))
    return {
        key: {
            "mean_false_alarms": float(np.mean(values)),
            "alarm_rate": float(np.mean(np.asarray(values) > 0)),
            "trials": len(values),
        }
        for key, values in alarms.items()
    }


def _aggregate(outcomes: list[TrialOutcome]) -> dict:
    curves: dict[str, dict] = {}
    for outcome in outcomes:
        key = f"{outcome.detector}|{outcome.pipeline}"
        entry = curves.setdefault(key, {"snr_db": [], "pd": [], "mean_false_alarms": [], "_acc": {}})
        bucket = entry["_acc"].setdefault(outcome.snr_db, [0, 0, 0])
        bucket[0] += int(outcome.hit)
        bucket[1] += 1
        bucket[2] += outcome.false_alarms

    for entry in curves.values():
        acc = entry.pop("_acc")
        for snr in sorted(acc):
            hits, trials, alarms = acc[snr]
            entry["snr_db"].append(float(snr))
            entry["pd"].append(hits / trials)
            entry["mean_false_alarms"].append(alarms / trials)
    return curves

