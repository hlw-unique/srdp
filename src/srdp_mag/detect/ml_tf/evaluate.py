"""Record-level evaluation of the time-frequency detector.

Window accuracy is easy to inflate; the number that matters in this project is the
probability that a *whole flight* produces a detection inside ``+/-2 tau`` of the true
closest approach, with a measured false-alarm rate on target-free flights.  This module
reuses the dataset manifest's held-out scene specs, rebuilds every flight, applies the
same SNR_eff scaling as ``eval/sweep.py`` and compares ``ml_tf`` with ``obf``/``energy``
on identical inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ...core.config import SceneConfig
from ...denoise.pipeline import run_denoise
from ...eval.metrics import match_detections
from ...sim.scene import Scene
from ..registry import DetectorInput, run_detector
from .dataset import load_manifest, scene_from_spec
from .infer import load_model
from .train import evaluate_windows

__all__ = ["run_record_eval", "calibrate_null_threshold"]


def _record_inputs(base: SceneConfig, spec: dict[str, Any], null: bool = False):
    trial = scene_from_spec(base, spec, null=null)
    scene = Scene(trial).run()
    denoised = run_denoise(scene, trial.denoise)
    target = np.asarray(denoised.target_nt, dtype=float)
    residual = np.asarray(denoised.dt_clean_nt, dtype=float) - target
    mask = scene.detection_window(4.0)
    ps = float(np.sum(target[mask] ** 2))
    pn = float(np.sum(residual[mask] ** 2))
    return trial, scene, target, residual, ps, pn


def _ml_cfg(trial: SceneConfig, model_path: str, device: str, threshold: float | None = None):
    cfg = trial.detection.ml_tf.model_copy(deep=True)
    cfg.model_path = model_path
    cfg.device = device
    if threshold is not None:
        cfg.threshold = float(threshold)
        cfg.threshold_mode = "fixed"
    return cfg


def calibrate_null_threshold(
    base: SceneConfig,
    manifest: dict[str, Any],
    model_path: str,
    device: str = "auto",
    *,
    quantile: float = 0.99,
) -> float:
    """Quantile of the maximum score on target-free held-out flights."""
    maxima: list[float] = []
    for spec in manifest["scene_specs"]:
        if spec.get("split") != "null":
            continue
        trial, scene, _, residual, _, _ = _record_inputs(base, spec, null=True)
        cfg = _ml_cfg(trial, model_path, device)
        detection = trial.detection.model_copy(deep=True)
        detection.ml_tf = cfg
        result = run_detector(
            "ml_tf",
            DetectorInput(
                signal=residual,
                fs=scene.sample_rate_hz,
                tau_s=float(scene.trajectory.tau),
                tau_bank_s=[],
                valid=scene.trajectory.segment == 1,
                detection=detection,
            ),
        )
        maxima.append(float(np.max(result["score"])) if result["score"].size else 0.0)
    if not maxima:
        raise RuntimeError("no null scenes in the dataset manifest; cannot calibrate")
    return float(np.quantile(np.asarray(maxima), float(quantile)))


def run_record_eval(
    model_path: str,
    dataset_dir: str | Path,
    *,
    device: str = "auto",
    detectors: tuple[str, ...] = ("ml_tf", "obf", "energy"),
    snr_grid_db: tuple[float, ...] = (-20.0, -15.0, -12.0, -10.0, -6.0, -3.0, 0.0),
    tolerance_tau: float = 2.0,
    null_quantile: float = 0.99,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    directory = Path(dataset_dir)
    manifest = load_manifest(directory)
    base = SceneConfig(**manifest["base_scene_config"])
    test_specs = [s for s in manifest["scene_specs"] if s.get("split") == "test"]
    null_specs = [s for s in manifest["scene_specs"] if s.get("split") == "null"]
    if not test_specs:
        raise RuntimeError("no test scenes in the dataset manifest")

    calibrated = (
        calibrate_null_threshold(base, manifest, model_path, device, quantile=null_quantile)
        if "ml_tf" in detectors
        else None
    )

    records: list[dict[str, Any]] = []
    total = len(test_specs) * len(snr_grid_db)
    done = 0
    for spec in test_specs:
        trial, scene, target, residual, ps, pn = _record_inputs(base, spec)
        if ps <= 0 or pn <= 0:
            continue
        fs = scene.sample_rate_hz
        tau = float(scene.trajectory.tau)
        valid = scene.trajectory.segment == 1
        detection_cfg = trial.detection.model_copy(deep=True)
        detection_cfg.ml_tf = _ml_cfg(trial, model_path, device, calibrated)
        for snr in snr_grid_db:
            scale = float(np.sqrt(10.0 ** (snr / 10.0) * pn / ps))
            signal = residual + scale * target
            for name in detectors:
                result = run_detector(
                    name,
                    DetectorInput(
                        signal=signal,
                        fs=fs,
                        tau_s=tau,
                        tau_bank_s=[tau * f for f in trial.detection.obf.tau_bank],
                        valid=valid,
                        detection=detection_cfg,
                    ),
                )
                hit, false_alarms = match_detections(
                    result["detections"], scene.trajectory.t_cpa, tolerance_tau * tau
                )
                errors = [
                    abs(float(d.time_s) - float(scene.trajectory.t_cpa))
                    for d in result["detections"]
                    if abs(float(d.time_s) - float(scene.trajectory.t_cpa))
                    <= tolerance_tau * tau
                ]
                records.append(
                    {
                        "scene_id": int(spec["scene_id"]),
                        "snr_db": float(snr),
                        "detector": name,
                        "hit": bool(hit),
                        "false_alarms": int(false_alarms),
                        "localisation_error_s": errors,
                        "threshold": float(result["threshold"]),
                    }
                )
            done += 1
            if progress is not None:
                progress("record", done, total)

    curves = _aggregate(records, snr_grid_db, detectors)

    null_summary: dict[str, Any] = {}
    for name in detectors:
        alarms: list[int] = []
        for spec in null_specs:
            trial, scene, _, residual, _, _ = _record_inputs(base, spec, null=True)
            detection_cfg = trial.detection.model_copy(deep=True)
            detection_cfg.ml_tf = _ml_cfg(trial, model_path, device, calibrated)
            result = run_detector(
                name,
                DetectorInput(
                    signal=residual,
                    fs=scene.sample_rate_hz,
                    tau_s=float(scene.trajectory.tau),
                    tau_bank_s=[scene.trajectory.tau * f for f in trial.detection.obf.tau_bank],
                    valid=scene.trajectory.segment == 1,
                    detection=detection_cfg,
                ),
            )
            alarms.append(len(result["detections"]))
        null_summary[name] = {
            "mean_false_alarms": float(np.mean(alarms)) if alarms else float("nan"),
            "alarm_rate": float(np.mean(np.asarray(alarms) > 0)) if alarms else float("nan"),
            "trials": len(alarms),
        }

    window_metrics = {}
    try:
        load_model(model_path, device=device)
        window_metrics = evaluate_windows(model_path, directory, "test", device=device)
    except Exception as exc:  # pragma: no cover - depends on torchvision
        window_metrics = {"error": str(exc)}

    result = {
        "model_path": str(Path(model_path).resolve()),
        "dataset": str(directory.resolve()),
        "device": device,
        "calibrated_threshold": calibrated,
        "null_quantile": float(null_quantile),
        "snr_grid_db": list(snr_grid_db),
        "tolerance_tau": float(tolerance_tau),
        "records": records,
        "curves": curves,
        "null_false_alarm": null_summary,
        "window_metrics": window_metrics,
        "manifest_counts": manifest.get("counts"),
    }
    (directory.parent / "eval.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def _aggregate(
    records: list[dict[str, Any]],
    snr_grid: tuple[float, ...],
    detectors: tuple[str, ...],
) -> dict[str, Any]:
    curves: dict[str, Any] = {}
    for name in detectors:
        entry = {"snr_db": [], "pd": [], "trials": [], "localisation_mae_s": []}
        for snr in snr_grid:
            subset = [r for r in records if r["detector"] == name and r["snr_db"] == snr]
            if not subset:
                continue
            entry["snr_db"].append(float(snr))
            entry["pd"].append(float(np.mean([r["hit"] for r in subset])))
            entry["trials"].append(len(subset))
            errors = [e for r in subset for e in r["localisation_error_s"]]
            entry["localisation_mae_s"].append(float(np.mean(errors)) if errors else None)
        curves[name] = entry
    return curves


def plot_curves(result: dict[str, Any], out_path: str | Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, curve in result["curves"].items():
        ax.plot(curve["snr_db"], curve["pd"], marker="o", label=name)
    ax.set_xlabel("SNR_eff (dB)")
    ax.set_ylabel("detection probability")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Pd vs SNR_eff (held-out scenes)")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path)
