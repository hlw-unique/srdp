"""FastAPI application.

The front end only needs two things: everything about one scene (``/api/analyze``) and
the detection-probability sweep (``/api/sweep``).  Both return JSON that ECharts can
plot directly; long records are decimated for display, never for computation.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..core.config import SceneConfig, load_config, scene_json_schema
from ..denoise.pipeline import run_denoise
from ..detect.registry import DetectorInput, run_detector
from ..eval.sweep import SweepConfig, run_snr_sweep
from ..sim.scene import Scene

__all__ = ["app", "create_app"]

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"

app = FastAPI(
    title="SRDP 机载磁异常仿真与检测",
    version="0.1.0",
    description="水下铁磁目标磁异常：仿真 → 去噪 → 检测 → 评估",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# numeric payloads are very compressible; this cuts the response by roughly 5x
app.add_middleware(GZipMiddleware, minimum_size=1024)


def _decimate(t: np.ndarray, channels: dict[str, np.ndarray], max_points: int = 900):
    """Return display arrays with at most ``max_points`` samples."""
    n = len(t)
    if n <= max_points:
        index = np.arange(n)
    else:
        index = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    return (
        [float(x) for x in t[index]],
        {key: [float(x) for x in values[index]] for key, values in channels.items()},
    )


def _clean_json(value: Any) -> Any:
    """Replace NaN/Inf so the payload is valid JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.floating):
        return _clean_json(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    return value


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": app.version, "time": time.time()}


@app.get("/api/schema")
def schema() -> dict:
    """Config JSON Schema plus ready-made presets."""
    return {
        "schema": scene_json_schema(),
        "defaults": load_config().to_dict(),
        "presets": {
            "default": {},
            "calm_sea": {"wave": {"wind_speed_m_s": 4.0, "swell_amplitude_m": 0.1}},
            "strong_sea": {"wave": {"wind_speed_m_s": 18.0, "swell_amplitude_m": 1.0}},
            "no_calibration": {"trajectory": {"calibration": {"enabled": False}}},
            "no_denoise": {"denoise": {"order": ["diurnal", "tl", "wave"], "tl_enabled": False,
                                       "diurnal_enabled": False, "wave_enabled": False}},
        },
    }


@app.post("/api/analyze")
def analyze(payload: dict | None = None) -> JSONResponse:
    """Simulate one scene, denoise it, detect the target and return everything."""
    payload = payload or {}
    try:
        cfg = SceneConfig(**payload) if "scene" not in payload else SceneConfig(**payload["scene"])
    except Exception as exc:  # pydantic validation
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    started = time.perf_counter()
    scene = Scene(cfg).run()
    denoised = run_denoise(scene, cfg.denoise)
    fs = scene.sample_rate_hz
    tau = scene.trajectory.tau
    bank = [tau * f for f in cfg.detection.obf.tau_bank]
    valid = scene.trajectory.segment == 1

    method = cfg.detection.method
    signal_clean = denoised.dt_clean_nt
    if method == "vector_obf":
        detector_signal = (denoised.b_clean_body - scene.b_earth_body) * 1e9
    else:
        detector_signal = signal_clean
    try:
        result = run_detector(
            method,
            DetectorInput(
                signal=detector_signal,
                fs=fs,
                tau_s=float(tau),
                tau_bank_s=bank,
                valid=valid,
                detection=cfg.detection,
            ),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t_disp, channels = _decimate(
        scene.t,
        {
            "dt_measured": scene.dt_measured * 1e9,
            "dt_target": scene.dt["target"] * 1e9,
            "dt_wave": scene.dt["wave"] * 1e9,
            "dt_tl": scene.dt["aircraft_tl"] * 1e9,
            "dt_diurnal": scene.dt["diurnal"] * 1e9,
            "dt_sensor": scene.dt["sensor_noise"] * 1e9,
            "dt_denoised": denoised.dt_clean_nt,
        },
    )
    score_index = np.unique(np.linspace(0, len(scene.t) - 1, min(900, len(scene.t))).astype(int))
    lat, lon = scene.lat_lon()

    payload_out = {
        "elapsed_s": time.perf_counter() - started,
        "sample_count": scene.n,
        "sample_rate_hz": fs,
        "t": t_disp,
        "channels_nt": channels,
        "score": {
            "t": [float(x) for x in scene.t[score_index]],
            "value": [float(x) for x in result["score"][score_index]],
            "threshold": float(result["threshold"]),
        },
        "detections": [d.as_dict() for d in result["detections"]],
        "detector": method,
        "tf_image": result.get("tf_image"),
        "truth": _clean_json(scene.truth),
        "meta": _clean_json(scene.meta),
        "denoise": {
            "stages": _clean_json(denoised.stages),
            "snr_raw_db": denoised.snr_raw_db,
            "snr_eff_db": denoised.snr_eff_db,
            "residual_rms_nt": denoised.meta.get("residual_rms_nt"),
        },
        "trajectory": {
            "t": [float(x) for x in scene.t[score_index]],
            "east_m": [float(x) for x in scene.pos_enu[score_index, 0]],
            "north_m": [float(x) for x in scene.pos_enu[score_index, 1]],
            "alt_m": [float(x) for x in scene.pos_enu[score_index, 2]],
            "lat_deg": [float(x) for x in lat[score_index]],
            "lon_deg": [float(x) for x in lon[score_index]],
            "roll_deg": [float(x) for x in scene.euler_deg[score_index, 0]],
            "pitch_deg": [float(x) for x in scene.euler_deg[score_index, 1]],
            "yaw_deg": [float(x) for x in scene.euler_deg[score_index, 2]],
            "segment": [int(x) for x in scene.trajectory.segment[score_index]],
            "target_east_m": float(scene.trajectory.target_enu[0]),
            "target_north_m": float(scene.trajectory.target_enu[1]),
            "target_depth_m": float(cfg.target.depth_m),
            "cpa_time_s": float(scene.trajectory.t_cpa),
            "tau_s": float(tau),
        },
        "config": cfg.to_dict(),
    }
    return JSONResponse(_clean_json(payload_out))


@app.post("/api/sweep")
def sweep(payload: dict | None = None) -> JSONResponse:
    """Run the Pd-versus-SNR sweep (synchronous; keep n_trials small in the UI)."""
    payload = payload or {}
    cfg_data = payload.get("scene") or {k: v for k, v in payload.items() if k != "sweep"}
    try:
        cfg = SceneConfig(**cfg_data)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    options = payload.get("sweep", {})
    sweep_cfg = SweepConfig(
        snr_grid_db=options.get("snr_grid_db", SweepConfig().snr_grid_db),
        n_trials=int(options.get("n_trials", 12)),
        n_null_trials=int(options.get("n_null_trials", 12)),
        pfa=float(options.get("pfa", 1e-3)),
        detectors=options.get("detectors", ["obf", "energy"]),
    )
    result = run_snr_sweep(cfg, sweep_cfg)
    return JSONResponse(_clean_json(result))


@app.get("/api/config")
def get_config() -> dict:
    return load_config().to_dict()


@app.post("/api/config/save")
def save_config(payload: dict) -> dict:
    path = Path(payload.get("path", "configs/custom.yaml"))
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = SceneConfig(**payload.get("config", {}))
    cfg.save_yaml(path)
    return {"saved": str(path)}


if (WEB_DIST / "assets").is_dir():  # pragma: no cover - depends on a built front end
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIST / "index.html")
