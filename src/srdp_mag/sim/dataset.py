"""Turning a :class:`~srdp_mag.sim.scene.SceneResult` into tabular data.

The table is the contract between the simulation, the algorithms and the UI: one row
per sample, SI converted to nT/deg, every component kept so that the noise budget can
be plotted and audited.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.units import t_to_nt
from .scene import SceneResult

__all__ = ["to_frame", "save_dataset", "CHANNEL_ORDER"]

CHANNEL_ORDER = [
    "t_s",
    "lat_deg",
    "lon_deg",
    "east_m",
    "north_m",
    "up_m",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "b_x_nt",
    "b_y_nt",
    "b_z_nt",
    "f_total_nt",
    "dt_measured_nt",
    "dt_target_nt",
    "dt_wave_nt",
    "dt_tl_nt",
    "dt_sensor_nt",
    "dt_diurnal_nt",
    "dt_noise_nt",
]


def to_frame(scene: SceneResult, denoised: np.ndarray | None = None):
    """Build a pandas DataFrame with the standard channel order."""
    import pandas as pd

    lat, lon = scene.lat_lon()
    measured = t_to_nt(scene.b_measured_body)
    dt = {key: t_to_nt(value) for key, value in scene.dt.items()}
    data = {
        "t_s": scene.t,
        "lat_deg": lat,
        "lon_deg": lon,
        "east_m": scene.pos_enu[:, 0],
        "north_m": scene.pos_enu[:, 1],
        "up_m": scene.pos_enu[:, 2],
        "roll_deg": scene.euler_deg[:, 0],
        "pitch_deg": scene.euler_deg[:, 1],
        "yaw_deg": scene.euler_deg[:, 2],
        "b_x_nt": measured[:, 0],
        "b_y_nt": measured[:, 1],
        "b_z_nt": measured[:, 2],
        "f_total_nt": np.linalg.norm(measured, axis=1),
        "dt_measured_nt": t_to_nt(scene.dt_measured),
        "dt_target_nt": dt["target"],
        "dt_wave_nt": dt["wave"],
        "dt_tl_nt": dt["aircraft_tl"],
        "dt_sensor_nt": dt["sensor_noise"],
        "dt_diurnal_nt": dt["diurnal"],
        "dt_noise_nt": t_to_nt(scene.noise_dt),
    }
    if denoised is not None:
        data["dt_denoised_nt"] = np.asarray(denoised, dtype=float)
    frame = pd.DataFrame(data)
    # keep the declared order first, then any extra column (e.g. dt_denoised_nt)
    order = [c for c in CHANNEL_ORDER if c in frame.columns]
    extra = [c for c in frame.columns if c not in order]
    return frame[order + extra]


def save_dataset(
    scene: SceneResult,
    out_dir: str | Path,
    name: str | None = None,
    *,
    denoised: np.ndarray | None = None,
    parquet: bool = True,
    csv: bool = True,
) -> dict:
    """Write the table plus a JSON sidecar with the full truth/metadata record."""
    import json

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = name or f"scene_{scene.cfg.seed}"
    frame = to_frame(scene, denoised=denoised)

    paths: dict[str, str] = {}
    if parquet:
        target = directory / f"{stem}.parquet"
        frame.to_parquet(target, index=False)
        paths["parquet"] = str(target)
    if csv:
        target = directory / f"{stem}.csv"
        frame.to_csv(target, index=False, float_format="%.6f")
        paths["csv"] = str(target)

    meta_path = directory / f"{stem}.json"
    payload = {
        "config": scene.cfg.to_dict(),
        "truth": scene.truth,
        "meta": scene.meta,
        "channels": list(frame.columns),
        "sample_count": int(len(frame)),
        "sample_rate_hz": scene.sample_rate_hz,
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["meta"] = str(meta_path)
    return paths
