"""Scene composer.

This is the only place that knows about all six field sources.  It builds the
trajectory, assembles the ambient field, rotates every earth-frame contribution into
the body frame, sums them, applies the sensor model, and keeps the per-component
truth channels the evaluation needs.

Data flow
---------
    trajectory -> ambient field (+diurnal) -> [target, wave] (earth)
                 -> rotate to body -> [TL, sensor noise] (body)
                 -> ideal body field -> sensor model -> measured body field
                 -> dT channels -> SNR calibration
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import frames
from ..core.config import SceneConfig
from ..geo import geomag as geomag_mod
from ..geo.diurnal import synthesize_diurnal
from ..geo.trajectory import Trajectory, build_trajectory
from ..sensor.magnetometer import SensorModel
from ..sources.aircraft_tl import AircraftTL
from ..sources.base import SceneContext
from ..sources.ocean_wave import WaveModel
from ..sources.sensor_noise import SensorNoise
from ..sources.target import TargetModel

__all__ = ["Scene", "SceneResult", "snr_db"]


def snr_db(dt: dict[str, np.ndarray], mask: np.ndarray) -> float:
    """Raw SNR of the detection window, in dB (see docs/02_EXPERIMENTS.md)."""
    signal = dt["target"][mask]
    noise = np.zeros_like(signal)
    for key in ("wave", "aircraft_tl", "sensor_noise", "diurnal"):
        if key in dt:
            noise = noise + dt[key][mask]
    ps = float(np.sum(signal**2))
    pn = float(np.sum(noise**2))
    if ps <= 0.0 or pn <= 0.0:
        return float("nan")
    return float(10.0 * np.log10(ps / pn))


@dataclass
class SceneResult:
    """Everything about one simulated flight."""

    cfg: SceneConfig
    trajectory: Trajectory
    t: np.ndarray
    pos_enu: np.ndarray
    vel_enu: np.ndarray
    euler_deg: np.ndarray
    b0_enu: np.ndarray
    b_earth_enu: np.ndarray
    b_earth_body: np.ndarray
    vectors_enu: dict[str, np.ndarray] = field(default_factory=dict)
    vectors_body: dict[str, np.ndarray] = field(default_factory=dict)
    dt: dict[str, np.ndarray] = field(default_factory=dict)
    b_ideal_body: np.ndarray | None = None
    b_measured_body: np.ndarray | None = None
    dt_measured: np.ndarray | None = None
    dt_clean: np.ndarray | None = None
    diurnal_station_nt: np.ndarray | None = None
    diurnal_truth_nt: np.ndarray | None = None
    wave_reference: np.ndarray | None = None
    truth: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def sample_rate_hz(self) -> float:
        return float(1.0 / (self.t[1] - self.t[0]))

    @property
    def noise_dt(self) -> np.ndarray:
        """Everything that is not the target, as a scalar anomaly [T]."""
        total = np.zeros(self.n)
        for key in ("wave", "aircraft_tl", "sensor_noise", "diurnal"):
            if key in self.dt:
                total = total + self.dt[key]
        return total

    def lat_lon(self) -> tuple[np.ndarray, np.ndarray]:
        """Approximate geographic coordinates from the local ENU offsets."""
        cfg = self.cfg.geomag
        north = self.pos_enu[:, 1]
        east = self.pos_enu[:, 0]
        lat = cfg.latitude_deg + north / 111_320.0
        lon = cfg.longitude_deg + east / (
            111_320.0 * np.cos(np.deg2rad(cfg.latitude_deg))
        )
        return lat, lon

    def detection_window(self, n_sigma: float = 4.0) -> np.ndarray:
        """Boolean mask of +-n_sigma*tau around closest approach."""
        half = n_sigma * self.trajectory.tau
        return np.abs(self.t - self.trajectory.t_cpa) <= half


class Scene:
    """Builds one :class:`SceneResult` from a configuration."""

    def __init__(self, cfg: SceneConfig):
        self.cfg = cfg

    def run(self) -> SceneResult:
        cfg = self.cfg
        traj = build_trajectory(cfg.trajectory, cfg.target.depth_m)
        mask = np.abs(traj.t - traj.t_cpa) <= 4.0 * traj.tau

        b0_enu = geomag_mod.earth_field_enu(cfg.geomag)
        f0 = float(np.linalg.norm(b0_enu))
        station_nt, diurnal_truth_nt = synthesize_diurnal(cfg.diurnal, traj.t, cfg.seed)
        modulation = 1.0 + station_nt * 1e-9 / f0
        b_earth_enu = b0_enu[None, :] * modulation[:, None]
        b_earth_body = frames.rotate_earth_to_body(b_earth_enu, traj.r_body_from_ned)

        ctx = SceneContext(
            t=traj.t,
            pos_enu=traj.pos_enu,
            vel_enu=traj.vel_enu,
            r_body_from_ned=traj.r_body_from_ned,
            b_earth_enu=b_earth_enu,
            b_earth_body=b_earth_body,
            target_enu=traj.target_enu,
            cfg=cfg,
            seed=cfg.seed,
        )

        target = TargetModel(cfg.target, cfg.geomag, cfg.seed)
        wave = WaveModel(cfg.wave, cfg.geomag, cfg.seed)
        aircraft = AircraftTL(cfg.aircraft)
        sensor_noise = SensorNoise(cfg.sensor, cfg.seed)

        b_target_enu = target.field(ctx)
        b_wave_enu = wave.field(ctx)
        b_tl_body = aircraft.field(ctx)
        b_noise_body = sensor_noise.field(ctx)
        wave_reference = wave.surface_height(ctx)

        b0_hat_enu = b0_enu / f0
        b0_hat_body = b_earth_body.mean(axis=0)
        b0_hat_body = b0_hat_body / np.linalg.norm(b0_hat_body)
        b0_body_static = frames.rotate_earth_to_body(b0_enu[None, :], traj.r_body_from_ned)

        dt = {
            "target": b_target_enu @ b0_hat_enu,
            "wave": b_wave_enu @ b0_hat_enu,
            "aircraft_tl": b_tl_body @ b0_hat_body,
            "sensor_noise": b_noise_body @ b0_hat_body,
            "diurnal": (b_earth_body - b0_body_static) @ b0_hat_body,
        }

        # ---- optional SNR calibration -------------------------------------
        scale_info = self._calibrate_snr(dt, target, mask)
        if scale_info["applied"]:
            b_target_enu = target.field(ctx)
            b_wave_enu = b_wave_enu * scale_info["wave_scale"]
            b_tl_body = b_tl_body * scale_info["noise_scale"]
            b_noise_body = b_noise_body * scale_info["noise_scale"]
            dt = {
                "target": b_target_enu @ b0_hat_enu,
                "wave": b_wave_enu @ b0_hat_enu,
                "aircraft_tl": b_tl_body @ b0_hat_body,
                "sensor_noise": b_noise_body @ b0_hat_body,
                "diurnal": dt["diurnal"] * scale_info["noise_scale"],
            }

        b_target_body = frames.rotate_earth_to_body(b_target_enu, traj.r_body_from_ned)
        b_wave_body = frames.rotate_earth_to_body(b_wave_enu, traj.r_body_from_ned)
        b_ideal_body = b_earth_body + b_target_body + b_wave_body + b_tl_body

        sensor = SensorModel(cfg.sensor)
        b_measured = sensor.apply(b_ideal_body + b_noise_body, traj.sample_rate_hz)
        dt_measured = np.linalg.norm(b_measured, axis=1) - f0
        dt_clean = np.linalg.norm(sensor.apply(b_ideal_body, traj.sample_rate_hz), axis=1) - f0

        result = SceneResult(
            cfg=cfg,
            trajectory=traj,
            t=traj.t,
            pos_enu=traj.pos_enu,
            vel_enu=traj.vel_enu,
            euler_deg=traj.euler_deg,
            b0_enu=b0_enu,
            b_earth_enu=b_earth_enu,
            b_earth_body=b_earth_body,
            vectors_enu={"target": b_target_enu, "wave": b_wave_enu},
            vectors_body={
                "aircraft_tl": b_tl_body,
                "sensor_noise": b_noise_body,
                "b_earth": b_earth_body,
                "b_ideal": b_ideal_body,
                "target": b_target_body,
                "wave": b_wave_body,
            },
            dt=dt,
            b_ideal_body=b_ideal_body,
            b_measured_body=b_measured,
            dt_measured=dt_measured,
            dt_clean=dt_clean,
            diurnal_station_nt=station_nt,
            diurnal_truth_nt=diurnal_truth_nt,
        )
        result.wave_reference = wave_reference

        raw_db = snr_db(dt, mask)
        result.truth = {
            "t_cpa": traj.t_cpa,
            "tau_s": traj.tau,
            "r_cpa_m": traj.r_cpa,
            "cpa_horizontal_m": traj.cpa_horizontal,
            "vertical_separation_m": traj.meta["vertical_separation_m"],
            "target_moment_am2": float(np.linalg.norm(target.moment_enu) * target.moment_scale),
            "target_mode": (
                target.select_mode(traj.meta["vertical_separation_m"])
                if cfg.target.shape == "auto"
                else cfg.target.shape
            ),
            "dt_target_peak_nt": float(np.max(np.abs(dt["target"])) * 1e9),
            "f0_nt": f0 * 1e9,
            "target": target.describe(),
            "aircraft": aircraft.describe(),
            "wave": wave.describe(),
            "sensor": sensor.describe(),
            "snr_raw_db": raw_db,
        }
        result.meta = {
            "model_version": "v1.0",
            "seed": cfg.seed,
            "frame_notes": "ENU world, NED geophysical, FRD body; SI internally",
            "snr_calibration": scale_info,
            "components_nt_rms": {
                key: float(np.sqrt(np.mean(np.square(value))) * 1e9)
                for key, value in dt.items()
            },
            "window_sigma": 4.0,
        }
        return result

    # ------------------------------------------------------------------ internals
    def _calibrate_snr(
        self,
        dt: dict[str, np.ndarray],
        target: TargetModel,
        mask: np.ndarray,
    ) -> dict[str, Any]:
        """Scale the target moment (or the noise) to a requested raw SNR."""
        mode = self.cfg.snr.mode
        info: dict[str, Any] = {
            "applied": False,
            "mode": mode,
            "target_scale": 1.0,
            "noise_scale": 1.0,
            "wave_scale": 1.0,
        }
        if mode == "none":
            return info

        ps = float(np.sum(dt["target"][mask] ** 2))
        pn = float(
            np.sum(
                sum(dt[k] for k in ("wave", "aircraft_tl", "sensor_noise", "diurnal"))[mask] ** 2
            )
        )
        if ps <= 0.0:
            info["warning"] = "target field is zero; SNR calibration skipped"
            return info
        wanted = 10.0 ** (self.cfg.snr.target_raw_db / 10.0)

        if mode == "target_scale":
            scale = float(np.sqrt(wanted * pn / ps))
            target.moment_scale = scale
            info.update(applied=True, target_scale=scale)
        else:  # noise_scale
            if pn <= 0.0:
                info["warning"] = "noise is zero; SNR calibration skipped"
                return info
            scale = float(np.sqrt(ps / (wanted * pn)))
            info.update(applied=True, noise_scale=scale, wave_scale=scale)
        info["achieved_raw_db"] = float(self.cfg.snr.target_raw_db)
        return info
