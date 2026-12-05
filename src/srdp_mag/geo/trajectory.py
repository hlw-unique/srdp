"""Survey trajectory: a straight measurement leg, optionally preceded by a
calibration manoeuvre leg.

Geometry (v1)
-------------
The target sits on the seabed at ENU ``(0, 0, -depth)``.  The measurement leg is a
straight, level line at altitude ``H`` whose horizontal miss distance to the target
is ``cpa``; the closest approach happens at the middle of that leg.  The calibration
leg is flown *before* it along the same nominal ground track, so the survey geometry
is exact and the manoeuvre only affects attitude.

The ground track of the calibration leg is deliberately kept straight (a v1
simplification, documented in docs/01_PHYSICS.md): a real yaw manoeuvre would curve
the track, which changes the target geometry in a way that is not worth modelling
before the detection chain works end to end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import frames
from ..core.config import TrajectoryConfig

__all__ = ["Trajectory", "build_trajectory"]


@dataclass
class Trajectory:
    """Sampled flight state, all SI."""

    t: np.ndarray                      # (N,) seconds
    pos_enu: np.ndarray                # (N, 3) metres
    vel_enu: np.ndarray                # (N, 3) m/s
    roll_deg: np.ndarray               # (N,)
    pitch_deg: np.ndarray              # (N,)
    yaw_deg: np.ndarray                # (N,)
    segment: np.ndarray                # (N,) int8, 0=calibration 1=measurement
    r_body_from_ned: np.ndarray        # (N, 3, 3)
    target_enu: np.ndarray             # (3,) metres
    t_cpa: float                       # seconds, closest approach time
    r_cpa: float                       # metres, 3-D range at closest approach
    tau: float                         # seconds, r_cpa / speed
    cpa_horizontal: float              # metres
    meta: dict = field(default_factory=dict)

    @property
    def sample_rate_hz(self) -> float:
        return float(1.0 / (self.t[1] - self.t[0]))

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    @property
    def measurement_mask(self) -> np.ndarray:
        return self.segment == 1

    @property
    def euler_deg(self) -> np.ndarray:
        """(N, 3) as [roll, pitch, yaw] degrees - the legacy column order."""
        return np.column_stack([self.roll_deg, self.pitch_deg, self.yaw_deg])


def _smoothstep(u: np.ndarray) -> np.ndarray:
    """Raised-cosine envelope in [0, 1] with zero value and slope at both ends."""
    return np.sin(0.5 * np.pi * np.clip(u, 0.0, 1.0)) ** 2


def _manoeuvre_profile(
    t: np.ndarray, cfg: TrajectoryConfig, heading_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (roll, pitch, yaw) in degrees for the calibration leg.

    Three consecutive manoeuvre groups (pitch, roll, yaw) as in a standard FOM
    flight, each windowed by a raised cosine so the attitude is continuous.
    """
    cal = cfg.calibration
    duration = cal.duration_s
    roll = np.zeros_like(t)
    pitch = np.zeros_like(t)
    yaw = np.full_like(t, heading_deg)

    if not cal.enabled or duration <= 0:
        return roll, pitch, yaw

    third = duration / 3.0
    omega = 2.0 * np.pi / max(cal.manoeuvre_period_s, 1e-6)
    inside = t < duration

    for index, amplitude in enumerate(
        (cal.pitch_amplitude_deg, cal.roll_amplitude_deg, cal.yaw_amplitude_deg)
    ):
        lo = index * third
        hi = lo + third
        mask = inside & (t >= lo) & (t < hi)
        if not np.any(mask):
            continue
        local = t[mask] - lo
        envelope = _smoothstep(local / third)
        signal = amplitude * np.sin(omega * local) * envelope
        if index == 0:
            pitch[mask] = signal
        elif index == 1:
            roll[mask] = signal
        else:
            yaw[mask] = heading_deg + signal
    return roll, pitch, yaw


def build_trajectory(cfg: TrajectoryConfig, target_depth_m: float) -> Trajectory:
    """Sample the flight at ``cfg.sample_rate_hz``."""
    speed = float(cfg.speed_m_s)
    half_length = float(cfg.measurement_half_length_m)
    leg_length = 2.0 * half_length
    leg_duration = leg_length / speed
    cal_duration = float(cfg.calibration.duration_s) if cfg.calibration.enabled else 0.0

    duration = cal_duration + leg_duration
    fs = float(cfg.sample_rate_hz)
    n = int(np.floor(duration * fs)) + 1
    t = np.arange(n) / fs

    heading = np.deg2rad(cfg.heading_deg)
    # Unit vectors in ENU: along-track and its right-hand normal.
    e_along = np.array([np.sin(heading), np.cos(heading), 0.0])
    n_right = np.array([np.cos(heading), -np.sin(heading), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    t_cpa = cal_duration + 0.5 * leg_duration
    s = speed * (t - t_cpa)                       # along-track coordinate, 0 at CPA
    pos = (
        float(cfg.cpa_m) * n_right[None, :]
        + s[:, None] * e_along[None, :]
        + float(cfg.altitude_m) * up[None, :]
    )
    vel = np.tile(speed * e_along, (n, 1))

    roll, pitch, yaw = _manoeuvre_profile(t, cfg, cfg.heading_deg)
    segment = (t >= cal_duration).astype(np.int8)

    # Turbulence on the survey leg.  Without it the attitude is constant, the
    # Tolles-Lawson interference is constant, and a linear detrend removes it - which
    # would make the compensation module look useless for the wrong reason.
    if cfg.turbulence_deg > 0.0:
        tt = t - cal_duration
        active = segment == 1
        for index, (period, weight) in enumerate(((9.0, 0.60), (3.7, 0.30), (1.3, 0.10))):
            phase = 1.7 + 2.1 * index
            roll = roll + active * cfg.turbulence_deg * weight * np.sin(
                2.0 * np.pi * tt / period + phase
            )
            pitch = pitch + active * cfg.turbulence_deg * weight * np.cos(
                2.0 * np.pi * tt / (period * 1.3) + phase * 1.6
            )

    r_bn = frames.dcm_ned_from_body(np.deg2rad(yaw), np.deg2rad(pitch), np.deg2rad(roll))
    target = np.array([0.0, 0.0, -float(target_depth_m)])

    vertical = float(cfg.altitude_m) + float(target_depth_m)
    r_cpa = float(np.hypot(cfg.cpa_m, vertical))
    tau = r_cpa / speed if speed > 0 else float("inf")

    return Trajectory(
        t=t,
        pos_enu=pos,
        vel_enu=vel,
        roll_deg=roll,
        pitch_deg=pitch,
        yaw_deg=yaw,
        segment=segment,
        r_body_from_ned=r_bn,
        target_enu=target,
        t_cpa=t_cpa,
        r_cpa=r_cpa,
        tau=tau,
        cpa_horizontal=float(cfg.cpa_m),
        meta={
            "leg_length_m": leg_length,
            "leg_duration_s": leg_duration,
            "calibration_duration_s": cal_duration,
            "vertical_separation_m": vertical,
            "ground_track_straight_during_calibration": True,
        },
    )
