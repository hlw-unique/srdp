"""Tri-axial magnetometer model: mounting misalignment, scale, bias, bandwidth,
quantisation.

The noise itself is a separate :class:`~srdp_mag.sources.sensor_noise.SensorNoise`
source so that it can be accounted for explicitly when computing the SNR.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..core import frames
from ..core.config import SensorConfig

__all__ = ["SensorModel", "total_intensity"]


def total_intensity(b_any: np.ndarray) -> np.ndarray:
    """|B| along the last axis."""
    return np.linalg.norm(np.asarray(b_any, dtype=float), axis=-1)


class SensorModel:
    """Systematic errors of the magnetometer plus its analogue bandwidth."""

    def __init__(self, cfg: SensorConfig):
        self.cfg = cfg
        a, b, c = np.deg2rad(cfg.misalignment_deg)
        self.r_sensor_from_body = frames.dcm_body_from_ned(c, b, a)[0]  # small angles
        self.scale = np.asarray(cfg.scale_error, dtype=float)
        self.bias = np.asarray(cfg.bias_nt, dtype=float) * 1e-9
        self.quantum = float(cfg.quantisation_nt) * 1e-9

    def apply(self, b_body: np.ndarray, sample_rate_hz: float) -> np.ndarray:
        """Map an ideal body-frame field to the recorded sensor output [T]."""
        b = np.asarray(b_body, dtype=float)
        out = np.einsum("ij,nj->ni", self.r_sensor_from_body, b)
        out = out * self.scale[None, :] + self.bias[None, :]

        cutoff = float(self.cfg.bandwidth_hz)
        nyquist = 0.5 * sample_rate_hz
        if 0.0 < cutoff < nyquist and len(out) > 12:
            sos = butter(4, cutoff / nyquist, btype="low", output="sos")
            out = sosfiltfilt(sos, out, axis=0)

        if self.quantum > 0.0:
            out = np.round(out / self.quantum) * self.quantum
        return out

    def describe(self) -> dict:
        return {
            "noise_std_nt": self.cfg.noise_std_nt,
            "bandwidth_hz": self.cfg.bandwidth_hz,
            "quantisation_nt": self.cfg.quantisation_nt,
            "misalignment_deg": self.cfg.misalignment_deg,
            "bias_nt": self.cfg.bias_nt,
            "scale_error": self.cfg.scale_error,
        }
