"""Sensor noise source (white, per axis, body frame)."""

from __future__ import annotations

import numpy as np

from ..core.config import SensorConfig
from ..core.rng import stream
from .base import FieldSource, SceneContext

__all__ = ["SensorNoise"]


class SensorNoise(FieldSource):
    """Gaussian white noise with the configured per-sample standard deviation."""

    frame = "body"
    name = "sensor_noise"

    def __init__(self, cfg: SensorConfig, seed: int = 0):
        self.cfg = cfg
        self.seed = seed

    def field(self, ctx: SceneContext) -> np.ndarray:
        sigma = float(self.cfg.noise_std_nt) * 1e-9
        if sigma <= 0.0:
            return np.zeros((ctx.n, 3))
        rng = stream(self.seed, "sensor_noise")
        return self._check(rng.normal(scale=sigma, size=(ctx.n, 3)), ctx)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "frame": self.frame,
            "noise_std_nt": self.cfg.noise_std_nt,
        }
