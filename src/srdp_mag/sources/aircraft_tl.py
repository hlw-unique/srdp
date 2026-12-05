"""Tolles-Lawson aircraft interference, generated in the body frame.

The canonical vector form is

    b_ac(t) = a + M_i @ B_body(t) + M_e @ dB_body/dt

with ``a`` in tesla, ``M_i`` dimensionless and ``M_e`` in seconds.  Projecting it
onto the *measured* field direction (``b_ac . u_hat``) reproduces the classical
scalar model, whose 16 identifiable terms are 3 permanent + 5 induced + 8 eddy.

The eddy term needs the time derivative of the field **in the body frame**, which is
what a real compensation flight differentiates after low-pass filtering.  The legacy
MATLAB code instead multiplied the field itself (not its derivative), which made the
eddy columns exactly collinear with the induced ones and the design matrix rank
deficient by three.  That is fixed here.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ..core.config import AircraftConfig
from .base import FieldSource, SceneContext

__all__ = ["AircraftTL", "causal_derivative"]

_LEGACY = {
    "permanent": [150.0, 80.0, 120.0],
    "induced": [[0.05, 0.02, 0.01], [0.02, 0.04, 0.01], [0.01, 0.02, 0.03]],
    "eddy": [[0.001, 0.0, 0.0], [0.0, 0.0005, 0.0], [0.0, 0.0, 0.0008]],
}


def causal_derivative(
    values: np.ndarray, dt: float, tau_s: float = 0.0
) -> np.ndarray:
    """Band-limited causal derivative along axis 0.

    A first-order low-pass with time constant ``tau_s`` is applied first (this is the
    "lapse" of a real fluxgate plus the analogue anti-alias filter), then a central
    difference is taken.
    """
    x = np.asarray(values, dtype=float)
    if tau_s > 0.0:
        alpha = dt / (tau_s + dt)
        b = np.array([alpha, 0.0])
        a = np.array([1.0, alpha - 1.0])
        zi = np.zeros((1, x.shape[1]))
        x, _ = lfilter(b, a, x, axis=0, zi=zi)
    if x.shape[0] < 3:
        return np.gradient(x, dt, axis=0) if x.shape[0] > 1 else np.zeros_like(x)
    out = np.empty_like(x)
    out[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
    out[0] = (x[1] - x[0]) / dt
    out[-1] = (x[-1] - x[-2]) / dt
    return out


class AircraftTL(FieldSource):
    """Aircraft permanent + induced + eddy interference."""

    frame = "body"
    name = "aircraft_tl"

    def __init__(self, cfg: AircraftConfig):
        self.cfg = cfg
        if cfg.preset == "zero":
            permanent = np.zeros(3)
            induced = np.zeros((3, 3))
            eddy = np.zeros((3, 3))
        elif cfg.preset == "legacy":
            permanent = np.array(_LEGACY["permanent"], dtype=float)
            induced = np.array(_LEGACY["induced"], dtype=float)
            eddy = np.array(_LEGACY["eddy"], dtype=float)
        else:  # "realistic" and "custom" both read the numeric fields
            permanent = np.array(cfg.permanent_nt, dtype=float)
            induced = np.array(cfg.induced, dtype=float)
            eddy = np.array(cfg.eddy, dtype=float)
        self.permanent_nt = permanent
        self.induced = induced
        self.eddy = eddy

    def field(self, ctx: SceneContext) -> np.ndarray:
        b_body = np.asarray(ctx.b_earth_body, dtype=float)
        dt = float(ctx.t[1] - ctx.t[0]) if len(ctx.t) > 1 else 1.0
        dbdt = causal_derivative(b_body, dt, self.cfg.eddy_lag_s)

        interference = (
            (self.permanent_nt * 1e-9)[None, :]
            + b_body @ self.induced.T
            + dbdt @ self.eddy.T
        )
        return self._check(interference, ctx)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "frame": self.frame,
            "preset": self.cfg.preset,
            "eddy_lag_s": self.cfg.eddy_lag_s,
            "permanent_nt": self.permanent_nt.tolist(),
            "induced": self.induced.tolist(),
            "eddy_s": self.eddy.tolist(),
            "note": "b_ac = a + M_i B_body + M_e dB/dt (vector TL); "
            "projection onto u_hat gives the scalar 16-term model",
        }
