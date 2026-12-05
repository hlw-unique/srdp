"""Regional geomagnetic field and direction cosines."""

from __future__ import annotations

import numpy as np

from ..core import frames
from ..core.config import GeomagConfig

__all__ = ["earth_field_ned", "earth_field_enu", "direction_cosines"]


def earth_field_ned(cfg: GeomagConfig, total_nt: float | None = None) -> np.ndarray:
    """Ambient field in NED [T]; ``total_nt`` overrides the configured intensity."""
    total = cfg.total_field_nt if total_nt is None else total_nt
    return frames.field_from_elements(
        total * 1e-9, np.deg2rad(cfg.inclination_deg), np.deg2rad(cfg.declination_deg)
    )


def earth_field_enu(cfg: GeomagConfig, total_nt: float | None = None) -> np.ndarray:
    """Ambient field in ENU [T]."""
    return frames.dcm_enu_from_ned() @ earth_field_ned(cfg, total_nt)


def direction_cosines(b_body: np.ndarray) -> np.ndarray:
    """Unit vector of the field in the body frame - the TL direction cosines.

    ``b_body`` has shape (..., 3); the result is normalised row-wise.
    """
    b = np.asarray(b_body, dtype=float)
    norm = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(norm == 0.0):
        raise ValueError("zero field has no direction cosines")
    return b / norm
