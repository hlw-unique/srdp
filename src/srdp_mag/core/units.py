"""Unit handling.

Every quantity inside the library is SI: tesla, metre, second, radian.
Conversion happens only at the I/O boundary (plots, CSV, UI, report tables).
"""

from __future__ import annotations

import numpy as np

NT = 1e-9  # tesla per nanotesla

__all__ = ["NT", "t_to_nt", "nt_to_t", "rad_to_deg", "deg_to_rad", "as_vector"]


def t_to_nt(value):
    """tesla -> nanotesla."""
    return np.asarray(value) * 1e9


def nt_to_t(value):
    """nanotesla -> tesla."""
    return np.asarray(value) * NT


def deg_to_rad(value):
    return np.deg2rad(value)


def rad_to_deg(value):
    return np.rad2deg(value)


def as_vector(value, name: str = "vector", *, size: int = 3) -> np.ndarray:
    """Return a float (3,) array or raise a readable error."""
    arr = np.asarray(value, dtype=float)
    if arr.shape != (size,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be {size} finite numbers, got shape {arr.shape}")
    return arr
