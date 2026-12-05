"""Magnetic dipole field and scalar (total-field) anomaly.

The dipole is the far-field limit of any localised magnetised body and, for
``r / a > 2.5``, is accurate to a few percent for the objects considered here.
"""

from __future__ import annotations

import numpy as np

from ..core.constants import MU0_4PI

__all__ = ["dipole_field", "scalar_anomaly", "scalar_anomaly_from_field"]


def dipole_field(points: np.ndarray, moment: np.ndarray) -> np.ndarray:
    """Field of a point dipole.

    Parameters
    ----------
    points : (N, 3) array
        Observation points **relative to the dipole**, metres.
    moment : (3,) array
        Magnetic moment, A.m^2.

    Returns
    -------
    (N, 3) array in tesla.
    """
    r = np.asarray(points, dtype=float)
    m = np.asarray(moment, dtype=float)
    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    if m.shape != (3,):
        raise ValueError("moment must be (3,)")
    radius = np.linalg.norm(r, axis=1)
    if np.any(radius == 0.0):
        raise ValueError("observation point coincides with the dipole")
    dot = r @ m
    return MU0_4PI * (
        3.0 * dot[:, None] * r / radius[:, None] ** 5 - m[None, :] / radius[:, None] ** 3
    )


def scalar_anomaly(field: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Total-field anomaly ``dT = b . b0_hat`` for a small perturbation.

    Valid whenever ``|b| << |B0|``, which holds by many orders of magnitude here.
    """
    b = np.asarray(field, dtype=float)
    d = np.asarray(direction, dtype=float)
    return b @ d


def scalar_anomaly_from_field(total: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Exact scalar anomaly ``|B0 + b| - |B0|`` (used for verification)."""
    t = np.asarray(total, dtype=float)
    r = np.asarray(reference, dtype=float)
    return np.linalg.norm(t, axis=-1) - np.linalg.norm(r, axis=-1)
