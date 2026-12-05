"""Multi-dipole (equivalent source) model for a distributed body.

Used when the stand-off is comparable to the body length, and as the ``legacy``
building block.  Dipoles are spread uniformly over the **full** length (the old
MATLAB code passed the half-axis, shrinking the modelled body by a factor of two).
"""

from __future__ import annotations

import numpy as np

from .target_dipole import dipole_field

__all__ = ["array_field"]


def array_field(
    points: np.ndarray,
    moment: np.ndarray,
    length_m: float,
    n_dipoles: int,
    axis_enu: np.ndarray,
) -> np.ndarray:
    """Superpose ``n_dipoles`` equal moments spread along ``axis_enu``.

    Parameters
    ----------
    points : (N, 3) observation points relative to the array centre, metres.
    moment : (3,) total moment, A.m^2.
    length_m : float, full length over which the moment is spread.
    n_dipoles : int, number of sources.
    axis_enu : (3,) unit vector of the distribution axis.
    """
    n = int(max(n_dipoles, 1))
    m = np.asarray(moment, dtype=float)
    axis = np.asarray(axis_enu, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("axis must be non-zero")
    axis = axis / norm

    if n == 1:
        positions = np.zeros((1, 3))
    else:
        offsets = np.linspace(-0.5 * length_m, 0.5 * length_m, n)
        positions = offsets[:, None] * axis[None, :]

    total = np.zeros_like(points, dtype=float)
    for centre in positions:
        total += dipole_field(points - centre[None, :], m / n)
    return total
