"""Uniformly magnetised ellipsoid: demagnetisation tensor and exterior field.

Two things live here:

* :func:`demag_tensor` - the Osborn (1945) integral, giving the exact demagnetising
  factors of a tri-axial ellipsoid.  This is what turns "a steel box in a 50 uT
  field" into a physically sensible magnetic moment: demagnetisation suppresses the
  induced moment by a factor of tens.
* :func:`ellipsoid_field` - the exterior field obtained by superposing the dipoles of
  a dense interior grid.  It converges to the true field of a uniformly magnetised
  body and is used to quantify how far the point-dipole approximation is off.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from ..core.constants import MU0_4PI

__all__ = ["demag_tensor", "induced_moment", "ellipsoid_field", "ellipsoid_nodes"]


def demag_tensor(semi_axes: np.ndarray) -> np.ndarray:
    """Osborn demagnetising tensor (diagonal, trace 1) for a tri-axial ellipsoid.

    ``N_a = (abc/2) * int_0^inf ds / [(a^2+s) sqrt((a^2+s)(b^2+s)(c^2+s))]``
    """
    a, b, c = (float(x) for x in np.asarray(semi_axes, dtype=float))
    if a <= 0 or b <= 0 or c <= 0:
        raise ValueError("semi-axes must be positive")

    def integrand(s: float, axis: int) -> float:
        sa, sb, sc = a * a + s, b * b + s, c * c + s
        denom = (sa, sb, sc)[axis] * np.sqrt(sa * sb * sc)
        return 1.0 / denom

    factor = a * b * c / 2.0
    values = [
        factor * quad(lambda s, i=i: integrand(s, i), 0.0, np.inf, limit=200)[0]
        for i in range(3)
    ]
    n = np.array(values)
    return np.diag(n / n.sum())


def induced_moment(
    semi_axes: np.ndarray, volume_m3: float, susceptibility: float, field_local: np.ndarray
) -> np.ndarray:
    """Induced moment of an ellipsoid in an applied field, demagnetisation included.

    ``M = chi (I + chi N)^-1 H0``, ``m = V M``.
    """
    n = demag_tensor(semi_axes)
    h0 = np.asarray(field_local, dtype=float) / (4.0 * np.pi * 1e-7)
    m_matrix = susceptibility * np.linalg.inv(np.eye(3) + susceptibility * n)
    return volume_m3 * (m_matrix @ h0)


def ellipsoid_nodes(
    semi_axes: np.ndarray, n_per_axis: int = 14
) -> tuple[np.ndarray, np.ndarray]:
    """Interior nodes and volume weights filling the ellipsoid.

    The weights are renormalised so that ``sum(weights)`` equals the exact ellipsoid
    volume.  Without that, a systematic O(1/n^2) error in the total moment remains
    visible in the far field, where the field is entirely determined by the moment.
    """
    a, b, c = (float(x) for x in np.asarray(semi_axes, dtype=float))
    n = max(int(n_per_axis), 4)
    grid = (np.arange(n) + 0.5) * 2.0 / n - 1.0
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    keep = x**2 + y**2 + z**2 <= 1.0
    nodes = np.column_stack([x[keep] * a, y[keep] * b, z[keep] * c])
    weights = np.full(len(nodes), (2.0 / n) ** 3 * a * b * c)
    exact_volume = (4.0 / 3.0) * np.pi * a * b * c
    weights *= exact_volume / weights.sum()
    return nodes, weights


def ellipsoid_field(
    points: np.ndarray,
    m_local: np.ndarray,
    semi_axes: np.ndarray,
    *,
    n_per_axis: int = 14,
    chunk: int = 2048,
) -> np.ndarray:
    """Exterior field [T] of a uniformly magnetised ellipsoid centred at the origin.

    Parameters are expressed in the ellipsoid's principal axes; ``m_local`` is the
    total moment (A.m^2).  The field is obtained by quadrature over the interior,
    which is exact in the limit of a fine grid.
    """
    pts = np.asarray(points, dtype=float)
    nodes, weights = ellipsoid_nodes(semi_axes, n_per_axis)
    volume = (4.0 / 3.0) * np.pi * float(np.prod(semi_axes))
    magnetisation = np.asarray(m_local, dtype=float) / volume  # M = m / V

    out = np.empty_like(pts)
    for start in range(0, len(pts), chunk):
        block = pts[start : start + chunk]
        r = block[:, None, :] - nodes[None, :, :]
        radius = np.linalg.norm(r, axis=2)
        radius = np.maximum(radius, 1e-6)
        dot = np.einsum("ijk,k->ij", r, magnetisation)
        term = (
            3.0 * dot[:, :, None] * r / radius[:, :, None] ** 5
            - magnetisation[None, None, :] / radius[:, :, None] ** 3
        )
        out[start : start + chunk] = MU0_4PI * np.einsum("j,ijk->ik", weights, term)
    return out
