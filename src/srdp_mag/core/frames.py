"""Coordinate frames and attitude conventions.

The whole library uses exactly four frames.  They are defined here once and
nowhere else:

    ENU   world tangent frame   x=East  y=North  z=Up        (trajectory, maps)
    NED   geophysical frame     x=North y=East   z=Down      (geomagnetic elements)
    BODY  aircraft frame (FRD)  x=Forward y=Right z=Down     (TL interference)
    SENSOR  BODY rotated by a mounting misalignment          (magnetometer)

Attitude: yaw psi, pitch theta, roll phi, applied **ZYX intrinsic**, i.e.

    R_ned_from_body = Rz(psi) @ Ry(theta) @ Rx(phi)

with yaw measured from North, positive clockwise (towards East); pitch positive
nose-up; roll positive right-wing-down.

Geomagnetic elements: total field F, inclination I (positive *downwards*),
declination D (positive *eastwards*):

    B_ned = F * [cos I cos D, cos I sin D, sin I]
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "dcm_enu_from_ned",
    "dcm_ned_from_enu",
    "dcm_body_from_ned",
    "dcm_ned_from_body",
    "dcm_enu_from_body",
    "field_from_elements",
    "elements_from_field",
    "rotate_ned_to_body",
    "rotate_earth_to_body",
    "unit",
]

#: NED <- ENU :  N = y_enu, E = x_enu, D = -z_enu
_R_NED_ENU = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)


def dcm_enu_from_ned() -> np.ndarray:
    """Return the 3x3 matrix mapping a NED vector to ENU."""
    return _R_NED_ENU.T.copy()


def dcm_ned_from_enu() -> np.ndarray:
    """Return the 3x3 matrix mapping an ENU vector to NED."""
    return _R_NED_ENU.copy()


def _rot_z(psi: np.ndarray) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    out = np.zeros(psi.shape + (3, 3))
    out[..., 0, 0] = c
    out[..., 0, 1] = -s
    out[..., 1, 0] = s
    out[..., 1, 1] = c
    out[..., 2, 2] = 1.0
    return out


def _rot_y(theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    out = np.zeros(theta.shape + (3, 3))
    out[..., 0, 0] = c
    out[..., 0, 2] = s
    out[..., 1, 1] = 1.0
    out[..., 2, 0] = -s
    out[..., 2, 2] = c
    return out


def _rot_x(phi: np.ndarray) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    out = np.zeros(phi.shape + (3, 3))
    out[..., 0, 0] = 1.0
    out[..., 1, 1] = c
    out[..., 1, 2] = -s
    out[..., 2, 1] = s
    out[..., 2, 2] = c
    return out


def dcm_body_from_ned(yaw, pitch, roll) -> np.ndarray:
    """Return R_ned_from_body (body -> NED) for ZYX Euler angles [rad].

    Accepts scalars or arrays; output shape is ``(... , 3, 3)``.
    """
    psi = np.atleast_1d(np.asarray(yaw, dtype=float))
    theta = np.atleast_1d(np.asarray(pitch, dtype=float))
    phi = np.atleast_1d(np.asarray(roll, dtype=float))
    psi, theta, phi = np.broadcast_arrays(psi, theta, phi)
    return _rot_z(psi) @ _rot_y(theta) @ _rot_x(phi)


def dcm_ned_from_body(yaw, pitch, roll) -> np.ndarray:
    """Return R_body_from_ned (NED -> body), i.e. the transpose of the above."""
    return np.swapaxes(dcm_body_from_ned(yaw, pitch, roll), -1, -2)


def dcm_enu_from_body(yaw, pitch, roll) -> np.ndarray:
    """Return R_enu_from_body = R_enu_from_ned @ R_ned_from_body."""
    r_nb = dcm_body_from_ned(yaw, pitch, roll)
    return dcm_enu_from_ned() @ r_nb


def rotate_ned_to_body(vectors_ned: np.ndarray, r_body_from_ned: np.ndarray) -> np.ndarray:
    """Rotate ``(..., 3)`` NED vectors into the body frame."""
    return np.einsum("...ij,...j->...i", r_body_from_ned, vectors_ned)


def rotate_earth_to_body(vectors_enu: np.ndarray, r_body_from_ned: np.ndarray) -> np.ndarray:
    """Rotate ``(..., 3)`` ENU vectors into the body frame."""
    v_ned = vectors_enu @ dcm_enu_from_ned().T
    return rotate_ned_to_body(v_ned, r_body_from_ned)


def field_from_elements(total_field_t, inclination_rad, declination_rad) -> np.ndarray:
    """NED magnetic field vector from F, I, D."""
    ci = np.cos(inclination_rad)
    return np.asarray(total_field_t) * np.array(
        [ci * np.cos(declination_rad), ci * np.sin(declination_rad), np.sin(inclination_rad)]
    )


def elements_from_field(field_ned: np.ndarray) -> tuple[float, float, float]:
    """Return (F, I, D) in tesla/radian from an NED field vector."""
    b = np.asarray(field_ned, dtype=float)
    total = float(np.linalg.norm(b))
    if total == 0.0:
        raise ValueError("zero field has no inclination/declination")
    inclination = float(np.arctan2(b[2], np.hypot(b[0], b[1])))
    declination = float(np.arctan2(b[1], b[0]))
    return total, inclination, declination


def unit(vector: np.ndarray) -> np.ndarray:
    """Return the unit vector, raising on zero length."""
    v = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(v)
    if norm == 0.0:
        raise ValueError("cannot normalise a zero vector")
    return v / norm
