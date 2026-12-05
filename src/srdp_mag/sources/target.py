"""The target: a ferrous body on the seabed.

Moment derivation (this is the physically meaningful part)
----------------------------------------------------------
1. The body is a box ``L x W x H`` occupying an effective steel volume
   ``V_eff = steel_fraction * L*W*H``.  A hollow 20 m structure is mostly air, which
   is why the effective magnetic volume is *not* the bounding volume.
2. Its demagnetising tensor is that of the inscribed ellipsoid (Osborn integral).
3. Induced moment: ``m_ind = V_eff * chi (I + chi N)^-1 H0`` - demagnetisation
   suppresses it by a factor of tens for steel.
4. Remanent moment: ``|m_rem| = Q * chi * |H0| * V_eff`` in an arbitrary direction
   (Q = Koenigsberger ratio).  For steel a modest Q dominates the induced term.
5. The field model is chosen by ``R = vertical separation / L``:
   R > 2.5 dipole, 1 < R < 2.5 ellipsoid, R < 1 dipole array (the criterion from the
   project's own results document).
"""

from __future__ import annotations

import numpy as np

from ..core import frames
from ..core.config import GeomagConfig, TargetConfig
from ..core.constants import MU0, MU0_4PI
from ..core.rng import stream
from .base import FieldSource, SceneContext
from .target_array import array_field
from .target_dipole import dipole_field
from .target_ellipsoid import demag_tensor, ellipsoid_field, induced_moment

__all__ = ["TargetModel"]

#: stand-off thresholds from the project results document (R = z / L)
_R_DIPOLE = 2.5
_R_ARRAY = 1.0


def _local_frame(bearing_deg: float, dip_deg: float) -> np.ndarray:
    """Rows are the target's local axes expressed in ENU (long axis first)."""
    beta = np.deg2rad(bearing_deg)
    delta = np.deg2rad(dip_deg)
    long_axis = np.array(
        [np.sin(beta) * np.cos(delta), np.cos(beta) * np.cos(delta), -np.sin(delta)]
    )
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(up, long_axis)
    if np.linalg.norm(side) < 1e-9:
        side = np.array([1.0, 0.0, 0.0])
    side = side / np.linalg.norm(side)
    third = np.cross(long_axis, side)
    return np.vstack([long_axis, side, third])


class TargetModel(FieldSource):
    """Field of one static ferrous target, returned in ENU."""

    frame = "earth"
    name = "target"

    def __init__(self, cfg: TargetConfig, geomag: GeomagConfig, seed: int = 0):
        self.cfg = cfg
        self.semi_axes = np.array(
            [cfg.length_m / 2.0, cfg.width_m / 2.0, cfg.height_m / 2.0], dtype=float
        )
        self.volume_box = cfg.length_m * cfg.width_m * cfg.height_m
        self.volume_effective = self.volume_box * cfg.steel_fraction
        self.local_from_enu = _local_frame(cfg.long_axis_bearing_deg, cfg.long_axis_dip_deg)

        b_enu = frames.dcm_enu_from_ned() @ frames.field_from_elements(
            geomag.total_field_nt * 1e-9,
            np.deg2rad(geomag.inclination_deg),
            np.deg2rad(geomag.declination_deg),
        )
        b_local = self.local_from_enu @ b_enu
        self.field_local = b_local

        if cfg.moment_override_am2 is not None:
            total = float(cfg.moment_override_am2)
            direction = self._remanence_direction(seed)
            self.moment_local = total * direction
            self.moment_ind_local = np.zeros(3)
            self.moment_rem_local = self.moment_local.copy()
        else:
            m_ind = induced_moment(
                self.semi_axes, self.volume_effective, cfg.susceptibility, b_local
            )
            h0 = float(np.linalg.norm(b_local)) / MU0
            m_rem_magnitude = (
                cfg.remanence_q * cfg.susceptibility * h0 * self.volume_effective
            )
            m_rem = m_rem_magnitude * self._remanence_direction(seed)
            self.moment_ind_local = m_ind
            self.moment_rem_local = m_rem
            self.moment_local = m_ind + m_rem

        self.moment_enu = self.local_from_enu.T @ self.moment_local
        self.demag = np.diag(demag_tensor(self.semi_axes))
        #: research knob used by the SNR calibration; 1.0 keeps the physics intact
        self.moment_scale = 1.0
        self._vertical_ratio = float("nan")
        self._range_min = float("nan")
        self.mode = self.cfg.shape if cfg.shape != "auto" else "dipole"

    # ------------------------------------------------------------------ helpers
    def _remanence_direction(self, seed: int) -> np.ndarray:
        cfg = self.cfg
        if cfg.remanence_direction == "induced":
            direction = self.field_local / np.linalg.norm(self.field_local)
            return direction
        if cfg.remanence_direction == "long_axis":
            return np.array([1.0, 0.0, 0.0])
        rng = stream(seed, "target_remanence")
        v = rng.normal(size=3)
        return v / np.linalg.norm(v)

    def _resolve_mode(self, shape: str) -> str:
        if shape != "auto":
            return shape
        return "dipole"  # refined on the first call, when the separation is known

    def select_mode(self, vertical_separation_m: float) -> str:
        if self.cfg.shape != "auto":
            return self.cfg.shape
        ratio = vertical_separation_m / max(self.cfg.length_m, 1e-9)
        if ratio > _R_DIPOLE:
            return "dipole"
        if ratio > _R_ARRAY:
            return "ellipsoid"
        return "array"

    @property
    def stand_off_ratio(self) -> float:
        return self._vertical_ratio

    # ------------------------------------------------------------------- source
    def field(self, ctx: SceneContext) -> np.ndarray:
        rel_enu = ctx.pos_enu - ctx.target_enu[None, :]
        vertical = float(abs(ctx.target_enu[2])) + float(ctx.pos_enu[:, 2].mean())
        self._vertical_ratio = vertical / max(self.cfg.length_m, 1e-9)
        self._range_min = float(np.min(np.linalg.norm(rel_enu, axis=1)))
        mode = self.select_mode(vertical)
        moment = self.moment_enu * self.moment_scale

        if mode == "dipole":
            out = dipole_field(rel_enu, moment)
        elif mode == "ellipsoid":
            rel_local = rel_enu @ self.local_from_enu.T
            out_local = ellipsoid_field(rel_local, self.moment_local * self.moment_scale, self.semi_axes)
            out = out_local @ self.local_from_enu
        elif mode == "array":
            out = array_field(
                rel_enu,
                moment,
                self.cfg.length_m,
                self.cfg.n_array,
                self.local_from_enu[0],
            )
        elif mode == "legacy":
            out = self._legacy_field(rel_enu)
        else:  # pragma: no cover - Literal already restricts this
            raise ValueError(f"unknown target shape {mode!r}")
        return self._check(out, ctx)

    def _legacy_field(self, rel_enu: np.ndarray) -> np.ndarray:
        """Reproduce the old ``0.3 ellipsoid + 0.2 dipole + 0.5 array`` mixture."""
        weight = 1.0 - self.demag
        m_eff_local = self.moment_local * weight
        m_eff_enu = self.local_from_enu.T @ m_eff_local
        ellipsoid_like = dipole_field(rel_enu, m_eff_enu)
        single = dipole_field(rel_enu, self.moment_enu)
        array = array_field(
            rel_enu,
            self.moment_enu,
            self.semi_axes[0],  # historical half-axis-as-length convention
            self.cfg.n_array,
            self.local_from_enu[0],
        )
        return 0.3 * ellipsoid_like + 0.2 * single + 0.5 * array

    def scalar_anomaly(self, ctx: SceneContext) -> np.ndarray:
        """Total-field anomaly dT = b . b0_hat, in tesla."""
        b = self.field(ctx)
        b0 = ctx.b_earth_enu
        norm = np.linalg.norm(b0, axis=1, keepdims=True)
        return np.einsum("ij,ij->i", b, b0 / norm)

    def describe(self) -> dict:
        cfg = self.cfg
        return {
            "name": self.name,
            "frame": self.frame,
            "mode": self.mode,
            "stand_off_ratio": float(getattr(self, "_vertical_ratio", float("nan"))),
            "length_m": cfg.length_m,
            "width_m": cfg.width_m,
            "height_m": cfg.height_m,
            "volume_effective_m3": self.volume_effective,
            "susceptibility": cfg.susceptibility,
            "remanence_q": cfg.remanence_q,
            "demag_factors": self.demag.tolist(),
            "moment_induced_am2": float(np.linalg.norm(self.moment_ind_local)),
            "moment_remanent_am2": float(np.linalg.norm(self.moment_rem_local)),
            "moment_total_am2": float(np.linalg.norm(self.moment_enu)),
            "moment_enu": self.moment_enu.tolist(),
            "peak_dt_estimate_nt": float(
                2.0
                * MU0_4PI
                * np.linalg.norm(self.moment_enu)
                / max(self._range_min, 1e-9) ** 3
                * 1e9
            ),
        }
