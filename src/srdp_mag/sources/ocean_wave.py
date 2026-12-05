"""Ocean-wave induced magnetic field (Weaver 1965 / Longuet-Higgins 1956).

For a plane wave of amplitude ``a``, angular frequency ``omega`` and wavenumber
``k = omega^2/g`` in deep water, the low-magnetic-Reynolds-number solution gives the
total-field amplitude

    b_F = (mu0 * sigma * a * omega * F / (4k)) * G(theta, I) * exp(-k z)

with ``G = cos^2 I cos^2 theta + sin^2 I`` (``theta`` measured from magnetic north)
and ``z`` the height above the mean sea surface.  The vector field has magnitude
``(mu0 sigma a omega F / 4k) sqrt(G) e^{-kz}`` and its projection on ``B0`` gives
``b_F``.

Two points matter for a *moving* platform:

* the field is evaluated at ``(x(t), y(t), z)``, so the Doppler shift of an aircraft
  flying faster than the swell phase speed appears naturally (the apparent period of
  a 13 s swell seen from 80 m/s is about 4.4 s);
* the attenuation is ``exp(-k z)``, so at 150 m only long swell survives.

The surface elevation at the aircraft footprint is also returned; it is the
physically available reference for the adaptive (LMS) suppressor.
"""

from __future__ import annotations

import numpy as np

from ..core.config import GeomagConfig, WaveConfig
from ..core.constants import GRAVITY, MU0, PM_ALPHA, PM_BETA, SEAWATER_SIGMA
from ..core.rng import stream
from .base import FieldSource, SceneContext

__all__ = ["WaveModel", "pierson_moskowitz"]


def pierson_moskowitz(omega: np.ndarray, wind_speed: float) -> np.ndarray:
    """Pierson-Moskowitz frequency spectrum S(omega) [m^2 s]."""
    w = np.maximum(np.asarray(omega, dtype=float), 1e-6)
    return (
        PM_ALPHA
        * GRAVITY**2
        / w**5
        * np.exp(-PM_BETA * (GRAVITY / (max(wind_speed, 1e-3) * w)) ** 4)
    )


class WaveModel(FieldSource):
    """Sum of spectral components, evaluated along the flight track."""

    frame = "earth"
    name = "ocean_wave"

    def __init__(self, cfg: WaveConfig, geomag: GeomagConfig, seed: int = 0):
        self.cfg = cfg
        self.seed = seed
        self.total_field = geomag.total_field_nt * 1e-9
        self.inclination = np.deg2rad(geomag.inclination_deg)
        self.declination = np.deg2rad(geomag.declination_deg)

        rng = stream(seed, "ocean_wave")
        f = np.linspace(cfg.f_min_hz, cfg.f_max_hz, max(int(cfg.n_omega), 2))
        self.omega = 2.0 * np.pi * f
        self.domega = float(f[1] - f[0]) * 2.0 * np.pi

        half = np.pi
        theta = np.linspace(-half, half, max(int(cfg.n_theta), 1), endpoint=False) + (
            np.pi / max(int(cfg.n_theta), 1)
        )
        self.theta_rel = theta
        self.dtheta = 2.0 * np.pi / max(int(cfg.n_theta), 1)

        spread = np.cos(0.5 * theta) ** 4  # cos^{2s} with s = 2 (wind sea)
        spread = spread / (spread.sum() * self.dtheta)

        spectrum = pierson_moskowitz(self.omega, cfg.wind_speed_m_s)
        variance = spectrum * self.domega
        amp = np.sqrt(2.0 * np.maximum(variance[:, None] * spread[None, :], 0.0))
        self.amplitude = amp  # (n_omega, n_theta), metres
        self.k = self.omega**2 / GRAVITY
        self.phases = rng.uniform(0.0, 2.0 * np.pi, size=amp.shape)

        # One extra long-period swell component, not contained in the wind-sea
        # spectrum.  This is the only wave noise that survives to flight altitude.
        self.swell_amplitude = float(cfg.swell_amplitude_m)
        self.swell_omega = 2.0 * np.pi / max(cfg.swell_period_s, 1e-3)
        self.swell_k = self.swell_omega**2 / GRAVITY
        self.swell_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # ------------------------------------------------------------------ helpers
    def _bearing_deg(self) -> np.ndarray:
        return np.deg2rad(self.cfg.direction_deg) + self.theta_rel

    def _geometry(self, bearing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (G, direction unit vectors in ENU) for the given bearings."""
        theta_magnetic = bearing - self.declination
        g = np.cos(self.inclination) ** 2 * np.cos(theta_magnetic) ** 2 + np.sin(
            self.inclination
        ) ** 2
        g = np.clip(g, 0.0, 1.0)
        direction = np.column_stack(
            [np.sin(bearing), np.cos(bearing), np.zeros_like(bearing)]
        )
        return g, direction

    def _vector_polarisation(self, g: np.ndarray, direction: np.ndarray, b0_hat: np.ndarray) -> np.ndarray:
        """Unit vectors p with ``p . b0_hat = sqrt(G)``.

        The perpendicular part is taken along the wave direction projected off the
        field direction, which is the geometry that makes the scalar projection match
        Weaver's solution exactly.
        """
        sqrt_g = np.sqrt(g)[..., None]
        perp = direction - (direction @ b0_hat)[..., None] * b0_hat[None, :]
        norm = np.linalg.norm(perp, axis=-1, keepdims=True)
        degenerate = norm < 1e-9
        if np.any(degenerate):
            fallback = np.cross(b0_hat, np.array([0.0, 0.0, 1.0]))
            if np.linalg.norm(fallback) < 1e-9:
                fallback = np.array([1.0, 0.0, 0.0])
            fallback = fallback / np.linalg.norm(fallback)
            perp = np.where(degenerate, fallback, perp)
            norm = np.linalg.norm(perp, axis=-1, keepdims=True)
        perp = perp / np.maximum(norm, 1e-12)
        return sqrt_g * b0_hat[None, :] + np.sqrt(np.maximum(1.0 - g, 0.0))[..., None] * perp

    # ------------------------------------------------------------------- source
    def field(self, ctx: SceneContext) -> np.ndarray:
        if not self.cfg.enabled:
            return np.zeros((ctx.n, 3))
        out = np.zeros((ctx.n, 3))
        height = np.maximum(ctx.pos_enu[:, 2], 0.0)

        b0_hat = ctx.b_earth_enu.mean(axis=0)
        b0_hat = b0_hat / np.linalg.norm(b0_hat)

        bearings = self._bearing_deg()
        g, direction = self._geometry(bearings)
        n_omega, n_theta = self.amplitude.shape
        # one entry per (frequency, direction) pair, in C order - the same order as
        # the flattened amplitude array below
        g = np.tile(g, n_omega)
        direction = np.tile(direction, (n_omega, 1))
        polar = self._vector_polarisation(g, direction, b0_hat)

        x = ctx.pos_enu[:, 0]
        y = ctx.pos_enu[:, 1]
        t = ctx.t

        flat_amp = self.amplitude.reshape(-1)
        flat_k = np.repeat(self.k, n_theta)
        flat_omega = np.repeat(self.omega, n_theta)
        flat_phase = self.phases.reshape(-1)
        flat_polar = polar.reshape(-1, 3)
        flat_dir = direction.reshape(-1, 3)
        attenuation = np.exp(-flat_k[:, None] * height[None, :])
        scalar = MU0 * self.cfg.conductivity_s_m * self.total_field / (4.0 * flat_k)
        amplitude = scalar[:, None] * flat_amp[:, None] * flat_omega[:, None] * attenuation

        chunk = max(1, int(2_000_000 // max(len(t), 1)))
        for start in range(0, len(flat_amp), chunk):
            sl = slice(start, start + chunk)
            phase = (
                flat_k[sl, None] * (x[None, :] * flat_dir[sl, 0, None] + y[None, :] * flat_dir[sl, 1, None])
                - flat_omega[sl, None] * t[None, :]
                + flat_phase[sl, None]
            )
            out += (np.cos(phase) * amplitude[sl]).T @ flat_polar[sl]

        if self.swell_amplitude > 0.0:
            bearing = np.deg2rad(self.cfg.direction_deg)
            g_s, direction_s = self._geometry(np.array([bearing]))
            polar_s = self._vector_polarisation(g_s, direction_s, b0_hat)[0]
            attenuation = np.exp(-self.swell_k * height)
            amplitude = (
                MU0
                * self.cfg.conductivity_s_m
                * self.total_field
                / (4.0 * self.swell_k)
                * self.swell_amplitude
                * self.swell_omega
                * attenuation
            )
            phase = (
                self.swell_k * (x * direction_s[0, 0] + y * direction_s[0, 1])
                - self.swell_omega * t
                + self.swell_phase
            )
            out += (np.cos(phase) * amplitude)[:, None] * polar_s[None, :]

        return self._check(out * self.cfg.scale, ctx)

    def surface_height(self, ctx: SceneContext) -> np.ndarray:
        """Wave surface elevation at the aircraft footprint (LMS reference)."""
        if not self.cfg.enabled:
            return np.zeros(ctx.n)
        x, y, t = ctx.pos_enu[:, 0], ctx.pos_enu[:, 1], ctx.t
        bearings = self._bearing_deg()
        _, direction = self._geometry(bearings)
        flat_amp = self.amplitude.reshape(-1)
        flat_k = np.repeat(self.k, self.theta_rel.size)
        flat_omega = np.repeat(self.omega, self.theta_rel.size)
        flat_phase = self.phases.reshape(-1)
        flat_dir = np.tile(direction, (self.amplitude.shape[0], 1))

        eta = np.zeros_like(t)
        chunk = max(1, int(2_000_000 // max(len(t), 1)))
        for start in range(0, len(flat_amp), chunk):
            sl = slice(start, start + chunk)
            phase = (
                flat_k[sl, None] * (x[None, :] * flat_dir[sl, 0, None] + y[None, :] * flat_dir[sl, 1, None])
                - flat_omega[sl, None] * t[None, :]
                + flat_phase[sl, None]
            )
            eta += flat_amp[sl] @ np.cos(phase)

        if self.swell_amplitude > 0.0:
            bearing = np.deg2rad(self.cfg.direction_deg)
            _, direction_s = self._geometry(np.array([bearing]))
            phase = (
                self.swell_k * (x * direction_s[0, 0] + y * direction_s[0, 1])
                - self.swell_omega * t
                + self.swell_phase
            )
            eta += self.swell_amplitude * np.cos(phase)
        return eta

    def describe(self) -> dict:
        band = float(np.sqrt(np.sum(self.amplitude**2) / 2.0))
        return {
            "name": self.name,
            "frame": self.frame,
            "wind_speed_m_s": self.cfg.wind_speed_m_s,
            "spectrum": self.cfg.spectrum,
            "swell_amplitude_m": self.swell_amplitude,
            "swell_period_s": self.cfg.swell_period_s,
            "rms_surface_height_m": band,
            "note": "b_F = mu0 sigma a omega F /(4k) * G(theta,I) * exp(-kz); "
            "evaluated along the track, so Doppler is included",
        }
