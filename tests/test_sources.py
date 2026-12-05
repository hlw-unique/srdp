"""Physical sources: dipole, demagnetisation, ellipsoid, TL, waves."""

from __future__ import annotations

import numpy as np
import pytest

from srdp_mag.core.config import (
    AircraftConfig,
    GeomagConfig,
    SceneConfig,
    TargetConfig,
    WaveConfig,
)
from srdp_mag.sources.target_dipole import dipole_field
from srdp_mag.sources.target_ellipsoid import demag_tensor, ellipsoid_field


def test_demag_factors_of_a_sphere_are_thirds():
    n = demag_tensor(np.array([1.0, 1.0, 1.0]))
    assert np.allclose(np.diag(n), np.full(3, 1 / 3), atol=1e-6)


def test_demag_factors_of_a_prolate_ellipsoid():
    # 20 x 10 x 10 m -> semi-axes 10, 5, 5; Osborn integral values
    n = np.diag(demag_tensor(np.array([10.0, 5.0, 5.0])))
    assert np.isclose(n.sum(), 1.0, atol=1e-9)
    assert np.isclose(n[0], 0.174, atol=0.005)
    assert np.isclose(n[1], 0.413, atol=0.005)
    assert np.isclose(n[1], n[2], atol=1e-9)


def test_dipole_field_matches_closed_form():
    m = np.array([3.0, -2.0, 5.0])
    r = np.array([[10.0, 0.0, 0.0]])
    b = dipole_field(r, m)
    expected = 1e-7 * (3 * (m @ r[0]) * r[0] / np.linalg.norm(r[0]) ** 5 - m / np.linalg.norm(r[0]) ** 3)
    assert np.allclose(b[0], expected)


def test_ellipsoid_approaches_dipole_far_away():
    axes = np.array([10.0, 5.0, 5.0])
    volume = 4 / 3 * np.pi * np.prod(axes)
    m_local = np.array([0.0, 0.0, 1e5])
    for ratio, tolerance in ((4.0, 0.04), (8.0, 0.01), (30.0, 0.002)):
        points = np.array([[0.0, 0.0, ratio * axes[0]]])
        exact = ellipsoid_field(points, m_local, axes, n_per_axis=16)
        dipole = dipole_field(points, m_local)
        error = np.linalg.norm(exact - dipole) / np.linalg.norm(exact)
        assert error < tolerance, f"ratio {ratio}: error {error:.4f}"
    assert volume > 0


def test_ellipsoid_is_wrong_close_in():
    """The point dipole must NOT be trusted in the near field - this is why the
    automatic model selector exists."""
    axes = np.array([10.0, 5.0, 5.0])
    m_local = np.array([0.0, 0.0, 1e5])
    points = np.array([[0.0, 0.0, 1.5 * axes[0]]])
    exact = ellipsoid_field(points, m_local, axes, n_per_axis=16)
    dipole = dipole_field(points, m_local)
    error = np.linalg.norm(exact - dipole) / np.linalg.norm(exact)
    assert error > 0.10


def test_induced_moment_is_demagnetisation_limited():
    from srdp_mag.sources.target_ellipsoid import induced_moment

    axes = np.array([10.0, 5.0, 5.0])
    volume = 1e3
    field = np.array([0.0, 0.0, 50e-6])
    chi = 300.0
    m = induced_moment(axes, volume, chi, field)
    m_free = chi * volume * field / (4 * np.pi * 1e-7)
    assert np.linalg.norm(m) < 0.05 * np.linalg.norm(m_free)


def test_target_moment_scales_with_susceptibility_and_volume():
    from srdp_mag.sources.target import TargetModel

    geomag = GeomagConfig()
    base = TargetConfig(remanence_q=0.0, remanence_direction="induced")
    small = TargetModel(base, geomag, seed=1)
    bigger = TargetModel(base.model_copy(update={"susceptibility": 600.0}), geomag, seed=1)
    assert np.linalg.norm(bigger.moment_enu) > np.linalg.norm(small.moment_enu)


def test_target_peak_anomaly_is_in_the_expected_nt_range():
    from srdp_mag.sim.scene import Scene

    scene = Scene(SceneConfig()).run()
    peak_nt = scene.truth["dt_target_peak_nt"]
    assert 0.05 < peak_nt < 50.0, peak_nt
    assert scene.truth["target_mode"] == "dipole"


def test_aircraft_tl_eddy_term_is_not_collinear():
    """The legacy bug: the 'eddy' column was the field itself, so it duplicated the
    induced column and the fit was rank deficient.  Differentiate and check rank."""
    from srdp_mag.sources.aircraft_tl import AircraftTL, causal_derivative

    rng = np.random.default_rng(0)
    n = 400
    b = np.cumsum(rng.normal(scale=1e-9, size=(n, 3)), axis=0)
    dbdt = causal_derivative(b, 0.1, 1.0)
    design = np.column_stack([np.ones(n), b, dbdt])
    # the derivative columns must carry information the field columns do not
    assert np.linalg.matrix_rank(design) >= 6
    assert not np.allclose(dbdt, b)

    cfg = AircraftConfig()
    model = AircraftTL(cfg)
    assert model.permanent_nt.shape == (3,)


def test_wave_attenuation_follows_exp_minus_kz():
    from srdp_mag.sources.base import SceneContext
    from srdp_mag.sources.ocean_wave import WaveModel

    cfg = WaveConfig(
        wind_speed_m_s=12.0,
        swell_amplitude_m=0.0,
        n_omega=12,
        n_theta=4,
        f_min_hz=0.05,
        f_max_hz=0.09,
    )
    geomag = GeomagConfig()
    model = WaveModel(cfg, geomag, seed=3)
    t = np.arange(600) * 0.1
    base = dict(
        t=t,
        pos_enu=np.zeros((len(t), 3)),
        vel_enu=np.zeros((len(t), 3)),
        r_body_from_ned=np.repeat(np.eye(3)[None, :, :], len(t), axis=0),
        b_earth_enu=np.tile(_b0_enu(geomag)[None, :], (len(t), 1)),
        b_earth_body=np.tile(_b0_enu(geomag)[None, :], (len(t), 1)),
        target_enu=np.zeros(3),
    )
    low = SceneContext(**{**base, "pos_enu": np.tile(np.array([0.0, 0.0, 100.0]), (len(t), 1))})
    high = SceneContext(**{**base, "pos_enu": np.tile(np.array([0.0, 0.0, 200.0]), (len(t), 1))})
    rms_low = np.sqrt(np.mean(np.sum(model.field(low) ** 2, axis=1)))
    rms_high = np.sqrt(np.mean(np.sum(model.field(high) ** 2, axis=1)))
    assert rms_low > rms_high > 0

    # the ratio must be bounded by exp(-k_min * dz) and exp(-k_max * dz)
    k = model.k
    ratio = rms_high / rms_low
    assert np.exp(-k.max() * 100) * 0.5 < ratio < np.exp(-k.min() * 100) * 2.0


def test_wave_scalar_projection_matches_geometry():
    from srdp_mag.sources.base import SceneContext
    from srdp_mag.sources.ocean_wave import WaveModel

    cfg = WaveConfig(wind_speed_m_s=12.0, swell_amplitude_m=0.0, n_omega=8, n_theta=3)
    geomag = GeomagConfig()
    model = WaveModel(cfg, geomag, seed=5)
    t = np.arange(2000) * 0.05
    b0 = _b0_enu(geomag)
    ctx = SceneContext(
        t=t,
        pos_enu=np.tile(np.array([0.0, 0.0, 50.0]), (len(t), 1)),
        vel_enu=np.zeros((len(t), 3)),
        r_body_from_ned=np.repeat(np.eye(3)[None], len(t), axis=0),
        b_earth_enu=np.tile(b0[None, :], (len(t), 1)),
        b_earth_body=np.tile(b0[None, :], (len(t), 1)),
        target_enu=np.zeros(3),
    )
    field = model.field(ctx)
    proj = field @ (b0 / np.linalg.norm(b0))
    rms = np.sqrt(np.mean(np.sum(field**2, axis=1)))
    assert np.sqrt(np.mean(proj**2)) <= rms * 1.01
    assert rms > 0.0


def _b0_enu(geomag: GeomagConfig) -> np.ndarray:
    from srdp_mag.core import frames

    return frames.dcm_enu_from_ned() @ frames.field_from_elements(
        geomag.total_field_nt * 1e-9,
        np.deg2rad(geomag.inclination_deg),
        np.deg2rad(geomag.declination_deg),
    )
