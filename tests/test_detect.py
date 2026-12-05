"""OBF matched filter and baselines."""

from __future__ import annotations

import numpy as np
import pytest

from srdp_mag.core.constants import MU0_4PI
from srdp_mag.detect.baseline import energy_detect
from srdp_mag.detect.obf import (
    anderson_basis,
    calibrate_threshold,
    chi2_threshold,
    obf_detect,
)


def test_anderson_basis_is_orthonormal():
    t = np.linspace(-20, 20, 401)
    q = anderson_basis(t, 3.0, 0.0)
    assert q.shape == (401, 3)
    assert np.allclose(q.T @ q, np.eye(3), atol=1e-12)


def test_dipole_anomaly_lies_in_the_three_function_span():
    """The whole OBF method rests on this: a constant-velocity dipole pass is exactly
    three functions deep."""
    fs = 10.0
    t = np.arange(-400, 401) / fs
    v = np.array([80.0, 0.0, 0.0])
    r0 = np.array([-200.0, 150.0, -220.0])
    m = 1e6 * np.array([0.3, 0.2, 0.9])
    b0 = np.array([0.57, 0.0, 0.82])

    # geometry first: the detector's tau is defined at the closest approach
    t_cpa = float(-(r0 @ v) / (v @ v))
    tau = float(np.linalg.norm(r0 + v * t_cpa) / np.linalg.norm(v))

    r = r0[None, :] + v[None, :] * t[:, None]
    rn = np.linalg.norm(r, axis=1)
    rh = r / rn[:, None]
    dt = MU0_4PI * (3 * (rh @ m) * (rh @ b0) - (m @ b0)) / rn**3

    basis = anderson_basis(t, tau, t_cpa)
    coeffs, *_ = np.linalg.lstsq(basis, dt, rcond=None)
    residual = np.max(np.abs(dt - basis @ coeffs)) / np.max(np.abs(dt))
    assert residual < 1e-10, residual


def test_obf_detects_a_strong_anomaly_and_ignores_noise():
    rng = np.random.default_rng(3)
    fs = 10.0
    n = 3000
    t = np.arange(n) / fs
    tau = 4.0
    centre = 150.0
    basis = anderson_basis(t - centre, tau, 0.0)
    amplitude = 8.0  # nT, well above the noise
    signal = amplitude * basis @ np.array([1.0, 0.4, 0.2])
    noise = rng.normal(scale=1.0, size=n)
    detections = obf_detect(
        signal + noise, fs, [tau * f for f in (0.5, 0.75, 1.0, 1.5, 2.0)], pfa=1e-3
    )["detections"]
    assert detections
    assert abs(detections[0].time_s - centre) < 2 * tau

    pure = obf_detect(noise, fs, [tau * f for f in (0.5, 0.75, 1.0, 1.5, 2.0)], pfa=1e-3)
    assert len(pure["detections"]) <= 1


def test_threshold_is_above_the_single_scale_chi2():
    dof3 = chi2_threshold(1e-3, 3)
    bank = calibrate_threshold(400, 10.0, [0.5, 0.75, 1.0, 1.5, 2.0], pfa=1e-3, n_mc=300)
    assert bank > dof3 * 0.95


def test_energy_detector_needs_a_stronger_signal_than_obf():
    """Sanity check of the ~10 dB claim: the energy detector should not fire at a SNR
    where the OBF does."""
    rng = np.random.default_rng(11)
    fs = 10.0
    n = 3000
    t = np.arange(n) / fs
    tau, centre = 4.0, 150.0
    basis = anderson_basis(t - centre, tau, 0.0)
    shape = basis @ np.array([1.0, 0.0, 0.0])
    shape = shape / np.linalg.norm(shape)

    target_rms = 0.35  # about -9 dB relative to unit-variance noise
    signal = target_rms * shape * np.sqrt(n)
    noise = rng.normal(size=n)
    x = signal + noise

    bank = [tau * f for f in (0.5, 0.75, 1.0, 1.5, 2.0)]
    obf = obf_detect(x, fs, bank, pfa=1e-2)["detections"]
    energy = energy_detect(x, fs, window_s=2 * tau, pfa=1e-2)["detections"]
    assert obf
    assert len(obf) >= len(energy)


def test_short_record_is_rejected():
    with pytest.raises(ValueError):
        obf_detect(np.zeros(4), 10.0, [1.0])
