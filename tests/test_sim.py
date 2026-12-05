"""Scene composition, denoising and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from srdp_mag.core.config import SceneConfig
from srdp_mag.denoise.pipeline import run_denoise
from srdp_mag.sim.scene import Scene, snr_db


def test_scene_is_reproducible_for_a_fixed_seed():
    a = Scene(SceneConfig()).run()
    b = Scene(SceneConfig()).run()
    assert np.allclose(a.dt_measured, b.dt_measured)
    assert np.allclose(a.b_measured_body, b.b_measured_body)


def test_different_seeds_differ():
    a = Scene(SceneConfig()).run()
    b = Scene(SceneConfig(seed=999)).run()
    assert np.max(np.abs(a.dt["target"] - b.dt["target"])) > 0.0
    assert np.max(np.abs(a.b_measured_body - b.b_measured_body)) > 0.0


def test_component_magnitudes_are_physical():
    scene = Scene(SceneConfig()).run()
    rms = {k: float(np.sqrt(np.mean(v**2)) * 1e9) for k, v in scene.dt.items()}
    assert 500 < rms["aircraft_tl"] < 5000, rms
    assert rms["wave"] < 1.0, rms
    assert rms["sensor_noise"] < 0.5, rms
    assert 0.01 < rms["target"] < 20.0, rms
    assert scene.truth["target_mode"] == "dipole"


def test_snr_calibration_hits_the_requested_value():
    cfg = SceneConfig()
    cfg.snr.mode = "target_scale"
    cfg.snr.target_raw_db = -30.0
    scene = Scene(cfg).run()
    mask = scene.detection_window(4.0)
    achieved = snr_db(scene.dt, mask)
    assert abs(achieved - (-30.0)) < 0.5, achieved


def test_tl_compensation_reduces_residual_by_orders_of_magnitude():
    cfg = SceneConfig()
    scene = Scene(cfg).run()
    denoised = run_denoise(scene, cfg.denoise)
    tl_stage = next(s for s in denoised.stages if s["stage"] == "tl")
    assert tl_stage["improvement_ratio"] > 500
    assert tl_stage["residual_after_nt"] < 1.0
    assert denoised.snr_eff_db > denoised.snr_raw_db + 40


def test_diurnal_correction_recovers_the_truth():
    cfg = SceneConfig()
    cfg.diurnal.amplitude_nt = 60.0
    scene = Scene(cfg).run()
    denoised = run_denoise(scene, cfg.denoise)
    diurnal_stage = next(s for s in denoised.stages if s["stage"] == "diurnal")
    assert diurnal_stage["residual_rms_nt"] < 1.0


def test_denoise_without_tl_is_much_worse():
    cfg = SceneConfig()
    cfg.denoise.tl_enabled = False
    scene = Scene(cfg).run()
    denoised = run_denoise(scene, cfg.denoise)
    assert denoised.snr_eff_db < denoised.snr_raw_db + 5


def test_calibration_leg_is_required_for_tl():
    cfg = SceneConfig()
    cfg.trajectory.calibration.enabled = False
    cfg.denoise.tl_fit_source = "calibration"
    scene = Scene(cfg).run()
    with pytest.raises(ValueError):
        run_denoise(scene, cfg.denoise)


def test_legacy_target_mode_still_runs():
    cfg = SceneConfig()
    cfg.target.shape = "legacy"
    scene = Scene(cfg).run()
    assert np.all(np.isfinite(scene.dt["target"]))


def test_heavy_sea_increases_wave_noise():
    calm = SceneConfig()
    calm.wave.wind_speed_m_s = 4.0
    calm.wave.swell_amplitude_m = 0.05
    rough = SceneConfig()
    rough.wave.wind_speed_m_s = 20.0
    rough.wave.swell_amplitude_m = 1.5
    a = np.sqrt(np.mean(Scene(calm).run().dt["wave"] ** 2))
    b = np.sqrt(np.mean(Scene(rough).run().dt["wave"] ** 2))
    assert b > 5 * a
