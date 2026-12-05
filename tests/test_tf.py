"""Time-frequency transforms and preprocessing."""

from __future__ import annotations

import numpy as np

from srdp_mag.detect.ml_tf.tf import (
    bandpass,
    compute_tf,
    prepare_record,
    robust_sigma,
    ssq_power,
    stft_power,
)


def _tone(fs=10.0, n=2048, f0=0.2):
    t = np.arange(n) / fs
    return np.sin(2.0 * np.pi * f0 * t)


def _band_fraction(power, freqs, f0, half_width=0.08):
    keep = np.abs(freqs - f0) <= half_width
    total = float(np.sum(power))
    return float(np.sum(power[keep]) / total) if total > 0 else 0.0


def test_sst_concentrates_a_tone_at_its_frequency():
    fs, f0 = 10.0, 0.2
    x = _tone(fs=fs, f0=f0)
    stft, f_stft, _ = stft_power(x, fs, nfft=256, hop=8)
    sst, f_sst, _ = ssq_power(x, fs, nfft=256, hop=8)
    assert stft.shape == sst.shape
    assert abs(float(f_sst[np.argmax(sst.mean(axis=1))]) - f0) < 0.05
    assert _band_fraction(sst, f_sst, f0) >= 0.9 * _band_fraction(stft, f_stft, f0)


def test_compute_tf_returns_finite_square_image():
    fs = 10.0
    x = _tone(fs=fs) + 0.05 * np.random.default_rng(0).standard_normal(2048)
    meta = {
        "nfft": 256,
        "hop": 8,
        "fmin_hz": 0.02,
        "fmax_hz": 1.0,
        "image_size": 128,
        "tf_method": "sst",
        "norm": "record_sigma",
        "bandpass_enabled": False,
        "bandpass_hz": [0.02, 0.6],
    }
    result = compute_tf(x, fs, meta)
    assert result.image.shape == (128, 128)
    assert np.all(np.isfinite(result.image))
    assert float(np.std(result.image)) > 0.0
    assert result.freqs_hz.shape == (128,)


def test_bandpass_removes_dc_and_keeps_tone():
    fs = 10.0
    x = 5.0 + _tone(fs=fs)
    filtered = bandpass(x, fs, 0.02, 0.6)
    assert abs(float(np.mean(filtered))) < 0.2 * 5.0
    assert float(np.std(filtered)) > 0.2


def test_robust_sigma_is_scale_aware():
    rng = np.random.default_rng(1)
    assert abs(robust_sigma(rng.normal(scale=2.0, size=5000)) - 2.0) < 0.2
    filtered, sigma = prepare_record(
        rng.normal(scale=0.5, size=2000),
        10.0,
        {"bandpass_enabled": False, "bandpass_hz": [0.02, 0.6]},
    )
    assert filtered.shape == (2000,)
    assert sigma > 0
