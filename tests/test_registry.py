"""Detector registry contract."""

from __future__ import annotations

import numpy as np
import pytest

from srdp_mag.detect.registry import (
    DetectorInput,
    available_detectors,
    get_detector,
    run_detector,
)


def test_expected_detectors_are_registered():
    names = set(available_detectors())
    assert {"obf", "vector_obf", "energy", "ml", "ml_tf"} <= names


def test_unknown_detector_raises():
    with pytest.raises(KeyError):
        get_detector("does-not-exist")


def test_energy_adapter_runs_without_torch():
    rng = np.random.default_rng(4)
    signal = rng.normal(size=800)
    result = run_detector(
        "energy",
        DetectorInput(
            signal=signal,
            fs=10.0,
            tau_s=3.0,
            valid=np.ones(800, dtype=bool),
        ),
    )
    assert result["score"].shape == signal.shape
    assert result["threshold"] > 0
