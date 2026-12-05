"""Hot-value labels."""

from __future__ import annotations

import numpy as np

from srdp_mag.detect.ml_tf.labels import (
    hot_value_curve,
    target_energy_pdf,
    window_labels,
)


def test_hot_value_sums_to_one_and_peaks_at_cpa():
    t = np.arange(-500, 501) / 10.0
    sigma = 3.0
    target = np.exp(-0.5 * ((t - 10.0) / sigma) ** 2)
    p, region = target_energy_pdf(t, target, t_cpa=10.0, tau=4.0, n_hot_sigma=4.0)
    assert abs(float(np.sum(p)) - 1.0) < 1e-12
    assert np.all(p[~region] == 0.0)
    assert abs(float(t[np.argmax(p)]) - 10.0) < 0.2


def test_hot_value_is_zero_for_a_null_target():
    t = np.arange(100) / 10.0
    p, region = target_energy_pdf(t, np.zeros_like(t), t_cpa=5.0, tau=2.0)
    assert np.all(p == 0.0)
    assert region.any()


def test_window_labels_are_masses():
    t = np.arange(400) / 10.0
    target = np.exp(-0.5 * ((t - 20.0) / 2.0) ** 2)
    p = hot_value_curve(t, target, t_cpa=20.0, tau=3.0)
    starts = np.array([0, 150, 200])
    labels = window_labels(p, starts, window=100)
    assert np.all(labels >= 0.0) and np.all(labels <= 1.0)
    assert labels[1] > labels[0]
    assert labels[1] + labels[0] <= 1.0 + 1e-12
