"""Frames, units and configuration."""

from __future__ import annotations

import numpy as np
import pytest

from srdp_mag.core import frames
from srdp_mag.core.config import SceneConfig, load_config, scene_json_schema
from srdp_mag.core.rng import stream


def test_dcm_is_a_proper_rotation():
    r = frames.dcm_body_from_ned(0.3, -0.2, 0.1)[0]
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0)


def test_yaw_is_clockwise_from_north():
    r = frames.dcm_body_from_ned(np.pi / 2, 0.0, 0.0)[0]
    forward = r @ np.array([1.0, 0.0, 0.0])
    # heading 90 deg -> body x points East
    assert np.allclose(forward, [0.0, 1.0, 0.0], atol=1e-12)


def test_pitch_up_and_roll_right():
    r = frames.dcm_body_from_ned(0.0, np.pi / 6, 0.0)[0]
    assert np.allclose(r @ np.array([1.0, 0, 0]), [np.cos(np.pi / 6), 0, -np.sin(np.pi / 6)], atol=1e-12)

    r = frames.dcm_body_from_ned(0.0, 0.0, np.pi / 6)[0]
    right = r @ np.array([0.0, 1.0, 0.0])
    assert right[2] > 0  # right wing down


def test_enu_ned_round_trip():
    v = np.array([1.0, 2.0, 3.0])
    assert np.allclose(frames.dcm_enu_from_ned() @ frames.dcm_ned_from_enu() @ v, v)


def test_field_elements_round_trip():
    total, inc, dec = 50_000e-9, np.deg2rad(55.0), np.deg2rad(-6.0)
    b = frames.field_from_elements(total, inc, dec)
    f2, i2, d2 = frames.elements_from_field(b)
    assert np.isclose(f2, total)
    assert np.isclose(i2, inc)
    assert np.isclose(d2, dec)


def test_default_config_loads_and_round_trips(tmp_path):
    cfg = load_config()
    assert isinstance(cfg, SceneConfig)
    path = tmp_path / "cfg.yaml"
    cfg.save_yaml(path)
    again = load_config(path)
    assert again.to_dict() == cfg.to_dict()


def test_config_rejects_unknown_fields():
    with pytest.raises(ValueError):
        SceneConfig(**{"geomag": {"not_a_field": 1}})


def test_config_rejects_bad_order():
    with pytest.raises(ValueError):
        SceneConfig(**{"denoise": {"order": ["tl", "tl", "wave"]}})


def test_json_schema_has_descriptions_and_units():
    schema = scene_json_schema()
    text = str(schema)
    assert "Total field intensity F" in text
    assert "nT" in text
    assert "properties" in schema


def test_random_streams_are_reproducible_and_independent():
    a = stream(7, "wave").normal(size=5)
    b = stream(7, "wave").normal(size=5)
    c = stream(7, "sensor").normal(size=5)
    assert np.allclose(a, b)
    assert not np.allclose(a, c)
    assert not np.allclose(stream(8, "wave").normal(size=5), a)
