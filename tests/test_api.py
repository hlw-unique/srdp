"""HTTP surface."""

from __future__ import annotations

from fastapi.testclient import TestClient

from srdp_mag.api.app import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_schema_contains_presets_and_units():
    response = client.get("/api/schema")
    assert response.status_code == 200
    payload = response.json()
    assert "schema" in payload and "defaults" in payload
    assert "strong_sea" in payload["presets"]
    assert "nT" in str(payload["schema"])


def test_analyze_returns_channels_and_detections():
    response = client.post("/api/analyze", json={})
    assert response.status_code == 200
    payload = response.json()
    assert payload["sample_count"] > 100
    assert "dt_measured" in payload["channels_nt"]
    assert "dt_denoised" in payload["channels_nt"]
    assert payload["score"]["threshold"] > 0
    assert payload["denoise"]["snr_eff_db"] is not None


def test_analyze_rejects_bad_config():
    response = client.post("/api/analyze", json={"geomag": {"total_field_nt": "abc"}})
    assert response.status_code == 422


def test_sweep_smoke():
    response = client.post(
        "/api/sweep",
        json={
            "sweep": {"n_trials": 1, "n_null_trials": 1, "snr_grid_db": [-10.0, 0.0],
                      "detectors": ["obf"]},
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "curves" in payload and payload["curves"]
