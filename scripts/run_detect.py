"""Simulate, denoise, detect, and print the outcome.

    python scripts/run_detect.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from srdp_mag.core.config import load_config
from srdp_mag.denoise.pipeline import run_denoise
from srdp_mag.detect.baseline import energy_detect
from srdp_mag.detect.obf import obf_detect
from srdp_mag.eval.metrics import match_detections
from srdp_mag.sim.scene import Scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--method", default=None, choices=["obf", "vector_obf", "energy"])
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    scene = Scene(cfg).run()
    denoised = run_denoise(scene, cfg.denoise)

    fs = scene.sample_rate_hz
    tau = scene.trajectory.tau
    valid = scene.trajectory.segment == 1
    bank = [tau * f for f in cfg.detection.obf.tau_bank]
    method = args.method or cfg.detection.method
    pfa = cfg.detection.obf.pfa

    if method == "energy":
        result = energy_detect(denoised.dt_clean_nt, fs, pfa=pfa)
    elif method == "vector_obf":
        vector = (denoised.b_clean_body - scene.b_earth_body) * 1e9
        result = obf_detect(vector, fs, bank, pfa=pfa, valid=valid)
    else:
        result = obf_detect(denoised.dt_clean_nt, fs, bank, pfa=pfa, valid=valid)

    hit, false_alarms = match_detections(
        result["detections"], scene.trajectory.t_cpa, 2.0 * tau
    )
    print(json.dumps(
        {
            "method": method,
            "samples": scene.n,
            "t_cpa_s": scene.trajectory.t_cpa,
            "tau_s": tau,
            "target_peak_nt": scene.truth["dt_target_peak_nt"],
            "target_moment_am2": scene.truth["target_moment_am2"],
            "model": scene.truth["target_mode"],
            "snr_raw_db": denoised.snr_raw_db,
            "snr_eff_db": denoised.snr_eff_db,
            "residual_rms_nt": denoised.meta["residual_rms_nt"],
            "threshold": result["threshold"],
            "detections": [d.as_dict() for d in result["detections"]],
            "hit": bool(hit),
            "false_alarms": int(false_alarms),
            "denoise_stages": denoised.stages,
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
