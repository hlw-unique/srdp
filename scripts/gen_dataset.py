"""Generate one scene and save its channels + figures.

    python scripts/gen_dataset.py --config configs/default.yaml --out artifacts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from srdp_mag.core.config import load_config
from srdp_mag.denoise.pipeline import run_denoise
from srdp_mag.sim.dataset import save_dataset
from srdp_mag.sim.scene import Scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="scene YAML (defaults if omitted)")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--name", default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    scene = Scene(cfg).run()
    denoised = run_denoise(scene, cfg.denoise)

    paths = save_dataset(scene, args.out, name=args.name, denoised=denoised.dt_clean_nt)
    print("saved:", paths)
    print(f"  samples      : {scene.n} @ {scene.sample_rate_hz:g} Hz")
    print(f"  target peak  : {scene.truth['dt_target_peak_nt']:.3f} nT")
    print(f"  SNR raw      : {scene.truth['snr_raw_db']:.1f} dB")
    print(f"  SNR after    : {denoised.snr_eff_db:.1f} dB")
    for stage in denoised.stages:
        print("  stage:", stage)

    if args.no_plot:
        return

    t = scene.t
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(t, scene.dt["target"] * 1e9, label="target dT")
    axes[0].plot(t, scene.dt["wave"] * 1e9, label="wave")
    axes[0].plot(t, scene.dt["aircraft_tl"] * 1e9, label="aircraft TL", alpha=0.6)
    axes[0].plot(t, scene.dt["sensor_noise"] * 1e9, label="sensor")
    axes[0].set_ylabel("nT")
    axes[0].legend(loc="upper right", fontsize=7)
    axes[0].set_title("noise budget (scalar anomaly)")

    axes[1].plot(t, scene.dt_measured * 1e9, lw=0.6, label="measured dT")
    axes[1].plot(t, denoised.dt_clean_nt, lw=0.8, label="after denoising")
    axes[1].plot(t, denoised.target_nt, lw=1.2, label="truth")
    axes[1].set_ylabel("nT")
    axes[1].legend(fontsize=8)

    axes[2].plot(t, np.where(scene.trajectory.segment == 1, 1, 0), label="measurement leg")
    axes[2].set_xlabel("time (s)")
    axes[2].set_yticks([0, 1], ["calibration", "measurement"])
    fig.tight_layout()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figure = out / f"{(args.name or 'scene')}_signals.png"
    fig.savefig(figure, dpi=130)
    print("figure:", figure)


if __name__ == "__main__":
    main()

