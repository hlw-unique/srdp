"""Detection-probability sweep over effective SNR.

    python scripts/run_sweep.py --config configs/default.yaml --trials 20 --out artifacts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from srdp_mag.core.config import load_config
from srdp_mag.eval.sweep import SweepConfig, run_snr_sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--null-trials", type=int, default=15)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--detectors", default="obf,energy,vector_obf")
    parser.add_argument("--snr", default="-20,-15,-12,-10,-6,-3,0")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    sweep = SweepConfig(
        n_trials=args.trials,
        n_null_trials=args.null_trials,
        detectors=[d.strip() for d in args.detectors.split(",") if d.strip()],
        snr_grid_db=[float(x) for x in args.snr.split(",")],
    )

    def progress(stage: str, done: int, total: int) -> None:
        print(f"  {stage} {done}/{total}", end="\r", flush=True)

    result = run_snr_sweep(cfg, sweep, progress=progress)
    print()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, curve in result["curves"].items():
        raw = key.endswith("|raw")
        ax.plot(
            curve["snr_db"], curve["pd"], marker="o",
            linestyle="--" if raw else "-",
            alpha=0.55 if raw else 1.0,
            label=key + ("  (未补偿，虚警主导)" if raw else ""),
        )
    ax.set_xlabel("SNR_eff (dB)")
    ax.set_ylabel("detection probability")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"Pd vs SNR_eff   (n_trials={sweep.n_trials}, Pfa={sweep.pfa:g})")
    figure = out / "pd_vs_snr.png"
    fig.tight_layout()
    fig.savefig(figure, dpi=140)
    print("curves:")
    for key, curve in result["curves"].items():
        print(f"  {key:20s} " + " ".join(f"{s:+.0f}:{p:.2f}" for s, p in zip(curve["snr_db"], curve["pd"])))
    print("null false alarms:", {k: round(v["mean_false_alarms"], 2) for k, v in result["null_false_alarm"].items()})
    print("figure:", figure)


if __name__ == "__main__":
    main()

