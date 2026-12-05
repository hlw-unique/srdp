"""Build, train and evaluate the time-frequency attention detector.

Examples on the GPU machine::

    uv run python scripts/train_ml_tf.py build-dataset --config configs/default.yaml \
        --out artifacts/ml_tf/dataset --scenes 300
    uv run python scripts/train_ml_tf.py train --dataset artifacts/ml_tf/dataset \
        --out artifacts/ml_tf/resnet18_cbam.pt --device cuda --epochs 40 --batch 64
    uv run python scripts/train_ml_tf.py eval --model artifacts/ml_tf/resnet18_cbam.pt \
        --dataset artifacts/ml_tf/dataset --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from srdp_mag.core.config import load_config
from srdp_mag.detect.ml_tf.dataset import TFDataConfig, build_tf_dataset
from srdp_mag.detect.ml_tf.evaluate import plot_curves, run_record_eval
from srdp_mag.detect.ml_tf.train import TrainConfig, train


def _snr_list(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(",") if part.strip())


def _dataset_config(args: argparse.Namespace) -> TFDataConfig:
    return TFDataConfig(
        n_scenes=args.scenes,
        n_null_scenes=args.null_scenes,
        snr_grid_db=_snr_list(args.snr),
        window=args.window,
        nfft=args.nfft,
        hop=args.hop,
        image_size=args.image_size,
        tf_method=args.tf_method,
        norm=args.norm,
        bandpass_enabled=not args.no_bandpass,
        positives_per_scene=args.positives,
        negatives_per_scene=args.negatives,
        seed=args.seed,
    )


def build_dataset(args: argparse.Namespace) -> None:
    cfg = load_config(args.config) if args.config else load_config()
    data_cfg = _dataset_config(args)

    def progress(message: str, done: int, total: int) -> None:
        print(f"  [{done}/{total}] {message}", end="\r", flush=True)

    manifest = build_tf_dataset(cfg, data_cfg, out_dir=args.out, progress=progress)
    print()
    print(
        json.dumps(
            {
                "out": str(Path(args.out).resolve()),
                "windows": manifest["windows"],
                "counts": manifest["counts"],
                "image_shape": manifest["image_shape"],
                "preprocess": manifest["preprocess"],
                "image_mean": manifest["image_mean"],
                "image_std": manifest["image_std"],
            },
            indent=2,
        )
    )


def run_train(args: argparse.Namespace) -> None:
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        num_workers=args.workers,
        device=args.device,
        arch=args.arch,
        patience=args.patience,
        pretrained=args.pretrained,
        amp=not args.no_amp,
        seed=args.seed,
    )

    def progress(message: str, done: int, total: int) -> None:
        print(f"  [{done}/{total}] {message}")

    result = train(args.dataset, args.out, config, progress=progress)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    if result.get("history"):
        print("final:", result["history"][-1])


def run_eval(args: argparse.Namespace) -> None:
    result = run_record_eval(
        args.model,
        args.dataset,
        device=args.device,
        detectors=tuple(d.strip() for d in args.detectors.split(",") if d.strip()),
        snr_grid_db=_snr_list(args.snr),
        null_quantile=args.null_quantile,
        progress=lambda stage, done, total: print(
            f"  {stage} {done}/{total}", end="\r", flush=True
        ),
    )
    print()
    if args.write_threshold and result.get("calibrated_threshold") is not None:
        import torch

        checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
        checkpoint["threshold_null"] = float(result["calibrated_threshold"])
        torch.save(checkpoint, args.model)
        print(f"wrote threshold_null={checkpoint['threshold_null']:.4f} to {args.model}")
    if args.plot:
        print("figure:", plot_curves(result, args.plot))
    print("calibrated threshold:", result.get("calibrated_threshold"))
    for name, curve in result["curves"].items():
        print(
            f"  {name:10s} "
            + " ".join(f"{s:+.0f}:{p:.2f}" for s, p in zip(curve["snr_db"], curve["pd"]))
        )
    print("null false alarms:", result.get("null_false_alarm"))
    print("window metrics:", result.get("window_metrics"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-dataset", help="simulate scenes and cache TF images")
    build.add_argument("--config", default=None)
    build.add_argument("--out", default="artifacts/ml_tf/dataset")
    build.add_argument("--scenes", type=int, default=120)
    build.add_argument("--null-scenes", type=int, default=24)
    build.add_argument("--window", type=int, default=512)
    build.add_argument("--nfft", type=int, default=256)
    build.add_argument("--hop", type=int, default=8)
    build.add_argument("--image-size", type=int, default=128)
    build.add_argument("--tf-method", choices=["sst", "stft"], default="sst")
    build.add_argument("--norm", choices=["record_sigma", "window_std", "none"], default="record_sigma")
    build.add_argument("--no-bandpass", action="store_true")
    build.add_argument("--positives", type=int, default=10)
    build.add_argument("--negatives", type=int, default=10)
    build.add_argument("--snr", default="-20,-15,-12,-10,-6,-3,0")
    build.add_argument("--seed", type=int, default=20260)
    build.set_defaults(func=build_dataset)

    fit = sub.add_parser("train", help="train the attention ResNet")
    fit.add_argument("--dataset", default="artifacts/ml_tf/dataset")
    fit.add_argument("--out", default="artifacts/ml_tf/resnet18_cbam.pt")
    fit.add_argument("--epochs", type=int, default=40)
    fit.add_argument("--batch", type=int, default=64)
    fit.add_argument("--lr", type=float, default=5e-4)
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--device", default="auto")
    fit.add_argument("--arch", choices=["resnet18_cbam", "resnet18"], default="resnet18_cbam")
    fit.add_argument("--patience", type=int, default=8)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--pretrained", action="store_true")
    fit.add_argument("--no-amp", action="store_true")
    fit.set_defaults(func=run_train)

    evaluate = sub.add_parser("eval", help="held-out record-level Pd / false alarms")
    evaluate.add_argument("--model", default="artifacts/ml_tf/resnet18_cbam.pt")
    evaluate.add_argument("--dataset", default="artifacts/ml_tf/dataset")
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--detectors", default="ml_tf,obf,energy")
    evaluate.add_argument("--snr", default="-20,-15,-12,-10,-6,-3,0")
    evaluate.add_argument("--null-quantile", type=float, default=0.99)
    evaluate.add_argument("--plot", default="artifacts/ml_tf/pd_vs_snr_ml_tf.png")
    evaluate.add_argument(
        "--write-threshold",
        action="store_true",
        help="write the calibrated null threshold into the checkpoint",
    )
    evaluate.set_defaults(func=run_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
