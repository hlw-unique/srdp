"""Train the small CNN on simulated scenes.

    python scripts/train_ml.py --scenes 40 --epochs 30
"""

from __future__ import annotations

import argparse
import json

from srdp_mag.core.config import load_config
from srdp_mag.detect.ml.train import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", default="artifacts/cnn_mad.pt")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    train_cfg = TrainConfig(
        n_scenes=args.scenes,
        epochs=args.epochs,
        window=args.window,
        batch_size=args.batch,
    )

    def progress(message: str, done: int, total: int) -> None:
        print(f"  [{done}/{total}] {message}", end="\r", flush=True)

    result = train(cfg, train_cfg, out_path=args.out, progress=progress)
    print()
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    print("final:", result["history"][-1])


if __name__ == "__main__":
    main()
