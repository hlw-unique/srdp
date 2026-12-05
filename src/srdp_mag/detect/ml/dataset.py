"""On-the-fly magnetic anomaly windows for the CNN.

Design choices that matter for a small GPU (GTX 1650, 4 GB) and for honest evaluation:

* scenes are generated at run time, never stored, so there is no fixed dataset to
  overfit and no huge file to copy to the remote machine;
* train/val/test splits are made by **scene seed**, not by window, so windows from the
  same flight cannot leak across splits;
* the network sees the *denoised* scalar anomaly normalised by its own standard
  deviation, which makes it amplitude-invariant;
* labels carry both presence and the sub-sample offset of the closest approach in
  units of tau, so the same model can also localise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from ...core.config import SceneConfig
from ...denoise.pipeline import run_denoise
from ...sim.scene import Scene

__all__ = ["WindowSpec", "build_windows", "MadWindowDataset"]


@dataclass
class WindowSpec:
    signal: np.ndarray      # (window,)
    label: int              # 1 = target present and centred, 0 = background
    offset: float           # (centre - t_cpa) / tau, only meaningful when label == 1
    snr_db: float


def build_windows(
    cfg: SceneConfig,
    n_scenes: int = 24,
    window: int = 512,
    positives_per_scene: int = 8,
    negatives_per_scene: int = 8,
    snr_range_db: tuple[float, float] = (-22.0, 0.0),
    seed: int = 0,
    progress=None,
) -> list[WindowSpec]:
    """Simulate scenes and cut labelled windows out of the denoised anomaly."""
    rng = np.random.default_rng(seed)
    specs: list[WindowSpec] = []

    for scene_index in range(n_scenes):
        trial = cfg.model_copy(deep=True)
        trial.trajectory.cpa_m = float(rng.uniform(80.0, 400.0))
        trial.trajectory.heading_deg = float(rng.uniform(0.0, 360.0))
        trial.target.depth_m = float(rng.uniform(30.0, 120.0))
        trial.seed = int(rng.integers(0, 2**31 - 1))
        trial.snr.mode = "none"

        scene = Scene(trial).run()
        denoised = run_denoise(scene, trial.denoise)
        target = denoised.target_nt
        residual = denoised.dt_clean_nt - target
        mask = scene.detection_window(4.0)
        ps = float(np.sum(target[mask] ** 2))
        pn = float(np.sum(residual[mask] ** 2))
        if ps <= 0 or pn <= 0:
            continue

        tau = scene.trajectory.tau
        fs = scene.sample_rate_hz
        half = window // 2
        centre_cpa = int(round(scene.trajectory.t_cpa * fs))
        if centre_cpa < half or centre_cpa + half >= len(target):
            continue

        for _ in range(positives_per_scene):
            snr = float(rng.uniform(*snr_range_db))
            scale = float(np.sqrt(10.0 ** (snr / 10.0) * pn / ps))
            # centre the window close to the CPA, with sub-tau jitter
            shift = int(round(rng.uniform(-0.6, 0.6) * tau * fs))
            centre = int(np.clip(centre_cpa + shift, half, len(target) - half - 1))
            chunk = (residual + scale * target)[centre - half : centre + half]
            specs.append(
                WindowSpec(
                    signal=chunk.astype(np.float32),
                    label=1,
                    offset=float((centre - centre_cpa) / max(tau * fs, 1e-9)),
                    snr_db=snr,
                )
            )

        for _ in range(negatives_per_scene):
            for _attempt in range(20):
                centre = int(rng.integers(half, len(target) - half - 1))
                if abs(centre - centre_cpa) > 2.5 * tau * fs:
                    break
            chunk = residual[centre - half : centre + half]
            specs.append(
                WindowSpec(
                    signal=chunk.astype(np.float32), label=0, offset=0.0,
                    snr_db=float("-inf"),
                )
            )
        if progress is not None:
            progress(scene_index + 1, n_scenes)
    return specs


class MadWindowDataset(Dataset):
    """Torch view over a list of :class:`WindowSpec`."""

    def __init__(self, specs: list[WindowSpec]):
        self.specs = specs

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, index: int):
        spec = self.specs[index]
        x = np.asarray(spec.signal, dtype=np.float32)
        scale = float(np.std(x)) or 1.0
        x = (x / scale)[None, :]
        return (
            torch.from_numpy(x),
            torch.tensor(spec.label, dtype=torch.float32),
            torch.tensor(spec.offset, dtype=torch.float32),
        )
