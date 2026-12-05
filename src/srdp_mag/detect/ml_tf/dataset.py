"""Build a portable time-frequency dataset from simulated scenes.

The dataset is deliberately a *cache* rather than an online generator: the GPU machine
that trains the model does not need to re-run the physics or the denoiser.  One folder
contains:

    images.npy     float16 (N, H, W) log-power images
    labels.npy     structured labels (soft target mass, offset, SNR, scene split)
    manifest.json  dataset config, preprocessing, scene specs, train statistics

Splits are made by **scene**, before any window is cut, so windows from one flight can
never leak across train/validation/test.  Target-free scenes live in a separate
``null`` split used only for threshold calibration and false-alarm measurement.

Input construction follows ``eval/sweep.py`` exactly:

    signal = denoised residual + sqrt(10^(SNR_eff/10) * Pn / Ps) * true target

so the CNN and the OBF see the same effective SNR axis.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from ...core.config import SceneConfig
from ...denoise.pipeline import run_denoise
from ...sim.scene import Scene
from .labels import LABEL_DEFINITION, target_energy_pdf
from .tf import bandpass, compute_tf, prepare_record, robust_sigma

__all__ = [
    "TFDataConfig",
    "TFDataset",
    "build_tf_dataset",
    "load_manifest",
    "scene_from_spec",
    "SPLIT_CODES",
]

SPLIT_CODES = {"train": 0, "val": 1, "test": 2, "null": 3}
SPLIT_NAMES = {value: key for key, value in SPLIT_CODES.items()}


@dataclass
class TFDataConfig:
    n_scenes: int = 120
    n_null_scenes: int = 24
    snr_grid_db: tuple[float, ...] = (-20.0, -15.0, -12.0, -10.0, -6.0, -3.0, 0.0)
    positives_per_scene: int = 10
    negatives_per_scene: int = 10
    window: int = 512
    nfft: int = 256
    hop: int = 8
    fmin_hz: float = 0.02
    fmax_hz: float = 1.0
    image_size: int = 128
    tf_method: str = "sst"
    norm: str = "record_sigma"
    bandpass_enabled: bool = True
    bandpass_hz: tuple[float, float] = (0.02, 0.6)
    n_hot_sigma: float = 4.0
    seed: int = 20260
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    randomize_geometry: bool = True
    cache_dtype: str = "float16"

    def preprocess(self) -> dict[str, Any]:
        """The subset of fields that must match between training and inference."""
        return {
            "window": int(self.window),
            "nfft": int(self.nfft),
            "hop": int(self.hop),
            "fmin_hz": float(self.fmin_hz),
            "fmax_hz": float(self.fmax_hz),
            "image_size": int(self.image_size),
            "tf_method": str(self.tf_method),
            "norm": str(self.norm),
            "bandpass_enabled": bool(self.bandpass_enabled),
            "bandpass_hz": [float(x) for x in self.bandpass_hz],
        }


def _randomise(scene_cfg: SceneConfig, rng: np.random.Generator) -> SceneConfig:
    trial = scene_cfg.model_copy(deep=True)
    trial.trajectory.cpa_m = float(rng.uniform(80.0, 400.0))
    trial.trajectory.heading_deg = float(rng.uniform(0.0, 360.0))
    trial.target.depth_m = float(rng.uniform(30.0, 120.0))
    trial.target.remanence_direction = "random"
    trial.seed = int(rng.integers(0, 2**31 - 1))
    return trial


def _split_scene_ids(
    n_scenes: int, val_fraction: float, test_fraction: float, seed: int
) -> dict[int, str]:
    rng = np.random.default_rng(seed + 991)
    ids = rng.permutation(n_scenes)
    n_test = max(1, int(round(test_fraction * n_scenes))) if n_scenes >= 3 else 0
    n_val = max(1, int(round(val_fraction * n_scenes))) if n_scenes >= 3 else 0
    n_val = min(n_val, n_scenes - n_test - 1)
    split: dict[int, str] = {}
    for position, scene_id in enumerate(ids):
        if position < n_test:
            split[int(scene_id)] = "test"
        elif position < n_test + n_val:
            split[int(scene_id)] = "val"
        else:
            split[int(scene_id)] = "train"
    return split


def _valid_starts(scene, window: int) -> tuple[int, int]:
    valid = np.flatnonzero(np.asarray(scene.trajectory.segment) == 1)
    if valid.size < window:
        return 0, -1
    return int(valid[0]), int(valid[-1]) - window + 1


def _pick_negative_start(
    rng: np.random.Generator,
    start_min: int,
    start_max: int,
    centre_cpa: int,
    tau_samples: float,
    window: int,
) -> int:
    half = window // 2
    fallback = int(rng.integers(start_min, start_max + 1))
    for _ in range(40):
        start = int(rng.integers(start_min, start_max + 1))
        centre = start + half
        if abs(centre - centre_cpa) > 2.5 * tau_samples:
            return start
    return fallback


def build_tf_dataset(
    base_scene: SceneConfig,
    config: TFDataConfig | None = None,
    out_dir: str | Path = "artifacts/ml_tf/dataset",
    *,
    progress: Callable[[str, int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Simulate scenes, cut windows and write a portable dataset folder."""
    cfg = config or TFDataConfig()
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    meta = cfg.preprocess()
    base_dict = base_scene.model_dump(mode="json")

    split_of = _split_scene_ids(cfg.n_scenes, cfg.val_fraction, cfg.test_fraction, cfg.seed)
    geometry_rng = np.random.default_rng(cfg.seed)
    window_rng = np.random.default_rng(cfg.seed + 77)

    images: list[np.ndarray] = []
    labels: list[dict[str, float]] = []
    scene_specs: list[dict[str, Any]] = []
    total_scenes = cfg.n_scenes + cfg.n_null_scenes
    done = 0

    for scene_id in range(total_scenes):
        if cancel is not None and cancel():
            break
        is_null = scene_id >= cfg.n_scenes
        split = "null" if is_null else split_of[scene_id]
        trial = base_scene.model_copy(deep=True)
        if cfg.randomize_geometry:
            trial = _randomise(trial, geometry_rng)
        else:
            trial.seed = int(geometry_rng.integers(0, 2**31 - 1))
        trial.snr.mode = "none"
        if is_null:
            trial.target.moment_override_am2 = 0.0

        scene = Scene(trial).run()
        denoised = run_denoise(scene, trial.denoise)
        fs = scene.sample_rate_hz
        tau = float(scene.trajectory.tau)
        tau_samples = tau * fs
        centre_cpa = int(round(scene.trajectory.t_cpa * fs))
        target = np.asarray(denoised.target_nt, dtype=float)
        residual = np.asarray(denoised.dt_clean_nt, dtype=float) - target

        start_min, start_max = _valid_starts(scene, cfg.window)
        if start_max < start_min:
            done += 1
            continue
        half = cfg.window // 2

        if cfg.bandpass_enabled:
            low, high = cfg.bandpass_hz
            target_bp = bandpass(target, fs, float(low), float(high))
        else:
            target_bp = target
        p, _ = target_energy_pdf(
            scene.t, target_bp, scene.trajectory.t_cpa, tau, cfg.n_hot_sigma
        )

        mask = scene.detection_window(4.0)
        ps = float(np.sum(target[mask] ** 2))
        pn = float(np.sum(residual[mask] ** 2))

        scene_specs.append(
            {
                "scene_id": int(scene_id),
                "split": split,
                "null": bool(is_null),
                "seed": int(trial.seed),
                "cpa_m": float(trial.trajectory.cpa_m),
                "heading_deg": float(trial.trajectory.heading_deg),
                "depth_m": float(trial.target.depth_m),
            }
        )

        if is_null:
            signal = residual
            signal_bp, record_sigma = prepare_record(signal, fs, meta)
            for _ in range(cfg.negatives_per_scene):
                start = _pick_negative_start(
                    window_rng, start_min, start_max, centre_cpa, tau_samples, cfg.window
                )
                tf = compute_tf(
                    signal_bp[start : start + cfg.window], fs, meta, scale=record_sigma
                )
                images.append(tf.image)
                labels.append(
                    {
                        "y": 0.0,
                        "offset": 0.0,
                        "snr_db": -120.0,
                        "scene_id": float(scene_id),
                        "split": float(SPLIT_CODES[split]),
                        "centre": float(start + half),
                        "t_cpa": float(scene.trajectory.t_cpa),
                        "tau_s": tau,
                    }
                )
            done += 1
            if progress is not None:
                progress(f"scene {done}/{total_scenes}", done, total_scenes)
            continue

        if ps <= 0.0 or pn <= 0.0:
            done += 1
            continue

        for snr in cfg.snr_grid_db:
            scale = float(np.sqrt(10.0 ** (snr / 10.0) * pn / ps))
            signal = residual + scale * target
            signal_bp, record_sigma = prepare_record(signal, fs, meta)
            if not np.isfinite(record_sigma) or record_sigma <= 0:
                record_sigma = robust_sigma(signal_bp)

            for _ in range(cfg.positives_per_scene):
                shift = int(round(window_rng.uniform(-0.6, 0.6) * tau_samples))
                start = int(np.clip(centre_cpa + shift - half, start_min, start_max))
                y = float(np.sum(p[start : start + cfg.window]))
                if y <= 0.0:
                    continue
                tf = compute_tf(
                    signal_bp[start : start + cfg.window], fs, meta, scale=record_sigma
                )
                images.append(tf.image)
                labels.append(
                    {
                        "y": float(np.clip(y, 0.0, 1.0)),
                        "offset": float((start + half - centre_cpa) / max(tau_samples, 1e-9)),
                        "snr_db": float(snr),
                        "scene_id": float(scene_id),
                        "split": float(SPLIT_CODES[split]),
                        "centre": float(start + half),
                        "t_cpa": float(scene.trajectory.t_cpa),
                        "tau_s": tau,
                    }
                )

            for _ in range(cfg.negatives_per_scene):
                start = _pick_negative_start(
                    window_rng, start_min, start_max, centre_cpa, tau_samples, cfg.window
                )
                tf = compute_tf(
                    signal_bp[start : start + cfg.window], fs, meta, scale=record_sigma
                )
                images.append(tf.image)
                labels.append(
                    {
                        "y": 0.0,
                        "offset": 0.0,
                        "snr_db": float(snr),
                        "scene_id": float(scene_id),
                        "split": float(SPLIT_CODES[split]),
                        "centre": float(start + half),
                        "t_cpa": float(scene.trajectory.t_cpa),
                        "tau_s": tau,
                    }
                )

        done += 1
        if progress is not None:
            progress(f"scene {done}/{total_scenes}", done, total_scenes)

    if not images:
        raise RuntimeError("no windows were generated; check the scene configuration")

    stack = np.stack(images).astype(cfg.cache_dtype)
    keys = ["y", "offset", "snr_db", "scene_id", "split", "centre", "t_cpa", "tau_s"]
    arrays = {
        key: np.asarray([row[key] for row in labels], dtype=np.float32) for key in keys
    }
    split_array = arrays["split"].astype(np.int8)
    train_index = np.flatnonzero(split_array == SPLIT_CODES["train"])
    sample_index = train_index[:4000] if train_index.size else np.arange(min(4000, len(stack)))
    sample = np.asarray(stack[sample_index], dtype=np.float32)
    image_mean = float(np.mean(sample)) if sample.size else 0.0
    image_std = float(np.std(sample)) if sample.size else 1.0
    if not np.isfinite(image_std) or image_std <= 1e-6:
        image_std = 1.0

    np.save(directory / "images.npy", stack)
    np.savez(
        directory / "labels.npz",
        **{key: (split_array if key == "split" else arrays[key]) for key in keys},
    )

    counts = {
        name: int(np.count_nonzero(split_array == code)) for name, code in SPLIT_CODES.items()
    }
    manifest = {
        "version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "preprocess": meta,
        "base_scene_config": base_dict,
        "scene_specs": scene_specs,
        "counts": counts,
        "windows": int(len(stack)),
        "image_shape": list(stack.shape[1:]),
        "image_mean": image_mean,
        "image_std": image_std,
        "label_definition": LABEL_DEFINITION,
        "snr_axis": "SNR_eff = 10log10(sum s^2 / sum r^2) over +/-4 tau",
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (directory / "split.json").write_text(
        json.dumps(
            {
                "train": [s["scene_id"] for s in scene_specs if s["split"] == "train"],
                "val": [s["scene_id"] for s in scene_specs if s["split"] == "val"],
                "test": [s["scene_id"] for s in scene_specs if s["split"] == "test"],
                "null": [s["scene_id"] for s in scene_specs if s["split"] == "null"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def load_manifest(dataset_dir: str | Path) -> dict[str, Any]:
    path = Path(dataset_dir) / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def scene_from_spec(
    base_scene: SceneConfig,
    spec: dict[str, Any],
    *,
    null: bool | None = None,
) -> SceneConfig:
    """Rebuild a simulated scene from a manifest spec (used by evaluation)."""
    trial = base_scene.model_copy(deep=True)
    trial.trajectory.cpa_m = float(spec["cpa_m"])
    trial.trajectory.heading_deg = float(spec["heading_deg"])
    trial.target.depth_m = float(spec["depth_m"])
    trial.target.remanence_direction = "random"
    trial.seed = int(spec["seed"])
    trial.snr.mode = "none"
    if null if null is not None else bool(spec.get("null", False)):
        trial.target.moment_override_am2 = 0.0
    return trial


class TFDataset(Dataset):
    """Torch dataset over a cached ``images.npy`` + ``labels.npz`` pair."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        *,
        image_mean: float | None = None,
        image_std: float | None = None,
        max_items: int | None = None,
    ):
        if split not in SPLIT_CODES:
            raise ValueError(f"split must be one of {sorted(SPLIT_CODES)}")
        directory = Path(dataset_dir)
        manifest = load_manifest(directory)
        self.manifest = manifest
        self.images = np.load(directory / "images.npy", mmap_mode="r")
        self.labels = np.load(directory / "labels.npz")
        self.image_mean = float(manifest["image_mean"] if image_mean is None else image_mean)
        self.image_std = float(manifest["image_std"] if image_std is None else image_std)
        mask = self.labels["split"] == SPLIT_CODES[split]
        self.index = np.flatnonzero(mask)
        if max_items is not None:
            self.index = self.index[: int(max_items)]

    def __len__(self) -> int:
        return int(self.index.size)

    def __getitem__(self, item: int):
        index = int(self.index[item])
        image = np.asarray(self.images[index], dtype=np.float32)
        image = (image - self.image_mean) / self.image_std
        tensor = torch.from_numpy(image)[None, :, :]
        y = torch.tensor(float(self.labels["y"][index]), dtype=torch.float32)
        offset = torch.tensor(float(self.labels["offset"][index]), dtype=torch.float32)
        return tensor, y, offset

    def subset(self, indices: np.ndarray) -> "TFDataset":
        clone = object.__new__(TFDataset)
        clone.__dict__.update(self.__dict__)
        clone.index = self.index[np.asarray(indices, dtype=int)]
        return clone
