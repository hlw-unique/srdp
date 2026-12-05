"""Dataset construction and cached loading."""

from __future__ import annotations

import numpy as np

from srdp_mag.core.config import load_config
from srdp_mag.detect.ml_tf.dataset import (
    TFDataConfig,
    TFDataset,
    build_tf_dataset,
    load_manifest,
)


def test_build_dataset_writes_disjoint_splits_and_portable_manifest(tmp_path):
    cfg = TFDataConfig(
        n_scenes=3,
        n_null_scenes=1,
        snr_grid_db=(-6.0, 0.0),
        positives_per_scene=2,
        negatives_per_scene=2,
        window=128,
        nfft=64,
        hop=8,
        image_size=32,
        bandpass_enabled=False,
        seed=123,
    )
    manifest = build_tf_dataset(load_config(), cfg, out_dir=tmp_path)
    assert manifest["windows"] > 0
    assert manifest["image_shape"] == [32, 32]
    assert sum(manifest["counts"].values()) == manifest["windows"]
    assert manifest["counts"]["null"] > 0

    train_ids = {s["scene_id"] for s in manifest["scene_specs"] if s["split"] == "train"}
    test_ids = {s["scene_id"] for s in manifest["scene_specs"] if s["split"] == "test"}
    assert train_ids.isdisjoint(test_ids)

    reloaded = load_manifest(tmp_path)
    assert reloaded["preprocess"]["window"] == 128

    train = TFDataset(tmp_path, "train")
    assert len(train) == manifest["counts"]["train"]
    x, y, offset = train[0]
    assert tuple(x.shape) == (1, 32, 32)
    assert 0.0 <= float(y) <= 1.0
    assert np.isfinite(float(offset))
