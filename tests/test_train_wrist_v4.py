"""Fast offline unit tests for experiments/rl_pickup/train_wrist_v4.py."""

import math

import cv2
import numpy as np
import pytest
import torch

from experiments.rl_pickup.train_wrist_v4 import V2, _WristV4Dataset, main
from sim.pickup_vision import WRIST_H, WRIST_W, WristBallEstimator


def _write_synthetic_shard(path, seed, n=8):
    rng = np.random.default_rng(seed)
    jpegs = []
    rel_m = np.zeros((n, 3), dtype=np.float32)
    vis = np.zeros(n, dtype=np.float32)

    for i in range(n):
        img = rng.integers(30, 140, size=(WRIST_H, WRIST_W, 3), dtype=np.uint8)
        # Include a bright top backdrop strip on half the frames to exercise HDR wall detection.
        if i % 2 == 0:
            img[: WRIST_H // 3, :] = 245
        ok, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        jpegs.append(enc.ravel())

        if i < n - 2:
            rel_m[i] = rng.uniform(-0.04, 0.04, size=3).astype(np.float32)
            vis[i] = 0.95
        else:
            rel_m[i] = np.nan
            vis[i] = 0.0

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        wrist_jpeg=np.concatenate(jpegs),
        wrist_offsets=np.cumsum([0] + [len(j) for j in jpegs]),
        ball_cup_m=rel_m,
        ball_wrist_vis=vis,
    )


def test_train_wrist_v4_exports_and_loads_in_estimator(tmp_path):
    data_dir = tmp_path / "pickup_perception"
    _write_synthetic_shard(data_dir / "train" / "shard_0.npz", seed=1, n=8)
    _write_synthetic_shard(data_dir / "val" / "shard_0.npz", seed=2, n=6)

    out_dir = tmp_path / "policies"
    history = main(
        data_dirs=(data_dir,),
        out_dir=out_dir,
        init=None,
        epochs=1,
        lr=5e-4,
        batch=4,
        workers=0,
        device="cpu",
    )

    assert len(history) == 1
    assert math.isfinite(history[0]["train_loss"])
    assert math.isfinite(history[0]["grasp_med_mm"])
    assert math.isfinite(history[0]["hdr_grasp_med_mm"])

    best_ckpt = out_dir / "wrist_v4.pt"
    last_ckpt = out_dir / "wrist_v4_last.pt"
    assert best_ckpt.is_file()
    assert last_ckpt.is_file()

    est = WristBallEstimator(best_ckpt, device="cpu")
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    rel, prob = est(frame, order="rgb")
    assert rel.shape == (3,)
    assert np.isfinite(rel).all()
    assert 0.0 <= prob <= 1.0


def test_guard_refuses_overwriting_frozen_v2(tmp_path):
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        main(
            data_dirs=(tmp_path,),
            out_dir=V2.parent,
            init=None,
            epochs=1,
            batch=4,
            workers=0,
            device="cpu",
            out_name=V2.name,
        )


def test_wrist_v4_dataset_augmented_tensors():
    rng = np.random.default_rng(42)
    jpegs = []
    for i in range(6):
        img = rng.integers(20, 160, size=(240, 320, 3), dtype=np.uint8)
        if i % 2 == 0:
            img[:80, :] = 250
        ok, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        jpegs.append(enc.ravel())

    rel_m = np.array([[0.01, -0.02, 0.03]] * 5 + [[np.nan, np.nan, np.nan]], dtype=np.float32)
    vis = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.0], dtype=np.float32)

    for hdr_p in (0.0, 0.70, 1.0):
        ds = _WristV4Dataset(jpegs, rel_m, vis, augment=True, hdr_p=hdr_p, seed=123)
        for i in range(len(ds)):
            x, target_rel, target_vis = ds[i]
            assert x.shape == (3, WRIST_H, WRIST_W)
            assert x.dtype == torch.float32
            assert torch.isfinite(x).all()
            assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
            assert target_rel.shape == (3,)
            assert torch.isfinite(target_rel).all()
            expected_vis = 1.0 if i < 5 else 0.0
            assert float(target_vis) == expected_vis
