"""Fast offline unit tests for Step 7 C920 object training and read-only snap tool."""

import math
import py_compile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from experiments.multi_obj.train_c920_obj import train
from sim.multi_object_vision import GRID_H, GRID_W, HEIGHT, WIDTH, C920ObjectEstimator


class _FakeDinoBackbone(nn.Module):
    """Tiny offline DINOv2-S/14 stand-in producing (B, GRID_H * GRID_W, 384) patch tokens."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 384, kernel_size=14, stride=14)

    def forward_features(self, x):
        assert x.shape[1:] == (3, HEIGHT, WIDTH)
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        assert tokens.shape == (x.shape[0], GRID_H * GRID_W, 384)
        return {"x_norm_patchtokens": tokens}


def _write_synthetic_shard(path, seed):
    rng = np.random.default_rng(seed)
    rows = [
        dict(present=True, lifted=False, obj_cm=(18.0, 2.0), obj_diam_cm=3.6, obj_vis=0.95, bowl_cm=(34.0, -4.0), bowl_vis=0.85),
        dict(present=True, lifted=False, obj_cm=(22.0, -5.0), obj_diam_cm=2.4, obj_vis=0.80, bowl_cm=(0.0, 0.0), bowl_vis=0.05),
        dict(present=False, lifted=False, obj_cm=(0.0, 0.0), obj_diam_cm=0.0, obj_vis=0.0, bowl_cm=(31.0, 6.0), bowl_vis=0.70),
        dict(present=False, lifted=True, obj_cm=(0.0, 0.0), obj_diam_cm=0.0, obj_vis=0.0, bowl_cm=(0.0, 0.0), bowl_vis=0.0),
    ]
    jpegs = []
    for _ in rows:
        img = rng.integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        jpegs.append(enc.ravel())

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        c920_jpeg=np.concatenate(jpegs),
        c920_offsets=np.cumsum([0] + [len(j) for j in jpegs]),
        present=np.asarray([r["present"] for r in rows], dtype=bool),
        lifted=np.asarray([r["lifted"] for r in rows], dtype=bool),
        obj_cm=np.asarray([r["obj_cm"] for r in rows], dtype=np.float32),
        obj_diam_cm=np.asarray([r["obj_diam_cm"] for r in rows], dtype=np.float32),
        obj_c920_vis=np.asarray([r["obj_vis"] for r in rows], dtype=np.float32),
        bowl_cm=np.asarray([r["bowl_cm"] for r in rows], dtype=np.float32),
        bowl_c920_vis=np.asarray([r["bowl_vis"] for r in rows], dtype=np.float32),
        augmentation_seed=rng.integers(0, 2**32, size=len(rows), dtype=np.uint32),
    )


def test_train_c920_obj_and_estimator(tmp_path, monkeypatch):
    data_dir = tmp_path / "multi_obj_perception"
    _write_synthetic_shard(data_dir / "train" / "shard_0.npz", seed=1)
    _write_synthetic_shard(data_dir / "val" / "shard_1.npz", seed=2)

    checkpoint = tmp_path / "policies" / "c920_obj.pt"
    backbone = _FakeDinoBackbone()
    history = train(
        data_dir,
        checkpoint,
        epochs=1,
        batch_size=2,
        device="cpu",
        workers=0,
        backbone=backbone,
    )

    assert len(history) == 1
    metrics = history[0]
    for key in ("train_loss", "val_loss", "obj_vis_acc", "obj_med_cm", "diam_mae_mm", "bowl_med_cm", "empty_fp"):
        assert math.isfinite(metrics[key])
    assert checkpoint.is_file()

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert "head" in payload

    monkeypatch.setattr("sim.multi_object_vision.load_dino_backbone", lambda device: backbone.to(device).eval())
    estimator = C920ObjectEstimator(checkpoint, device="cpu")
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    result = estimator(frame, order="bgr")
    assert set(result) == {"obj_cm", "obj_vis", "obj_diam_cm", "bowl_cm", "bowl_vis"}
    assert all(math.isfinite(v) for v in (*result["obj_cm"], result["obj_vis"], result["obj_diam_cm"], *result["bowl_cm"], result["bowl_vis"]))
    assert 0.0 <= result["obj_vis"] <= 1.0
    assert 0.0 <= result["bowl_vis"] <= 1.0
    assert result["obj_diam_cm"] > 0.0


def test_snap_c920_obj_compiles_and_is_read_only():
    snap_path = Path(__file__).resolve().parents[1] / "experiments" / "multi_obj" / "snap_c920_obj.py"
    py_compile.compile(str(snap_path), doraise=True)
    source = snap_path.read_text()
    assert "servo_bus" not in source
    assert "so101.session" not in source
