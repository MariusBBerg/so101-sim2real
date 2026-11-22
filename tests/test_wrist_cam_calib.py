"""Offline checks of the wrist-camera calibration maths (experiments/pickup/wrist_cam_calib.py, so101/cameras.py)
on synthetic views: a known camera with barrel distortion."""

import json

import cv2
import numpy as np

from experiments.pickup.wrist_cam_calib import S, calibrate
from so101.cameras import load_undistortion

W, H = S["size"]
K_TRUE = np.array([[380.0, 0, 330], [0, 381.0, 235], [0, 0, 1]])
DIST_TRUE = np.array([-0.32, 0.12, 0.001, -0.0005, -0.02])


def synthetic_views(n=20, seed=0):
    rng = np.random.default_rng(seed)
    cols, rows = S["board"]
    grid = np.zeros((cols * rows, 3))
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    grid -= grid.mean(0)
    views = []
    while len(views) < n:
        rvec = rng.normal(size=3) * [0.5, 0.5, 0.3]
        tvec = np.r_[rng.normal(size=2) * 2.5, rng.uniform(9, 16)]
        pts, _ = cv2.projectPoints(grid, rvec, tvec, K_TRUE, DIST_TRUE)
        pts = pts.reshape(-1, 2)
        if (pts[:, 0] > 5).all() and (pts[:, 0] < W - 5).all() and (pts[:, 1] > 5).all() and (pts[:, 1] < H - 5).all():
            views.append(pts + rng.normal(size=pts.shape) * 0.2)
    return views


def test_calibration_recovers_camera_and_pinhole_has_no_invalid_pixels(tmp_path):
    result = calibrate(synthetic_views())
    K = np.array(result["K"])
    assert result["rms_px"] < 0.4
    assert np.allclose(K[[0, 1], [0, 1]], K_TRUE[[0, 1], [0, 1]], rtol=0.02)
    assert np.allclose(K[:2, 2], K_TRUE[:2, 2], atol=5)
    assert abs(result["dist"][0] - DIST_TRUE[0]) < 0.03
    path = tmp_path / "calib.json"
    json.dump(result, open(path, "w"))
    map1, map2, fovy = load_undistortion(path)
    xy = cv2.convertMaps(map1, map2, cv2.CV_32FC2)[0]
    assert (xy[..., 0] >= -0.5).all() and (xy[..., 0] <= W - 0.5).all()
    assert (xy[..., 1] >= -0.5).all() and (xy[..., 1] <= H - 0.5).all()
    # Tight: the pinhole should use most of the real image (not a needlessly narrow crop).
    assert xy[..., 0].min() < 25 or xy[..., 0].max() > W - 25 or xy[..., 1].min() < 25 or xy[..., 1].max() > H - 25
    # The pinhole's fovy cannot exceed the lens's true vertical extent (barrel distortion makes that extent LARGER
    # than the raw 2 atan(h / 2 fy), so the raw value is not a bound).
    ends = cv2.undistortPoints(np.array([[[K_TRUE[0, 2], 0.0]], [[K_TRUE[0, 2], H - 1.0]]]), K_TRUE, DIST_TRUE)
    true_fovy = np.degrees(np.arctan(-ends[0, 0, 1]) + np.arctan(ends[1, 0, 1]))
    assert 40 < fovy <= true_fovy + 0.5
