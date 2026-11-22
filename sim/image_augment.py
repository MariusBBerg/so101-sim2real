"""Image-space augmentations for the Step 5c student's rendered frames (sim/pickup_scene.py). RGB uint8 in, out.

What the renderer cannot or should not do, seen in the real session-1 wrist frames (LAB_NOTES 2026-11-22):
- zip-tie heads: rigid to the wrist camera, so always in the same image region. Measured on the undistorted real
  frames (640x480): an upper head at ~(165, 275), ~50 x 60 px, and a lower one at ~(144, 393), ~25 x 30 px, white,
  with a strap running down-left. Drawn procedurally (no real pixels), placed with jitter, sometimes left out.
- glare: a strong specular patch on the table (below the ball in mark_14_0): additive soft blobs.
- darker frames with harder light than the sim draws: exposure, gamma, contrast, per-channel gain, vignetting.
- the real sensor: blur (also softens the sim's jagged shadow-map edges), noise, JPEG artefacts.
Coordinates scale with the image size (nominal 640x480 for the wrist camera).
"""

import cv2
import numpy as np

ZIP_HEADS = (((165, 275), (50, 60)), ((144, 393), (25, 30)))   # (centre x, y), (width, height) px at 640x480
ZIP_JITTER_PX = 15
ZIP_P = 0.85                     # share of wrist frames with the zip ties drawn
GLARE_P = 0.6


def _photometric(img, rng, dark_bias):
    """Exposure (gain, gamma), contrast, per-channel gain; dark_bias > 0 shifts towards darker frames."""
    x = img.astype(np.float32) / 255
    gain = rng.uniform(0.45, 1.25) * (1 - dark_bias * rng.uniform(0, 0.4))
    gamma = rng.uniform(0.75, 1.5)
    x = np.clip(x * gain, 0, 1) ** gamma
    contrast = rng.uniform(0.75, 1.35)
    x = (x - x.mean()) * contrast + x.mean()
    x *= 1 + rng.uniform(-0.12, 0.12, 3)                     # colour cast
    return np.clip(x, 0, 1)


def _vignette(x, rng):
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    return x * (1 - rng.uniform(0, 0.35) * np.clip(r - 0.4, 0, None) ** 2)[..., None]


def _glare(x, rng):
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(rng.integers(1, 3)):
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.3, 1.0) * h       # mostly the lower part (the table)
        sx, sy = rng.uniform(0.03, 0.2) * w, rng.uniform(0.03, 0.15) * h
        blob = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2)
        x = x + rng.uniform(0.3, 1.0) * blob[..., None] * np.r_[1, 1, rng.uniform(0.9, 1.1)]
    return np.clip(x, 0, 1)


def _zip_ties(x, rng):
    h, w = x.shape[:2]
    s = np.array([w / 640, h / 480])
    layer = np.zeros((h, w), np.float32)
    for (cx, cy), (bw, bh) in ZIP_HEADS:
        if rng.random() < 0.1:
            continue
        centre = (np.array([cx, cy]) + rng.uniform(-ZIP_JITTER_PX, ZIP_JITTER_PX, 2)) * s
        size = np.array([bw, bh]) * rng.uniform(0.8, 1.2, 2) * s
        box = cv2.boxPoints(((float(centre[0]), float(centre[1])), (float(size[0]), float(size[1])), float(rng.uniform(-30, 30))))
        cv2.fillConvexPoly(layer, box.astype(np.int32), 1.0)
        end = centre + np.array([-rng.uniform(60, 140), rng.uniform(20, 90)]) * s          # the strap, down-left
        cv2.line(layer, tuple(int(v) for v in centre), tuple(int(v) for v in end), 1.0, max(1, int(rng.uniform(5, 10) * s[0])))
    layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.8, 2.0))[..., None]
    shade = rng.uniform(0.55, 1.0) * np.r_[1, 1, rng.uniform(0.95, 1.05)]       # lit or in shadow, near-white
    return x * (1 - layer) + layer * shade


def _sensor(x, rng):
    img = (x * 255).astype(np.uint8)
    sigma = rng.uniform(0, 1.6)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(45, 95))])   # BGR
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def augment_wrist(rgb, rng):
    x = _photometric(rgb, rng, dark_bias=1.0)
    x = _vignette(x, rng)
    if rng.random() < GLARE_P:
        x = _glare(x, rng)
    if rng.random() < ZIP_P:
        x = _zip_ties(x, rng)
    return _sensor(x, rng)


def augment_c920(rgb, rng):
    x = _photometric(rgb, rng, dark_bias=0.3)
    x = _vignette(x, rng)
    if rng.random() < 0.15:
        x = _glare(x, rng)
    return _sensor(x, rng)
