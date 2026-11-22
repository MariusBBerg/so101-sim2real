"""Cameras on the Mac (read-only hardware: no servo bus here).

- open_camera: AVFoundation capture at a requested size, exposure settled.
- find_wrist_camera: camera indices change between runs on macOS (LAB_NOTES 2026-11-22, session 1), so the wrist
  camera is found by a fingerprint: asked for 640x360 it returns 960x540 (it has no 640x360 mode); the C920 returns
  640x360.
- undistortion: the wrist camera's M12 wide lens is calibrated with a checkerboard
  (experiments/pickup/wrist_cam_calib.py). Real frames are undistorted with a precomputed cv2.remap lookup to a
  CENTRED, square-pixel pinhole camera: exactly MuJoCo's camera model, so the sim needs only `fovy`. The focal length
  is chosen so the undistorted image has no invalid (black) pixels; the cost is a strip lost at the edges.
"""

import json

import cv2
import numpy as np

WRIST_FINGERPRINT = ((640, 360), (960, 540))      # requested size -> the size the wrist camera returns


def open_camera(index, width, height, settle_frames=5):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(settle_frames):                # let the exposure settle
        cap.read()
    return cap


def actual_size(cap):
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def find_wrist_camera(max_index=4):
    """(wrist index or None, {index: size returned for the 640x360 request}). None if zero or several match."""
    requested, wrist_size = WRIST_FINGERPRINT
    sizes = {}
    for index in range(max_index):
        cap = open_camera(index, *requested, settle_frames=1)
        ok, _ = cap.read()
        if ok:
            sizes[index] = actual_size(cap)
        cap.release()
    matches = [i for i, size in sizes.items() if size == wrist_size]
    return (matches[0] if len(matches) == 1 else None), sizes


def pinhole_focal(K, dist, size):
    """The largest focal length (px) of a centred pinhole camera whose every pixel maps inside the real image."""
    w, h = size
    n = 200
    xs, ys = np.linspace(0, w - 1, n), np.linspace(0, h - 1, n)

    def undistort(points):
        return cv2.undistortPoints(points.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)

    top, bottom = undistort(np.c_[xs, np.zeros(n)]), undistort(np.c_[xs, np.full(n, h - 1)])
    left, right = undistort(np.c_[np.zeros(n), ys]), undistort(np.c_[np.full(n, w - 1), ys])
    # Each real image edge, undistorted, bounds the pinhole image: its innermost point limits the half-width / -height
    # (normalized units). Conservative for barrel distortion (the edges bow inward after undistortion).
    half_x = min(np.min(-left[:, 0]), np.min(right[:, 0]))
    half_y = min(np.min(-top[:, 1]), np.min(bottom[:, 1]))
    return max((w / 2) / half_x, (h / 2) / half_y)


def load_undistortion(calib_path):
    """(map1, map2, fovy_deg) for cv2.remap(frame, map1, map2, cv2.INTER_LINEAR), from a wrist_cam_calib calib.json."""
    c = json.load(open(calib_path))
    K, dist, (w, h) = np.array(c["K"]), np.array(c["dist"]), c["size"]
    f = c["pinhole"]["focal_px"]
    new_K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_16SC2)
    return map1, map2, c["pinhole"]["fovy_deg"]
