"""Step 5c.2: checkerboard calibration of the wrist camera (intrinsics K + lens distortion). CAMERA ONLY: no servo bus,
the arm is not touched. The user runs it.

Why: the session-1 frames do not determine the wrist camera's field of view (55-70 deg vertical fit equally well,
LAB_NOTES 2026-11-22), and the M12 wide lens likely distorts. With K and the distortion known, real frames are
undistorted to a centred pinhole camera (so101/cameras.py), which MuJoCo renders exactly with `fovy`.

Steps:
  1. The checkerboard image is written to outputs/checkerboard_10x7.png: show it full screen on a phone / tablet
     (flat; brightness up; tilt to avoid glare), or print it and glue it flat to card. The square size does not matter.
  2. The wrist camera is found by its fingerprint (so101/cameras.find_wrist_camera); you confirm it in the live view.
     Leave the camera on the arm: unstrapping it would change the mount the sim fits.
  3. Live view: the detected corners are drawn; green tint = area already covered. SPACE saves a view (only when
     the board is found), q finishes and calibrates, ESC quits without calibrating. Aim for >= 15 views: the board
     tilted (up to ~45 deg) in different directions, near and far, and especially near the image's EDGES and CORNERS
     (distortion is largest there). The cup and jaw cover the bottom of the image: cover what is visible.
  4. Output: data/wrist_cam_calib/<timestamp>/ (view_XX.png + calib.json; a new folder, never reused) and a
     side-by-side raw | undistorted preview of a session-1 frame in outputs/.

Run from the repo root:  .venv/bin/python -m experiments.pickup.wrist_cam_calib
"""

import json
import math
import time

import cv2
import numpy as np

import config
from so101.cameras import actual_size, find_wrist_camera, load_undistortion, open_camera, pinhole_focal

S = config.WRIST_CAM_CALIB
PREVIEW_FRAME = config.DATA_DIR / "pickup_session1" / "20261122_094150" / "mark_14_0_wrist.jpg"


def make_board(path, inner=S["board"], square_px=120, margin_px=120):
    cols, rows = inner[0] + 1, inner[1] + 1
    img = np.full((rows * square_px + 2 * margin_px, cols * square_px + 2 * margin_px), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y, x = margin_px + r * square_px, margin_px + c * square_px
                img[y:y + square_px, x:x + square_px] = 0
    cv2.imwrite(str(path), img)


def choose_camera():
    index, sizes = find_wrist_camera()
    print(f"Cameras (index: size returned when asked for 640x360): {sizes}")
    if index is None:
        typed = input("Wrist camera not found by its fingerprint (960x540). Type its index (or Enter to quit): ").strip()
        return int(typed) if typed else None
    print(f"Wrist camera: index {index}. Check it in the live view.")
    return index


def capture(cap, folder):
    w, h = S["size"]
    coverage = np.zeros((h, w), np.uint8)
    views = []
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            return views
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, S["board"])
        show = frame.copy()
        show[coverage > 0] = (0.6 * show[coverage > 0] + [0, 100, 0]).astype(np.uint8)
        if found:
            cv2.drawChessboardCorners(show, S["board"], corners, found)
        cv2.putText(show, f"views {len(views)}/{S['min_views']}  covered {coverage.mean() / 2.55:.0f}%  "
                    f"{'BOARD FOUND: SPACE saves' if found else 'no board'}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imshow("wrist camera calibration (SPACE save, q calibrate, ESC quit)", show)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found:
            path = folder / f"view_{len(views):02d}.png"
            cv2.imwrite(str(path), frame)                       # the raw frame, lossless
            views.append(corners.reshape(-1, 2))
            cv2.fillConvexPoly(coverage, cv2.convexHull(corners.reshape(-1, 2).astype(np.int32)), 255)
            print(f"  saved {path.name}")
        elif key == ord("q"):
            return views
        elif key == 27:
            return None


def calibrate(views):
    w, h = S["size"]
    cols, rows = S["board"]
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)          # unit squares: K does not depend on the size
    obj = [grid] * len(views)
    img = [v.astype(np.float32).reshape(-1, 1, 2) for v in views]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, (w, h), None, None)
    per_view = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        projected, _ = cv2.projectPoints(o, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((projected - i) ** 2, axis=2)))))
    f_pin = pinhole_focal(K, dist, (w, h))
    return {
        "size": [w, h], "board_inner_corners": list(S["board"]), "views": len(views), "rms_px": float(rms),
        "per_view_rms_px": per_view, "K": K.tolist(), "dist": dist.ravel().tolist(),
        "raw_fovy_deg": math.degrees(2 * math.atan(h / 2 / K[1, 1])),
        "raw_fovx_deg": math.degrees(2 * math.atan(w / 2 / K[0, 0])),
        "principal_offset_px": [float(K[0, 2] - w / 2), float(K[1, 2] - h / 2)],
        "pinhole": {"focal_px": float(f_pin), "fovy_deg": math.degrees(2 * math.atan(h / 2 / f_pin)),
                    "note": "the undistorted, centred, square-pixel image (so101/cameras.load_undistortion): "
                            "the sim camera's fovy"},
    }


def main():
    folder = S["dir"] / time.strftime("%Y%m%d_%H%M%S")
    if folder.exists():
        raise SystemExit(f"{folder} exists: never overwrite data")
    board_path = config.ROOT / "outputs" / f"checkerboard_{S['board'][0] + 1}x{S['board'][1] + 1}.png"
    board_path.parent.mkdir(exist_ok=True)
    make_board(board_path)
    print(f"Checkerboard: {board_path} ({S['board'][0]} x {S['board'][1]} inner corners)")
    index = choose_camera()
    if index is None:
        return
    cap = open_camera(index, *S["size"])
    size = actual_size(cap)
    if size != tuple(S["size"]):
        cap.release()
        raise SystemExit(f"The camera gives {size}, not {S['size']}: K would not fit the runtime mode.")
    folder.mkdir(parents=True)
    try:
        views = capture(cap, folder)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if views is None:
        print(f"Quit without calibrating. Saved views stay in {folder}.")
        return
    if len(views) < S["min_views"]:
        print(f"Only {len(views)} views (want >= {S['min_views']}); calibrating anyway, treat it as rough.")
    if len(views) < 4:
        print("Too few views to calibrate.")
        return
    result = calibrate(views)
    result.update(camera_index=index, started=folder.name)
    calib_path = folder / "calib.json"
    json.dump(result, open(calib_path, "w"), indent=1)
    print(f"\nSaved {calib_path}")
    print(f"  views {result['views']}, reprojection RMS {result['rms_px']:.2f} px (worst view "
          f"{max(result['per_view_rms_px']):.2f}); good: < 0.5 px")
    print(f"  raw: fovy {result['raw_fovy_deg']:.1f} deg, fovx {result['raw_fovx_deg']:.1f} deg, principal point "
          f"offset {np.round(result['principal_offset_px'], 1).tolist()} px, dist {np.round(result['dist'], 3).tolist()}")
    print(f"  undistorted centred pinhole (the sim's camera): fovy {result['pinhole']['fovy_deg']:.1f} deg")
    if PREVIEW_FRAME.exists():
        map1, map2, _ = load_undistortion(calib_path)
        raw = cv2.imread(str(PREVIEW_FRAME))
        preview = config.ROOT / "outputs" / f"wrist_undistort_preview_{folder.name}.jpg"
        cv2.imwrite(str(preview), np.hstack([raw, cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)]))
        print(f"  preview (raw | undistorted session-1 frame): {preview}")


if __name__ == "__main__":
    main()
