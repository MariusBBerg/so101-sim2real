"""Read-only live test of WristObjectNet (wrist_obj.pt) on real desk objects. ZERO servo access; torque stays OFF.

Auto-detects the wrist camera, undistorts each frame with the calibrated pinhole map, saves it under
data/multi_obj_real_snaps/, and prints live predictions from wrist_obj.pt alongside frozen wrist.pt (v2).

Run in your own terminal:  .venv/bin/python -m experiments.multi_obj.snap_wrist_obj
"""

import re
import time

import cv2
import numpy as np

import config
from sim.multi_object_vision import WristObjectEstimator
from sim.pickup_vision import WRIST_H, WRIST_W, WristBallEstimator
from so101.cameras import actual_size, find_wrist_camera, load_undistortion, open_camera

S = config.PICKUP_5CA_REAL
WRIST_OBJ = config.POLICY_DIR / "multi_object_vision" / "wrist_obj.pt"
V2 = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
OUT_DIR = config.DATA_DIR / "multi_obj_real_snaps"


def _read_fresh(cap, flush=4):
    frame = None
    for _ in range(flush):
        ok, f = cap.read()
        if ok:
            frame = f
    return frame


def _unique_path(directory, slug):
    stamp = time.strftime("%H%M%S")
    base = directory / f"{stamp}_{slug}.jpg"
    if not base.exists():
        return base
    i = 2
    while (directory / f"{stamp}_{slug}_{i}.jpg").exists():
        i += 1
    return directory / f"{stamp}_{slug}_{i}.jpg"


def main():
    if not WRIST_OBJ.exists():
        raise SystemExit(f"Missing {WRIST_OBJ}")
    wrist_idx, sizes = find_wrist_camera(max_index=4)
    print(f"Detected cameras (640x360 probe): {sizes}")
    if wrist_idx is None:
        raw = input("Could not auto-detect wrist camera uniquely. Enter wrist camera index (blank to quit): ").strip()
        if not raw:
            return
        wrist_idx = int(raw)

    map1, map2, _ = load_undistortion(S["wrist_calib"])
    obj_est = WristObjectEstimator(str(WRIST_OBJ), device="cpu")
    v2_est = WristBallEstimator(str(V2), device="cpu") if V2.exists() else None
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = open_camera(wrist_idx, *S["wrist_size"], settle_frames=8)
    print(f"Opened wrist camera index={wrist_idx} actual={actual_size(cap)}")
    print("Read-only mode (no servos touched). Position the arm & object by hand.")
    print("Type a short label (e.g. 'die_cup', 'airtag_table', 'empty_wall') and press Enter to snap. 'q' to quit.\n")
    try:
        idx = 1
        while True:
            try:
                label = input(f"[{idx}] label (or 'q' to quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if label.lower() in {"q", "quit", "exit"}:
                break
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_") or f"snap_{idx:02d}"
            bgr = _read_fresh(cap)
            if bgr is None:
                print("  ERROR: failed to read frame from wrist camera.")
                continue
            undist = cv2.remap(bgr, map1, map2, cv2.INTER_LINEAR)
            path = _unique_path(OUT_DIR, slug)
            cv2.imwrite(str(path), undist, [cv2.IMWRITE_JPEG_QUALITY, 94])

            rgb = cv2.resize(cv2.cvtColor(undist, cv2.COLOR_BGR2RGB), (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
            rel, ext, p = obj_est(rgb, order="rgb")
            dist_mm = float(np.linalg.norm(rel) * 1000)
            seated = p >= 0.5 and dist_mm < 30.0
            print(
                f"  wrist_obj: p={p:.2f} | dist={dist_mm:5.1f}mm | rel={np.round(rel * 1000, 1)} mm "
                f"| size={np.round(ext * 1000, 1)} mm | seated={'YES' if seated else 'no'}"
            )
            if v2_est is not None:
                r2, p2 = v2_est(rgb, order="rgb")
                d2 = float(np.linalg.norm(r2) * 1000)
                print(f"  v2 (ball): p={p2:.2f} | dist={d2:5.1f}mm | rel={np.round(r2 * 1000, 1)} mm")
            print(f"  saved -> {path.name}\n")
            idx += 1
    finally:
        cap.release()


if __name__ == "__main__":
    main()
