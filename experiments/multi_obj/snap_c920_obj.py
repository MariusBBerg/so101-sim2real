"""Read-only live test of C920ObjectEstimator (c920_obj.pt) on real desk objects. ZERO servo access; torque stays OFF.

Auto-detects the overhead C920 camera (640x360), snaps fresh frames on Enter, saves each frame under
data/multi_obj_c920_snaps/, and prints live predictions from c920_obj.pt alongside frozen c920.pt (v2).

Run in your own terminal:  .venv/bin/python -m experiments.multi_obj.snap_c920_obj
"""

import re
import time

import cv2

import config
from sim.multi_object_vision import C920ObjectEstimator
from sim.pickup_vision import C920PickupEstimator
from so101.cameras import actual_size, find_wrist_camera, open_camera

C920_SIZE = config.PICKUP_5CA_REAL["c920_size"]
C920_OBJ = config.POLICY_DIR / "multi_object_vision" / "c920_obj.pt"
V2 = config.POLICY_DIR / "pickup_vision" / "c920.pt"
OUT_DIR = config.DATA_DIR / "multi_obj_c920_snaps"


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


def _detect_c920():
    wrist_idx, sizes = find_wrist_camera(max_index=4)
    print(f"Detected cameras (640x360 probe): {sizes}")
    candidates = [i for i, sz in sizes.items() if sz == C920_SIZE and i != wrist_idx]
    if len(candidates) == 1:
        return candidates[0]
    raw = input("Could not auto-detect C920 uniquely. Enter C920 camera index (blank to quit): ").strip()
    return int(raw) if raw else None


def main():
    if not C920_OBJ.exists():
        raise SystemExit(f"Missing {C920_OBJ}")
    c920_idx = _detect_c920()
    if c920_idx is None:
        return

    obj_est = C920ObjectEstimator(str(C920_OBJ))
    v2_est = C920PickupEstimator(str(V2)) if V2.exists() else None
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = open_camera(c920_idx, *C920_SIZE, settle_frames=8)
    print(f"Opened C920 camera index={c920_idx} actual={actual_size(cap)}")
    if actual_size(cap) != C920_SIZE:
        print(f"  WARNING: C920 returned {actual_size(cap)} instead of {C920_SIZE} (16:9 expected)")
    print("Read-only mode (no servos touched). Place objects on the desk by hand.")
    print("Type a short label (e.g. 'die_18_0', 'airtag_20_5', 'empty_desk') and press Enter to snap. 'q' to quit.\n")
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
                print("  ERROR: failed to read frame from C920 camera.")
                continue
            path = _unique_path(OUT_DIR, slug)
            cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

            res = obj_est(bgr, order="bgr")
            ox, oy = res["obj_cm"]
            bx, by = res["bowl_cm"]
            print(
                f"  c920_obj: obj=({ox:5.1f}, {oy:+5.1f}) cm diam={res['obj_diam_cm']:4.1f} cm "
                f"p={res['obj_vis']:.3f} | bowl=({bx:5.1f}, {by:+5.1f}) cm p={res['bowl_vis']:.3f}"
            )
            if v2_est is not None:
                v2 = v2_est(bgr, order="bgr")
                vx, vy = v2["ball_cm"]
                vbx, vby = v2["bowl_cm"]
                print(
                    f"  v2 (c920): ball=({vx:5.1f}, {vy:+5.1f}) cm p={v2['ball_vis']:.3f} "
                    f"| bowl=({vbx:5.1f}, {vby:+5.1f}) cm p={v2['bowl_vis']:.3f}"
                )
            print(f"  saved -> {path.name}\n")
            idx += 1
    finally:
        cap.release()


if __name__ == "__main__":
    main()
