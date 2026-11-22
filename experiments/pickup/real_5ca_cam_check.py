"""Step 5c-A.4 pre-flight: READ-ONLY dual-camera check (ZERO servo bus access, torque stays OFF).

Opens C920 at 640x360 (16:9, matching Step 4b and c920.pt) and wrist camera at 640x480 (undistorted to fovy 43.14 deg).
1. Framing preview: saves outputs/preview_5ca_c920.jpg and outputs/preview_5ca_wrist.jpg and opens them in Preview so
   you verify the robot base is centered in 16:9 and the entire pickup + throw table area is in view.
2. Interactive loop: press Enter to capture & run c920.pt (ball + bowl), head_v4.pt (bowl), and wrist.pt (ball_cup_m
   + p_wrist), printing exact cm/mm estimates and saving the wrist back-projection overlay so you can check:
     - c920.pt ball_cm vs ruler marks,
     - head_v4.pt vs c920.pt bowl_cm,
     - live p_wrist on empty table vs ball under glare (to confirm config.PICKUP_5CA_REAL['wrist_vis_thresh']).

Run in your own terminal:  .venv/bin/python -m experiments.pickup.real_5ca_cam_check
"""

import math
import subprocess

import cv2
import numpy as np

import config
from experiments.pickup.check_session1_vision import _project_cup_rel_to_wrist_px
from sim.pickup_vision import C920PickupEstimator, WristBallEstimator
from sim.vision_model import Estimator as BowlEstimator
from so101.cameras import actual_size, find_wrist_camera, load_undistortion, open_camera

S = config.PICKUP_5CA_REAL


def detect_cameras():
    """Find wrist camera by fingerprint (640x360 -> 960x540) and C920 as the remaining 640x360 camera."""
    wrist_idx, sizes = find_wrist_camera(max_index=4)
    print(f"Detected cameras (640x360 probe): {sizes}")
    c920_candidates = [i for i, sz in sizes.items() if sz == (640, 360) and i != wrist_idx]
    c920_idx = c920_candidates[0] if len(c920_candidates) == 1 else config.THROW_4B_CAMERA_INDEX
    if wrist_idx is None:
        text = input("Could not auto-detect wrist camera uniquely. Type WRIST index (blank to quit): ").strip()
        if not text:
            return None, None
        wrist_idx = int(text)
    if c920_idx == wrist_idx:
        text = input("Type C920 camera index (blank to quit): ").strip()
        if not text:
            return None, None
        c920_idx = int(text)
    print(f"Using C920 index={c920_idx} ({S['c920_size']}), WRIST index={wrist_idx} ({S['wrist_size']})")
    return c920_idx, wrist_idx


def open_dual_cameras(c920_idx, wrist_idx):
    c920 = open_camera(c920_idx, *S["c920_size"], settle_frames=8)
    wrist = open_camera(wrist_idx, *S["wrist_size"], settle_frames=8)
    print(f"Opened C920 actual={actual_size(c920)}, WRIST actual={actual_size(wrist)}")
    if actual_size(c920) != S["c920_size"]:
        print(f"  WARNING: C920 returned {actual_size(c920)} instead of {S['c920_size']} (16:9 required for c920.pt!)")
    if actual_size(wrist) != S["wrist_size"]:
        print(f"  WARNING: WRIST returned {actual_size(wrist)} instead of {S['wrist_size']} (calib.json expects 640x480!)")
    return c920, wrist


def read_fresh(cap, flush=2):
    """Drain stale AVFoundation buffer frames and return the latest BGR frame."""
    frame = None
    for _ in range(flush):
        ok, f = cap.read()
        if ok:
            frame = f
    return frame


def preview_framing(c920, wrist, map1, map2):
    out_dir = config.ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    p_c920 = out_dir / "preview_5ca_c920.jpg"
    p_wrist = out_dir / "preview_5ca_wrist.jpg"
    while True:
        fc = read_fresh(c920, flush=4)
        fw = read_fresh(wrist, flush=4)
        if fc is not None:
            # Draw subtle center guide line to help center the robot base in 16:9
            vis = fc.copy()
            h, w = vis.shape[:2]
            cv2.line(vis, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
            cv2.imwrite(str(p_c920), vis)
            subprocess.run(["open", str(p_c920)], check=False)
        if fw is not None:
            und = cv2.remap(fw, map1, map2, cv2.INTER_LINEAR)
            cv2.imwrite(str(p_wrist), und)
        try:
            ans = input("\n>>> C920 16:9 framing preview opened (yellow line = center). Check robot base centered & "
                        "10-40 cm table area visible.\n    Enter = OK, 'r' = re-capture, 'q' = quit: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print()
            return False
        if ans.startswith("q"):
            return False
        if not ans.startswith("r"):
            return True


def main():
    print("=== Step 5c-A.4 READ-ONLY Dual-Camera Check (no servo bus, torque stays OFF) ===")
    c920_idx, wrist_idx = detect_cameras()
    if c920_idx is None:
        return
    map1, map2, fovy = load_undistortion(S["wrist_calib"])
    print(f"Loaded wrist undistortion (fovy={fovy:.2f} deg) and models ...")
    c920_est = C920PickupEstimator(S["c920_ckpt"])
    bowl_est = BowlEstimator(S["throw_head"])
    wrist_est = WristBallEstimator(S["wrist_ckpt"], device="cpu")
    c920, wrist = open_dual_cameras(c920_idx, wrist_idx)

    out_dir = config.ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    try:
        if not preview_framing(c920, wrist, map1, map2):
            return
        print("\nInteractive check (place ball on ruler marks, test empty table, or hold wrist cam over ball):")
        print("  Enter = capture & evaluate | 'o' = open latest wrist overlay | 'q' = quit")
        step = 0
        while True:
            try:
                cmd = input("\n>>> [Enter / 'o' / 'q']: ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print()
                break
            if cmd.startswith("q"):
                break
            if cmd.startswith("o"):
                subprocess.run(["open", str(out_dir / "cam_check_wrist_latest.jpg")], check=False)
                continue
            step += 1
            fc = read_fresh(c920, flush=3)
            fw = read_fresh(wrist, flush=3)
            if fc is None or fw is None:
                print("  Camera read failed; retry.")
                continue
            und = cv2.remap(fw, map1, map2, cv2.INTER_LINEAR)

            c_res = c920_est(fc, order="bgr")
            bx, by, bp = bowl_est(fc, order="bgr")
            rel_m, wp = wrist_est(und, order="bgr")

            print(f"  [{step:02d}] C920 (c920.pt)   ball=({c_res['ball_cm'][0]:5.1f}, {c_res['ball_cm'][1]:+5.1f}) cm "
                  f"p={c_res['ball_vis']:.3f} | bowl=({c_res['bowl_cm'][0]:5.1f}, {c_res['bowl_cm'][1]:+5.1f}) cm "
                  f"p={c_res['bowl_vis']:.3f}")
            print(f"       C920 (head_v4)   bowl=({bx:5.1f}, {by:+5.1f}) cm p={bp:.3f}")
            print(f"       WRIST (wrist.pt) rel=({rel_m[0]*1000:+5.1f}, {rel_m[1]*1000:+5.1f}, {rel_m[2]*1000:+5.1f}) mm "
                  f"|rel|={np.linalg.norm(rel_m)*1000:5.1f} mm  p={wp:.3f} "
                  f"(thresh={S['wrist_vis_thresh']:.2f} -> {'SEEN' if wp >= S['wrist_vis_thresh'] else 'not seen'})")

            # Save wrist back-projection overlay for visual check
            vis = und.copy()
            u, v, r, depth = _project_cup_rel_to_wrist_px(rel_m, vis.shape[1], vis.shape[0])
            color = (0, 255, 0) if wp >= S["wrist_vis_thresh"] else (0, 165, 255)
            if depth > 0.02 and 0 <= r < 500:
                cv2.circle(vis, (int(round(u)), int(round(v))), int(round(r)), color, 2)
                cv2.drawMarker(vis, (int(round(u)), int(round(v))), color, cv2.MARKER_CROSS, 14, 2)
            cv2.putText(vis, f"p={wp:.3f} rel=({rel_m[0]*1000:+.0f},{rel_m[1]*1000:+.0f},{rel_m[2]*1000:+.0f})mm",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imwrite(str(out_dir / "cam_check_wrist_latest.jpg"), vis)
            cv2.imwrite(str(out_dir / "cam_check_c920_latest.jpg"), fc)
    finally:
        c920.release()
        wrist.release()
        print("Cameras released. Torque was never touched.")


if __name__ == "__main__":
    main()
