"""Step 5c-A.2: zero-shot real sanity check (read-only, torque off) on saved Session 1 & Step 4b G1-G8 frames.

Evaluates:
1. WristBallEstimator (policies/pickup_vision/wrist.pt) on undistorted Session 1 wrist frames:
   - handoff_01..08_wrist.jpg: ball physically seated in cup (exact ground truth rel_cup ~ (0, 0, 0) mm!)
   - mark_14_0 / mark_19_0 / mark_17_10_wrist.jpg: pre-grasp frames + back-projected 3D ball overlay saved to outputs/
   - p2_wrist.jpg: negative check (no ball visible)
2. C920PickupEstimator (policies/pickup_vision/c920.pt) on:
   - Session 1 mark_14_0 / 19_0 / 17_10_c920.jpg vs ruler marks (14, 0), (19, 0), (17, 10) cm
   - Step 4b gate frames (data/throw_4b_gate/ P1..P4 x G1..G8 + empty) for bowl_xy accuracy vs head_v4.pt

Run from repo root:  .venv/bin/python -m experiments.pickup.check_session1_vision
"""

import json
import math

import cv2
import mujoco
import numpy as np

import config
from sim.pickup_model import ball_rest_in_cup, build_pickup_model
from sim.pickup_vision import C920PickupEstimator, WristBallEstimator
from sim.throw_cup import CUP_BODY
from sim.throw_model import BALL_RADIUS
from sim.wrist_camera import WRIST_CAMERA, set_wrist_camera
from so101.cameras import load_undistortion

SESSION1 = config.DATA_DIR / "pickup_session1" / "20261122_094150"
CALIB = config.DATA_DIR / "wrist_cam_calib" / "20261122_104703" / "calib.json"
WRIST_CKPT = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
C920_CKPT = config.POLICY_DIR / "pickup_vision" / "c920.pt"


def _project_cup_rel_to_wrist_px(rel_cup_m, w=640, h=480):
    """Project a cup-seat-frame 3D point (m) into the undistorted pinhole wrist camera (WRIST_CAMERA)."""
    model = build_pickup_model()
    set_wrist_camera(model, WRIST_CAMERA)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    cup = model.body(CUP_BODY).id
    cam = model.camera("wrist_cam").id
    cr = data.xmat[cup].reshape(3, 3)
    ball_world = data.xpos[cup] + cr @ (np.asarray(ball_rest_in_cup(), float) + np.asarray(rel_cup_m, float))
    crot = data.cam_xmat[cam].reshape(3, 3)
    rel_cam = crot.T @ (ball_world - data.cam_xpos[cam])
    depth = -rel_cam[2]
    f = h / 2.0 / math.tan(math.radians(WRIST_CAMERA["fovy"]) / 2.0)
    u = w / 2.0 + f * rel_cam[0] / depth
    v = h / 2.0 - f * rel_cam[1] / depth
    r = f * BALL_RADIUS / math.sqrt(max(depth ** 2 - BALL_RADIUS ** 2, 1e-12))
    return u, v, r, depth


def check_wrist():
    if not WRIST_CKPT.exists():
        print(f"[skip] {WRIST_CKPT} not found")
        return
    est = WristBallEstimator(WRIST_CKPT, device="cpu")
    map1, map2, fovy = load_undistortion(CALIB)
    print(f"=== WRIST ZERO-SHOT CHECK ({WRIST_CKPT.name}, undistorted fovy={fovy:.2f} deg) ===")

    # 1. Seated handoff frames (ground truth rel_cup ~ (0, 0, 0) mm)
    errs = []
    for k in range(1, 9):
        img = cv2.imread(str(SESSION1 / f"handoff_{k:02d}_wrist.jpg"))
        und = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        rel_m, p = est(und, order="bgr")
        e_mm = float(np.linalg.norm(rel_m) * 1000.0)
        errs.append(e_mm)
        print(f"  handoff_{k:02d} (seated ~0,0,0): rel={np.round(rel_m * 1000, 1)} mm  |rel|={e_mm:5.1f} mm  p={p:.3f}")
    print(f"  -> Seated median |rel|: {np.median(errs):.1f} mm, max: {np.max(errs):.1f} mm")

    # 2. Pre-grasp mark frames + visual back-projection overlay
    out_dir = config.ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    for name in ("mark_14_0", "mark_19_0", "mark_17_10"):
        img = cv2.imread(str(SESSION1 / f"{name}_wrist.jpg"))
        und = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        rel_m, p = est(und, order="bgr")
        u, v, r, depth = _project_cup_rel_to_wrist_px(rel_m, und.shape[1], und.shape[0])
        vis = und.copy()
        if depth > 0.02:
            cv2.circle(vis, (int(round(u)), int(round(v))), int(round(r)), (0, 255, 0), 2)
            cv2.drawMarker(vis, (int(round(u)), int(round(v))), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        out_path = out_dir / f"session1_wrist_pred_{name}.jpg"
        cv2.imwrite(str(out_path), vis)
        print(f"  {name:10s}: rel={np.round(rel_m * 1000, 1)} mm (|rel|={np.linalg.norm(rel_m)*1000:.1f} mm) "
              f"p={p:.3f}  px=({u:.0f},{v:.0f}, r={r:.0f}) -> {out_path.name}")

    # 3. Negative check (P2 looking at monitor/room, no ball)
    img = cv2.imread(str(SESSION1 / "p2_wrist.jpg"))
    und = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
    rel_m, p = est(und, order="bgr")
    print(f"  p2_wrist (no ball): p={p:.3f}, rel={np.round(rel_m * 1000, 1)} mm")


def check_c920():
    if not C920_CKPT.exists():
        print(f"[skip] {C920_CKPT} not found")
        return
    est = C920PickupEstimator(C920_CKPT)
    print(f"\n=== C920 ZERO-SHOT CHECK ({C920_CKPT.name}) ===")

    # 1. Session 1 ball ruler marks
    session = json.loads((SESSION1 / "session.json").read_text())
    for m in session["marks"]:
        fname = f"mark_{m['name'].replace(',', '_')}_c920.jpg"
        img = cv2.imread(str(SESSION1 / fname))
        res = est(img, order="bgr")
        truth = m["mark_cm"]
        bx, by = res["ball_cm"]
        err = math.hypot(bx - truth[0], by - truth[1])
        print(f"  session1 {fname:22s}: truth={truth}  pred=({bx:5.1f}, {by:5.1f}) cm  err={err:4.2f} cm  "
              f"p_ball={res['ball_vis']:.3f}  p_bowl={res['bowl_vis']:.3f} ({m['ball']})")

    # 2. Step 4b G1-G8 gate frames (bowl_xy accuracy at v7_start)
    from experiments.throw.vision_gate import GATE, shots
    from sim.throw_bowl import aim
    band_errs, g7_ref, g8_ref, empty_ok = [], 0, 0, 0
    for pose, name, mark in shots():
        p = GATE["dir"] / f"{pose}_{name}.jpg"
        if not p.exists():
            continue
        res = est(cv2.imread(str(p)), order="bgr")
        rx, ry, pv = res["bowl_cm"][0], res["bowl_cm"][1], res["bowl_vis"]
        ref = pv < 0.5 or not (29.75 <= aim(rx, ry)["line_cm"] <= 37.25)
        if name in ("G1", "G2", "G3", "G4", "G5", "G6"):
            band_errs.append(math.inf if pv < 0.5 else math.hypot(rx - mark[0], ry - mark[1]))
        elif name == "G7":
            g7_ref += int(ref)
        elif name == "G8":
            g8_ref += int(ref)
        elif name == "empty":
            empty_ok += int(pv < 0.5)
    if band_errs:
        be = np.array(band_errs)
        print(f"  Step 4b G1-G6 bowl ({len(be)} frames): median={np.median(be):.2f} cm, p90={np.percentile(be, 90):.2f} cm, "
              f"max={be.max():.2f} cm, <=2cm: {int((be <= 2.0).sum())}/{len(be)} | "
              f"G7 ref={g7_ref}/4, G8 ref={g8_ref}/4, empty={empty_ok}/4")


if __name__ == "__main__":
    check_wrist()
    check_c920()
