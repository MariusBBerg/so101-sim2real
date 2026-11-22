"""Step 5c.2: hand-eye calibration of the wrist camera's mount pose. READ-ONLY: torque stays off, nothing moves by
itself, no register is ever written. The user runs it.

Why: the session-1 frames do not pin down where the camera sits on the gripper (LAB_NOTES 2026-11-22: four poses fit
equally well, ~22 deg / ~4 cm apart). Hand-eye uses no rig geometry: a checkerboard lies still on the table, the user
poses the arm by hand, and each view pairs the gripper's pose (encoders -> forward kinematics, calibrated mapping)
with the board's pose in the camera (solvePnP). cv2.calibrateHandEye solves the camera -> camera_mount transform.

Steps:
  1. Lay the phone FLAT on the table showing outputs/checkerboard_10x7.png, full screen, brightness up. It must not
     move during the session. Type the size of one square in mm (measure across all 10 squares and divide).
  2. Torque off (checked). Hold the arm by hand so the wrist camera sees the WHOLE board, 10-25 cm above it.
  3. Live view (undistorted): corners drawn; the rotation to the nearest saved view is shown. SPACE saves (only if
     the board is found, the arm is still, and the encoders do not move during the grab), q solves, ESC quits.
     >= 15 views. Vary ROTATION, not only position: wrist roll (+-40 deg), wrist flex (+-25 deg), pan (+-30 deg),
     board seen from different sides; heights 10-25 cm. Pure sideways moves add nothing.
  4. Output: data/wrist_handeye/<timestamp>/ (view_XX.png raw frames + session.json; a new folder, never reused),
     then the solve: all 5 OpenCV methods (they must agree), the board's world pose per view (it lay still: spread =
     the residual; it lies flat at table height: a check of the kinematics too), and an overlay of the solved camera
     on the undistorted session-1 frames (outputs/wrist_handeye_overlay_<timestamp>.jpg).
To re-solve a saved session: set config.WRIST_HANDEYE["solve_folder"].

Run from the repo root:  .venv/bin/python -m experiments.pickup.wrist_handeye
"""

import json
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

import config
from sim.pickup_model import pickup_spec
from sim.throw_model import BALL_RADIUS, counts_to_angles
from sim.vision_scene import cm_to_world
from sim.wrist_camera import hide_housing, set_wrist_camera
from so101.cameras import actual_size, find_wrist_camera, load_undistortion, open_camera

S = config.WRIST_HANDEYE
BOARD = config.WRIST_CAM_CALIB["board"]          # inner corners (9, 6)
SIZE = config.WRIST_CAM_CALIB["size"]            # (640, 480)
METHODS = {"tsai": cv2.CALIB_HAND_EYE_TSAI, "park": cv2.CALIB_HAND_EYE_PARK, "horaud": cv2.CALIB_HAND_EYE_HORAUD,
           "andreff": cv2.CALIB_HAND_EYE_ANDREFF, "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS}
CV_TO_MJ = np.diag([1.0, -1.0, -1.0])            # OpenCV camera (x right, y down, looks +z) -> MuJoCo (y up, looks -z)
SESSION1 = config.DATA_DIR / "pickup_session1" / "20261122_094150"


# ---- the pinhole camera of the undistorted frames ----

def pinhole():
    """(map1, map2, K, fovy) of the centred pinhole the frames are undistorted to (so101/cameras.py)."""
    map1, map2, fovy = load_undistortion(S["calib"])
    w, h = SIZE
    f = (h / 2) / np.tan(np.radians(fovy) / 2)
    return map1, map2, np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), fovy


def board_points(square_m):
    cols, rows = BOARD
    grid = np.zeros((cols * rows, 3))
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return grid


def detect(undistorted_bgr):
    found, corners = cv2.findChessboardCornersSB(cv2.cvtColor(undistorted_bgr, cv2.COLOR_BGR2GRAY), BOARD)
    return corners.reshape(-1, 2) if found else None


def board_pose(corners, square_m, K):
    """(R board -> camera, t m, reprojection RMS px), OpenCV camera frame, zero distortion (undistorted frame)."""
    pts = board_points(square_m)
    ok, rvec, tvec = cv2.solvePnP(pts, corners.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
    projected, _ = cv2.projectPoints(pts, rvec, tvec, K, None)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - corners) ** 2, axis=1))))
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), rms


# ---- forward kinematics: the camera_mount body's pose in the world ----

class Kinematics:
    def __init__(self):
        self.model = pickup_spec(cup_collision="coarse").compile()
        self.data = mujoco.MjData(self.model)
        self.mount = self.model.body("camera_mount").id

    def mount_pose(self, counts):
        """(R mount -> world, t m) for encoder counts {motor: count} (calibrated mapping)."""
        self.data.qpos[:6] = counts_to_angles({int(k): float(v) for k, v in counts.items()}, calibrated=True)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xmat[self.mount].reshape(3, 3).copy(), self.data.xpos[self.mount].copy()


# ---- the solve (pure maths; tested on synthetic views in tests/test_wrist_handeye.py) ----

def solve(mount_poses, board_poses):
    """mount_poses: [(R mount->world, t)], board_poses: [(R board->cam, t)] (OpenCV camera frame).
    Returns {method: (R cam->mount, t cam->mount)} in the OpenCV camera frame."""
    Rg = [p[0] for p in mount_poses]
    tg = [p[1].reshape(3, 1) for p in mount_poses]
    Rt = [p[0] for p in board_poses]
    tt = [p[1].reshape(3, 1) for p in board_poses]
    out = {}
    for name, method in METHODS.items():
        Rc, tc = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
        out[name] = (Rc, tc.ravel())
    return out


def to_mujoco_camera(R_cam2mount, t_cam2mount, fovy):
    """sim/wrist_camera.py parameters (camera_mount frame, MuJoCo camera convention)."""
    q = R.from_matrix(R_cam2mount @ CV_TO_MJ).as_quat()           # x, y, z, w
    return {"pos": tuple(float(v) for v in t_cam2mount), "quat": (float(q[3]), float(q[0]), float(q[1]), float(q[2])),
            "fovy": float(fovy)}


def board_in_world(mount_poses, board_poses, R_c2m, t_c2m):
    """The board's pose in the world from each view: [(R board->world, t)]."""
    out = []
    for (Rg, tg), (Rt, tt) in zip(mount_poses, board_poses):
        R_c2w, t_c2w = Rg @ R_c2m, Rg @ t_c2m + tg
        out.append((R_c2w @ Rt, R_c2w @ tt + t_c2w))
    return out


def consistency(world):
    """Spread of the board's world pose across views (it lay still) and its flatness / height."""
    origins = np.array([t for _, t in world])
    normals = np.array([Rb[:, 2] for Rb, _ in world])
    mean_normal = normals.mean(0) / np.linalg.norm(normals.mean(0))
    spread_mm = np.linalg.norm(origins - origins.mean(0), axis=1) * 1000
    angles = np.degrees(np.arccos(np.clip(normals @ mean_normal, -1, 1)))
    tilt = np.degrees(np.arccos(min(abs(mean_normal[2]), 1.0)))
    return {"origin_spread_mm_median": float(np.median(spread_mm)), "origin_spread_mm_max": float(spread_mm.max()),
            "normal_spread_deg_median": float(np.median(angles)), "normal_spread_deg_max": float(angles.max()),
            "board_tilt_from_table_deg": float(tilt), "board_height_mm": float(origins[:, 2].mean() * 1000)}


# ---- capture (read-only bus) ----

def read_counts(bus, n=3):
    reads = [bus.positions() for _ in range(n)]
    return {m: int(np.median([r[m] for r in reads])) for m in reads[0]}


def ask_square_mm():
    if S["square_mm"]:
        return float(S["square_mm"])
    while True:
        text = input("Size of ONE board square in mm, as shown on the phone (measure 10 squares, divide by 10): ").strip()
        try:
            value = float(text)
            if 3 < value < 60:
                return value
        except ValueError:
            pass
        print("  A number between 3 and 60, please.")


def capture(bus, cap, folder, square_mm, maps, K, kin):
    saved, record = [], []
    rotations = []                                   # mount rotations of the saved views (for the diversity hint)
    while True:
        counts = read_counts(bus, 1)
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            return record
        und = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
        corners = detect(und)
        Rm, _ = kin.mount_pose(counts)
        nearest = min((np.degrees(np.linalg.norm(R.from_matrix(Rm.T @ r).as_rotvec())) for r in rotations), default=None)
        show = und.copy()
        if corners is not None:
            cv2.drawChessboardCorners(show, BOARD, corners.reshape(-1, 1, 2).astype(np.float32), True)
        hint = "first view" if nearest is None else f"rotation to nearest saved view {nearest:.0f} deg"
        if nearest is not None and nearest < S["min_rotation_deg"]:
            hint += ": ROTATE MORE (roll / flex / pan)"
        lines = [f"views {len(record)}/{S['min_views']}  {'BOARD FOUND: SPACE saves' if corners is not None else 'no board (whole board in view?)'}",
                 hint, "counts " + " ".join(f"{m}:{c}" for m, c in counts.items())]
        for i, text in enumerate(lines):
            cv2.putText(show, text, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.imshow("wrist hand-eye (SPACE save, q solve, ESC quit)", show)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and corners is not None:
            before = read_counts(bus)
            for _ in range(3):                       # flush buffered frames: the saved frame is taken after `before`
                cap.read()
            ok, frame = cap.read()
            after = read_counts(bus)
            motion = max(abs(before[m] - after[m]) for m in before)
            und = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
            corners = detect(und) if ok else None
            if not ok or corners is None or motion > S["max_motion_counts"]:
                print(f"  refused: {'board lost in the saved frame' if corners is None else f'arm moved {motion} counts'}; hold still")
                continue
            name = f"view_{len(record):02d}.png"
            cv2.imwrite(str(folder / name), frame)   # the RAW frame, lossless
            record.append({"file": name, "counts_before": before, "counts_after": after})
            rotations.append(kin.mount_pose(before)[0])
            json.dump({"square_mm": square_mm, "calib": str(S["calib"]), "views": record},
                      open(folder / "session.json", "w"), indent=1)
            print(f"  saved {name} (motion {motion} counts)")
        elif key == ord("q"):
            return record
        elif key == 27:
            return None


# ---- solve a saved session + checks + overlay ----

def solve_folder(folder):
    folder = Path(folder)
    session = json.load(open(folder / "session.json"))
    square_m = session["square_mm"] / 1000
    map1, map2, K, fovy = pinhole()
    kin = Kinematics()
    mount_poses, board_poses, used = [], [], []
    for v in session["views"]:
        und = cv2.remap(cv2.imread(str(folder / v["file"])), map1, map2, cv2.INTER_LINEAR)
        corners = detect(und)
        if corners is None:
            print(f"  {v['file']}: board not found, skipped")
            continue
        Rt, tt, rms = board_pose(corners, square_m, K)
        if rms > 1.0:
            print(f"  {v['file']}: PnP reprojection {rms:.2f} px > 1, skipped")
            continue
        counts = {int(m): (v["counts_before"][m] + v["counts_after"][m]) / 2 for m in v["counts_before"]}
        mount_poses.append(kin.mount_pose(counts))
        board_poses.append((Rt, tt))
        used.append(v["file"])
    print(f"\n{len(used)} views used")
    results = solve(mount_poses, board_poses)
    report = {"views_used": used, "methods": {}}
    print("Camera in the camera_mount frame, per method (pos mm; the methods must agree):")
    for name, (Rc, tc) in results.items():
        params = to_mujoco_camera(Rc, tc, fovy)
        check = consistency(board_in_world(mount_poses, board_poses, Rc, tc))
        report["methods"][name] = {"params": params, "check": check}
        print(f"  {name:10s} pos {np.round(np.array(params['pos']) * 1000, 1).tolist()}  quat "
              f"{np.round(params['quat'], 4).tolist()}  board spread {check['origin_spread_mm_median']:.1f} mm "
              f"(max {check['origin_spread_mm_max']:.1f}), normal {check['normal_spread_deg_median']:.2f} deg, "
              f"tilt {check['board_tilt_from_table_deg']:.1f} deg, height {check['board_height_mm']:.1f} mm")
    positions = np.array([r["params"]["pos"] for r in report["methods"].values()])
    rotations = [R.from_matrix(Rc) for Rc, _ in results.values()]
    rot_spread = max(np.degrees((r.inv() * rotations[0]).magnitude()) for r in rotations)
    print(f"Method agreement: position spread {np.ptp(positions, 0).max() * 1000:.1f} mm, rotation {rot_spread:.2f} deg")
    best = min(report["methods"], key=lambda k: report["methods"][k]["check"]["origin_spread_mm_median"])
    report["chosen"] = best
    json.dump(report, open(folder / "solve.json", "w"), indent=1)
    print(f"Chosen (smallest board spread): {best}; saved {folder / 'solve.json'}")
    overlay(report["methods"][best]["params"], config.ROOT / "outputs" / f"wrist_handeye_overlay_{folder.name}.jpg")
    return report


def overlay(params, path):
    """The solved camera over the undistorted session-1 pre-grasp frames: sim rig (gripper, cup, moving jaw) red,
    sim ball blue (ball at its mark; (17, 10) was nudged)."""
    from sim.throw_cup import CUP_BODY, MOVING_JAW
    map1, map2, _, _ = pinhole()
    m = pickup_spec(cup_collision="fine").compile()
    option = hide_housing(m)
    set_wrist_camera(m, params)
    d = mujoco.MjData(m)
    w, h = SIZE
    rend = mujoco.Renderer(m, h, w)
    rend.enable_segmentation_rendering()
    rig = [m.body(n).id for n in ("gripper", CUP_BODY, MOVING_JAW)]
    bq = m.jnt_qposadr[m.body("ball").jntadr[0]]
    session = json.load(open(SESSION1 / "session.json"))
    tiles = []
    for mk in session["marks"]:
        d.qpos[:6] = counts_to_angles({int(k): float(v) for k, v in mk["pregrasp"].items()}, calibrated=True)
        xy = cm_to_world(*mk["mark_cm"])
        d.qpos[bq:bq + 7] = [xy[0], xy[1], BALL_RADIUS, 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        rend.update_scene(d, camera="wrist_cam", scene_option=option)
        seg = rend.render()[:, :, 0]
        body = np.where(seg >= 0, m.geom_bodyid[np.clip(seg, 0, None)], -1)
        img = cv2.remap(cv2.imread(str(SESSION1 / f"mark_{mk['name'].replace(',', '_')}_wrist.jpg")), map1, map2,
                        cv2.INTER_LINEAR)
        for mask, colour in ((np.isin(body, rig), (0, 0, 140)), (seg == m.geom("ball").id, (140, 0, 0))):
            img[mask] = np.clip(0.5 * img[mask] + colour, 0, 255).astype(np.uint8)
            edges = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150) > 0
            img[edges] = (0, 0, 255) if colour[2] else (255, 0, 0)
        tiles.append(img)
    cv2.imwrite(str(path), np.hstack(tiles))
    print(f"Overlay (undistorted session-1 frames, sim rig red, sim ball blue): {path}")


def main():
    if S["solve_folder"]:
        solve_folder(S["solve_folder"])
        return
    import serial
    from so101.servo_bus import BAUDRATE, ServoBus
    folder = S["dir"] / time.strftime("%Y%m%d_%H%M%S")
    if folder.exists():
        raise SystemExit(f"{folder} exists: never overwrite data")
    maps_k = pinhole()
    maps, K = maps_k[:2], maps_k[2]
    kin = Kinematics()
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        bus.verify_torque(0)        # raises if any motor has torque on: this script must never hold the arm
        print("Torque is off on all motors. Nothing will move by itself; this script never writes to the arm.")
        square_mm = ask_square_mm()
        index, sizes = find_wrist_camera()
        print(f"Cameras (index: size returned for 640x360): {sizes}")
        if index is None:
            typed = input("Wrist camera not found by its fingerprint. Type its index (Enter quits): ").strip()
            if not typed:
                return
            index = int(typed)
        cap = open_camera(index, *SIZE)
        if actual_size(cap) != tuple(SIZE):
            size = actual_size(cap)
            cap.release()
            raise SystemExit(f"The camera gives {size}, not {SIZE}: the calibration would not fit.")
        folder.mkdir(parents=True)
        try:
            record = capture(bus, cap, folder, square_mm, maps, K, kin)
        finally:
            cap.release()
            cv2.destroyAllWindows()
    if record is None:
        print(f"Quit without solving. Saved views stay in {folder}.")
        return
    if len(record) < 3:
        print("Too few views to solve.")
        return
    if len(record) < S["min_views"]:
        print(f"Only {len(record)} views (want >= {S['min_views']}): solving anyway, treat it as rough.")
    solve_folder(folder)


if __name__ == "__main__":
    main()
