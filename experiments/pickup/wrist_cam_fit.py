"""Step 5c.2: fit the real wrist camera's pose and vertical FOV to the session-1 pre-grasp frames. Sim only.

Result and method: LAB_NOTES 2026-11-22 (wrist-camera fit); the candidates are written by hand into
sim/wrist_camera.py. Real rig edges = Canny edges present in all 8 frames (rigid to the camera, backgrounds differ);
sim rig edges = label boundaries of a segmentation render (gripper, cup, moving jaw). Cost = chamfer both ways
(zip-tie region masked) + the ball's circle (Hough) at (14, 0), (19, 0); (17, 10) was nudged, its ball is left out.
Pose is an offset from the Menagerie wrist_cam (cm, rotation vector in deg, camera frame) at a fixed FOV.
UNDISTORT = a wrist_cam_calib calib.json: every frame (and the zip-tie mask) is first undistorted to the centred
pinhole of so101/cameras.load_undistortion, and FOVS should hold that pinhole's fovy (LAB_NOTES: checkerboard
calibration). UNDISTORT = None fits raw frames. The camera's own housing (camera_mount geoms) is hidden in the
renders (sim/wrist_camera.hide_housing); the first fit (commit bfd8b6c) rendered the visual lens and mount, which
covered part of the view: its candidates are void (LAB_NOTES).

Run from the repo root:  .venv/bin/python -m experiments.pickup.wrist_cam_fit
"""

import json

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

from sim.pickup_model import pickup_spec
from sim.throw_cup import CUP_BODY, MOVING_JAW
from sim.throw_model import BALL_RADIUS, counts_to_angles
from sim.vision_scene import cm_to_world
from sim.wrist_camera import hide_housing
from so101.cameras import load_undistortion

UNDISTORT = "data/wrist_cam_calib/20261122_104703/calib.json"
FOVS = (43.137,)                 # the calibrated pinhole's fovy; first fit (UNDISTORT = None): 55, 60, 65, 70, 75, 85
D = "data/pickup_session1/20261122_094150/"
OVERLAY = "outputs/wrist_cam_fit_overlay.jpg"
SEEDS = (0, 1, 2)                # the pose must agree across random starts
JAW_FREE = False                 # True was degenerate: it opened the sim jaw out of view (LAB_NOTES)
_maps = load_undistortion(UNDISTORT)[:2] if UNDISTORT else None


def _frame(n, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(D + n + "_wrist.jpg", flags)
    return cv2.remap(img, *_maps, cv2.INTER_LINEAR) if _maps else img


def _edges(n):
    g = cv2.GaussianBlur(_frame(n, cv2.IMREAD_GRAYSCALE), (5, 5), 0)
    return cv2.dilate(cv2.Canny(g, 30, 90), np.ones((5, 5), np.uint8)) > 0


def _ball(n):
    """The ball's circle (x, y, r) px (Hough)."""
    g = cv2.medianBlur(_frame(n, cv2.IMREAD_GRAYSCALE), 7)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.5, 200, param1=80, param2=30, minRadius=60, maxRadius=170)
    x, y, r = c[0][0]
    return float(x), float(y), float(r)


_marks = [_edges(n) for n in ("mark_14_0", "mark_19_0", "mark_17_10")]
_opens = [_edges(n) for n in ("p2", "v7_start", "p2_ruler", "handoff_01", "handoff_05")]
_fixed = np.logical_and.reduce(_marks + _opens)
_jaw26 = np.logical_and.reduce(_marks) & ~_fixed
W, H = 640, 480
s = json.load(open(D + "session.json"))
real_edges = (_fixed | _jaw26).astype(np.uint8)
zip_mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(zip_mask, [np.array([[0, 200], [215, 200], [215, 480], [0, 480]])], 1)   # zip ties + strap: not in the sim
if _maps:                                     # the mask was drawn on raw frames: move it with them
    zip_mask = cv2.remap(zip_mask, *_maps, cv2.INTER_NEAREST)
real_edges[zip_mask > 0] = 0
dt_real = cv2.distanceTransform((1 - real_edges).astype(np.uint8), cv2.DIST_L2, 5)
real_pts = np.argwhere(real_edges > 0)
balls = {name: _ball(f"mark_{name.replace(',', '_')}") for name in ("14,0", "19,0", "17,10")}

m = pickup_spec(cup_collision="fine").compile()
scene_option = hide_housing(m)
d = mujoco.MjData(m)
rend = mujoco.Renderer(m, H, W); rend.enable_segmentation_rendering()
cam = m.camera("wrist_cam").id
bq = m.jnt_qposadr[m.body("ball").jntadr[0]]
rig_bodies = {m.body(n).id for n in ("gripper", CUP_BODY, MOVING_JAW)}
geom_body = m.geom_bodyid
ball_geom = m.geom("ball").id
pos0, quat0 = m.cam_pos[cam].copy(), m.cam_quat[cam].copy()
r0 = R.from_quat(quat0[[1, 2, 3, 0]])
states = []
for mk in s["marks"]:
    q = counts_to_angles({int(k): float(v) for k, v in mk["pregrasp"].items()}, calibrated=True)
    xy = cm_to_world(*mk["mark_cm"])
    states.append((mk["name"], q, xy))

_jaw_deg = [0.0]      # moving-jaw angle offset (deg) vs the commanded 2600: the real angle was not logged


def set_cam(p):
    m.cam_pos[cam] = pos0 + p[:3] / 100                    # cm
    rq = (r0 * R.from_rotvec(np.radians(p[3:6]))).as_quat()  # deg, in the camera frame
    m.cam_quat[cam] = rq[[3, 0, 1, 2]]
    m.cam_fovy[cam] = p[6]
    _jaw_deg[0] = p[7] if len(p) > 7 else 0.0

def render(name, q, xy):
    d.qpos[:6] = q; d.qpos[5] += np.radians(_jaw_deg[0]); d.qpos[bq:bq + 7] = [xy[0], xy[1], BALL_RADIUS, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    rend.update_scene(d, camera=cam, scene_option=scene_option)
    seg = rend.render()[:, :, 0]
    body = np.where(seg >= 0, geom_body[np.clip(seg, 0, None)], -1)
    rig = np.isin(body, list(rig_bodies))
    label = np.where(rig, body, -1).astype(np.int32)
    ball = seg == ball_geom
    return label, ball

def edges_of(label):
    l = label.astype(np.float32)
    ed = (np.abs(np.diff(l, axis=0, prepend=l[:1])) > 0) | (np.abs(np.diff(l, axis=1, prepend=l[:, :1])) > 0)
    ed[:2] = ed[-2:] = False; ed[:, :2] = ed[:, -2:] = False
    return ed

def cost(p, detail=False):
    set_cam(p)
    total, parts = 0.0, []
    for name, q, xy in states:
        label, ball = render(name, q, xy)
        ed = edges_of(label)
        ed[zip_mask > 0] = False
        if ed.sum() < 50:
            c_s2r, c_r2s = 30.0, 30.0
        else:
            c_s2r = np.minimum(dt_real[ed], 30).mean()
            dt_sim = cv2.distanceTransform((~ed).astype(np.uint8), cv2.DIST_L2, 5)
            c_r2s = np.minimum(dt_sim[real_pts[:, 0], real_pts[:, 1]], 30).mean()
        bx, by, br = balls[name]
        if name == "17,10":                       # nudged in the approach: its real place is not the mark
            c_ball = 0.0
        elif ball.sum() > 20:
            ys, xs = np.nonzero(ball)
            c_ball = (np.hypot(xs.mean() - bx, ys.mean() - by) + abs(np.sqrt(ball.sum() / np.pi) - br)) / 4
        else:
            c_ball = 30.0
        parts.append((c_s2r, c_r2s, c_ball)); total += c_s2r + c_r2s + c_ball
    return (total / 3, parts) if detail else total / 3

def fit(fov, seed=0, n_random=150, spread=(1.5, 1.5, 1.5, 20, 15, 20), jaw_free=False):
    """Best offset (6 values, + the jaw offset in deg if jaw_free) at a fixed FOV: random starts, then Nelder-Mead
    from the best 3."""
    rng = np.random.default_rng(seed)
    n = 7 if jaw_free else 6
    spread = np.r_[spread, 10.0][:n]
    steps = np.r_[1, 1, 1, 10, 10, 10, 5][:n]
    full = lambda x: np.r_[x[:6], fov, x[6:]]
    cands = [np.zeros(n)] + [rng.normal(size=n) * spread for _ in range(n_random)]
    scored = sorted(((cost(full(c)), i) for i, c in enumerate(cands)))[:3]
    best = None
    for _, i in scored:
        x0 = cands[i]
        simplex = np.vstack([x0] + [x0 + np.eye(n)[k] * steps[k] for k in range(n)])
        r = minimize(lambda x: cost(full(x)), x0, method="Nelder-Mead",
                     options={"maxfev": 900, "xatol": 0.02, "fatol": 0.02, "initial_simplex": simplex})
        if best is None or r.fun < best.fun: best = r
    return best

def overlay(p, path):
    """Real frames (undistorted if UNDISTORT) with the sim rig tinted red, the sim ball blue; real rig edges green,
    sim rig edges red."""
    set_cam(p)
    tiles = []
    for name, q, xy in states:
        label, ball = render(name, q, xy)
        img = _frame(f"mark_{name.replace(',', '_')}")
        img[label >= 0] = (0.5 * img[label >= 0] + [0, 0, 120]).astype(np.uint8)
        img[ball] = (0.5 * img[ball] + [120, 0, 0]).astype(np.uint8)
        img[real_edges > 0] = (0, 255, 0)
        img[edges_of(label)] = (0, 0, 255)
        tiles.append(img)
    cv2.imwrite(path, np.hstack(tiles))


def main():
    print(f"undistort: {UNDISTORT}; balls (x, y, r px): { {k: tuple(round(v) for v in b) for k, b in balls.items()} }")
    for fov in FOVS:
        for seed in SEEDS:
            best = fit(float(fov), seed, n_random=400, spread=(3, 3, 3, 25, 20, 25), jaw_free=JAW_FREE)
            p = np.r_[best.x[:6], fov, best.x[6:]]
            c, parts = cost(p, True)
            print(f"fov {fov} seed {seed}: cost {c:.2f}  offset cm/deg {np.round(best.x[:6], 2).tolist()}"
                  f"{f'  jaw {best.x[6]:+.1f} deg' if JAW_FREE else ''}  parts {np.round(parts, 1).tolist()}", flush=True)
            set_cam(p)
            print(f"  camera_mount frame: pos {np.round(m.cam_pos[cam], 5).tolist()} quat {np.round(m.cam_quat[cam], 5).tolist()}")
    overlay(p, OVERLAY)
    print(f"overlay (last FOV): {OVERLAY}")


if __name__ == "__main__":
    main()
