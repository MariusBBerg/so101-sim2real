"""Step 5c.2: fit the real wrist camera's pose and vertical FOV to the session-1 pre-grasp frames. Sim only.

Result and method: LAB_NOTES 2026-11-22 (wrist-camera fit); the candidates are written by hand into
sim/wrist_camera.py. Real rig edges = Canny edges present in all 8 frames (rigid to the camera, backgrounds differ);
sim rig edges = label boundaries of a segmentation render (gripper, cup, moving jaw). Cost = chamfer both ways
(zip-tie region masked) + the ball's circle (Hough) at (14, 0), (19, 0); (17, 10) was nudged, its ball is left out.
Pose is an offset from the Menagerie wrist_cam (cm, rotation vector in deg, camera frame) at a fixed FOV.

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

FOVS = (55, 60, 65, 70, 75, 85)
D = "data/pickup_session1/20261122_094150/"


def _edges(n):
    g = cv2.GaussianBlur(cv2.imread(D + n + "_wrist.jpg", 0), (5, 5), 0)
    return cv2.dilate(cv2.Canny(g, 30, 90), np.ones((5, 5), np.uint8)) > 0


_marks = [_edges(n) for n in ("mark_14_0", "mark_19_0", "mark_17_10")]
_opens = [_edges(n) for n in ("p2", "v7_start", "p2_ruler", "handoff_01", "handoff_05")]
_fixed = np.logical_and.reduce(_marks + _opens)
_jaw26 = np.logical_and.reduce(_marks) & ~_fixed
W, H = 640, 480
s = json.load(open(D + "session.json"))
real_edges = (_fixed | _jaw26).astype(np.uint8)
zip_mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(zip_mask, [np.array([[0, 200], [215, 200], [215, 480], [0, 480]])], 1)   # zip ties + strap: not in the sim
real_edges[zip_mask > 0] = 0
dt_real = cv2.distanceTransform((1 - real_edges).astype(np.uint8), cv2.DIST_L2, 5)
real_pts = np.argwhere(real_edges > 0)
balls = {"14,0": (346, 229, 100), "19,0": (355, 284, 109), "17,10": (325, 160, 121)}

m = pickup_spec(cup_collision="fine").compile()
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

def set_cam(p):
    m.cam_pos[cam] = pos0 + p[:3] / 100                    # cm
    rq = (r0 * R.from_rotvec(np.radians(p[3:6]))).as_quat()  # deg, in the camera frame
    m.cam_quat[cam] = rq[[3, 0, 1, 2]]
    m.cam_fovy[cam] = p[6]

def render(name, q, xy):
    d.qpos[:6] = q; d.qpos[bq:bq + 7] = [xy[0], xy[1], BALL_RADIUS, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    rend.update_scene(d, camera=cam)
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

def fit(fov, seed=0, n_random=150):
    rng = np.random.default_rng(seed)
    cands = [np.zeros(6)] + [rng.normal(size=6) * [1.5, 1.5, 1.5, 20, 15, 20] for _ in range(n_random)]
    scored = sorted(((cost(np.r_[c, fov]), i) for i, c in enumerate(cands)))[:3]
    best = None
    for _, i in scored:
        x0 = cands[i]
        simplex = np.vstack([x0] + [x0 + np.eye(6)[k] * [1, 1, 1, 10, 10, 10][k] for k in range(6)])
        r = minimize(lambda x: cost(np.r_[x, fov]), x0, method="Nelder-Mead",
                     options={"maxfev": 600, "xatol": 0.02, "fatol": 0.02, "initial_simplex": simplex})
        if best is None or r.fun < best.fun: best = r
    return best

def main():
    for fov in FOVS:
        best = fit(float(fov))
        c, parts = cost(np.r_[best.x, fov], True)
        print(f"fov {fov}: cost {c:.2f}  offset cm/deg {np.round(best.x, 2).tolist()}  parts {np.round(parts, 1).tolist()}", flush=True)


if __name__ == "__main__":
    main()
