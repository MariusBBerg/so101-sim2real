"""The hand-eye solve and its camera conventions (experiments/pickup/wrist_handeye.py) on synthetic views.

Not circular: the board's pixels come from MuJoCo's own camera geometry (cam_xmat / cam_xpos, looks along -z, y up),
then solvePnP (OpenCV convention) -> calibrateHandEye -> to_mujoco_camera must give back the camera that was set."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from experiments.pickup.wrist_handeye import (Kinematics, board_in_world, board_points, board_pose, consistency,
                                               solve, to_mujoco_camera)
from sim.wrist_camera import WRIST_CAMERA, set_wrist_camera

F, W, H = 607.0, 640, 480
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
SQUARE = 0.012


def mujoco_pixels(model, data, world_points):
    c = model.camera("wrist_cam").id
    rel = (world_points - data.cam_xpos[c]) @ data.cam_xmat[c].reshape(3, 3)       # camera frame
    depth = -rel[:, 2]
    assert (depth > 0).all()
    return np.c_[W / 2 + F * rel[:, 0] / depth, H / 2 - F * rel[:, 1] / depth]


def test_hand_eye_recovers_the_mujoco_camera():
    rng = np.random.default_rng(1)
    true = WRIST_CAMERA
    kin = Kinematics()
    m, d = kin.model, kin.data
    set_wrist_camera(m, true)
    base = {1: 1375, 2: 1814, 3: 2615, 4: 2827, 5: 1948, 6: 2600}       # the (14, 0) pre-grasp
    kin.mount_pose(base)
    mujoco.mj_camlight(m, d)
    c = m.camera("wrist_cam").id
    # The board lies 15 cm in front of the camera at the base pose, flat in the world (z up), fixed for all views.
    centre = d.cam_xpos[c] - d.cam_xmat[c].reshape(3, 3)[:, 2] * 0.15
    grid = board_points(SQUARE)
    board_world = grid - grid.mean(0) + centre
    mounts, boards = [], []
    for _ in range(15):
        counts = {k: v + (rng.normal() * 60 if k in (1, 4, 5) else rng.normal() * 25) for k, v in base.items()}
        mounts.append(kin.mount_pose(counts))
        mujoco.mj_camlight(m, d)
        pixels = mujoco_pixels(m, d, board_world) + rng.normal(size=(len(grid), 2)) * 0.2
        Rt, tt, rms = board_pose(pixels, SQUARE, K)
        assert rms < 1.0
        boards.append((Rt, tt))
    results = solve(mounts, boards)
    for name, (Rc, tc) in results.items():
        got = to_mujoco_camera(Rc, tc, true["fovy"])
        # Andreff is the least accurate method here (2.7 mm with this camera; 47 mm off on the real data, not used)
        limit = 0.005 if name == "andreff" else 0.002
        assert np.linalg.norm(np.subtract(got["pos"], true["pos"])) < limit, name
        angle = np.degrees((R.from_quat(np.roll(got["quat"], -1)).inv() * R.from_quat(np.roll(true["quat"], -1))).magnitude())
        assert angle < 0.5, name
        check = consistency(board_in_world(mounts, boards, Rc, tc))
        assert check["origin_spread_mm_max"] < 3 and check["board_tilt_from_table_deg"] < 1, name
