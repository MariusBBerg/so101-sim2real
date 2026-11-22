"""The real wrist camera's view in sim (Step 5c, plans/step5_pickup.md): its pose and field of view, the housing
hidden from the camera, and the ball's visible fraction.

WRIST_CAMERA is the real camera (locked 2026-11-22, LAB_NOTES):
- intrinsics: checkerboard calibration (data/wrist_cam_calib/20261122_104703/calib.json); real frames are undistorted
  to a centred pinhole with vertical FOV 43.137 deg (so101/cameras.load_undistortion), which MuJoCo renders as fovy.
- pose: hand-eye calibration (data/wrist_handeye/20261122_112106/solve.json, Daniilidis; experiments/pickup/
  wrist_handeye.py): 15 views; Tsai / Park / Horaud / Daniilidis agree within ~1 mm and ~1 deg (Andreff off by 47 mm,
  not used); the board's world pose spread 3.9 mm median; it lies 6.6 mm above the table (the phone's thickness).
  Checked on the session-1 frames: the cup and both jaws (rigid to the camera) line up; the ball (through the arm's
  kinematics, commanded counts, torque-held sag) is off by ~1.6-2.0 cm sideways and ~1.0-1.4 cm up.
Position / quaternion in the camera_mount body frame (a child of the gripper), MuJoCo camera convention.
The earlier edge-fit candidates (55-70 deg, then 4 poses at 43.1 deg) are superseded: the edge fit could not pin the
pose down.
"""

import mujoco
import numpy as np

WRIST_CAMERA = {"pos": (-0.00573, 0.07375, 0.01073), "quat": (0.97061, -0.22404, -0.0876, 0.00761), "fovy": 43.137}
CANDIDATES = {"handeye": WRIST_CAMERA}      # the cameras a visibility run loops over (experiments/pickup/teacher_cpu.py)


HOUSING_GROUP = 5        # geom group of the camera's own housing: hidden in wrist-camera renders


def hide_housing(model):
    """Move the camera_mount body's geoms (the Menagerie mount mesh, PCB, lens and the lens-deep collision box) to
    HOUSING_GROUP (in place; group does not affect physics) and return an MjvOption that hides that group. The real
    camera cannot see its own housing; the sim's box would otherwise cover part of the view when the camera sits
    behind it."""
    body = model.body("camera_mount").id
    visible = (model.geom_bodyid == body) & (model.geom_group <= 2)   # the collision boxes (group 3) stay hidden
    model.geom_group[visible] = HOUSING_GROUP
    option = mujoco.MjvOption()
    option.geomgroup[HOUSING_GROUP] = 0
    return option


def set_wrist_camera(model, params, camera="wrist_cam"):
    """Move the model's wrist camera to one candidate (in place)."""
    c = model.camera(camera).id
    model.cam_pos[c] = params["pos"]
    model.cam_quat[c] = params["quat"]
    model.cam_fovy[c] = params["fovy"]


def ball_visibility(model, data, renderer, ball_geom, ball_radius, camera="wrist_cam"):
    """(visible fraction, in-frame fraction) of the ball in the wrist camera; data must be forwarded.

    visible fraction = ball pixels in the segmentation render / the pixels of the ball's projected disk inside the
    frame (occlusion by the cup, jaws, table). in-frame fraction = that disk's in-frame part / the whole disk. A ball
    behind the camera counts as 0 / 0. The renderer must have segmentation rendering enabled."""
    c = model.camera(camera).id
    h, w = renderer.height, renderer.width
    rot = data.cam_xmat[c].reshape(3, 3)
    rel = rot.T @ (data.geom_xpos[ball_geom] - data.cam_xpos[c])      # camera frame: looks along -z
    depth = -rel[2]
    if depth <= ball_radius:
        return 0.0, 0.0
    f = h / 2 / np.tan(np.radians(model.cam_fovy[c]) / 2)
    u, v = w / 2 + f * rel[0] / depth, h / 2 - f * rel[1] / depth
    r = f * ball_radius / np.sqrt(max(depth ** 2 - ball_radius ** 2, 1e-12))
    yy, xx = np.mgrid[0:h, 0:w]
    disk_in_frame = ((xx - u) ** 2 + (yy - v) ** 2 <= r * r).sum()
    in_frame = disk_in_frame / (np.pi * r * r)
    if disk_in_frame == 0:
        return 0.0, 0.0
    renderer.update_scene(data, camera=camera)
    seen = (renderer.render()[:, :, 0] == ball_geom).sum()
    return min(seen / disk_in_frame, 1.0), min(in_frame, 1.0)
