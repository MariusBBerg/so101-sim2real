"""The real wrist camera's view in sim (Step 5c, plans/step5_pickup.md): candidate poses, the housing hidden from
the camera, and the ball's visible fraction.

The real camera (OV9732 board, M12 lens, strapped-on ANHOYA mount) is not where the Menagerie `wrist_cam` is: the
Menagerie camera looks much further forward. Intrinsics come from a checkerboard calibration
(data/wrist_cam_calib/20261122_104703/calib.json): real frames are undistorted to a centred pinhole with vertical FOV
43.1 deg (so101/cameras.load_undistortion), which the sim renders with `fovy`.
The POSE is not pinned down (LAB_NOTES 2026-11-22): an edge + ball fit to the undistorted session-1 pre-grasp frames
(experiments/pickup/wrist_cam_fit.py, FOV fixed, jaw at the commanded 2600) lands on different poses from different
random starts at nearly equal cost (21.9-24.5): pitch within ~22 deg, position within ~4 cm. CANDIDATES holds those
four (PROVISIONAL): a result that depends on which one is true is not trusted until a hand-eye calibration exists.
Positions / quaternions are in the camera_mount body frame (a child of the gripper, rigid with the cup), fovy in deg.
The first candidates (55 / 65 / 70 deg, raw frames) were void: their renders included the camera's own lens model.
"""

import mujoco
import numpy as np

CANDIDATES = {   # fitted at the calibrated pinhole FOV, seeds 0-3 (cost 24.3 / 24.5 / 21.9 / 23.4)
    "s0": {"pos": (-0.00283, 0.0876, -0.03663), "quat": (0.89132, -0.44068, -0.10307, 0.02697), "fovy": 43.137},
    "s1": {"pos": (0.01075, 0.11276, -0.06761), "quat": (0.80536, -0.59229, -0.01812, 0.01615), "fovy": 43.137},
    "s2": {"pos": (0.00369, 0.10687, -0.05932), "quat": (0.83113, -0.55179, -0.06844, 0.00827), "fovy": 43.137},
    "s3": {"pos": (0.00327, 0.09575, -0.02846), "quat": (0.90135, -0.42707, -0.07196, -0.00316), "fovy": 43.137},
}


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
