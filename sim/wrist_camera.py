"""The real wrist camera's view in sim (Step 5c, plans/step5_pickup.md): candidate poses / fields of view and the
ball's visible fraction.

The real camera (OV9732 board, M12 wide lens, strapped-on ANHOYA mount) is not where the Menagerie `wrist_cam` is:
the Menagerie camera looks much further forward. CANDIDATES were fitted (2026-11-22, LAB_NOTES) to the real
pre-grasp frames of data/pickup_session1/20261122_094150/ (mark_*_wrist.jpg): rig edges that persist across 8 frames
(cup edge-on, moving jaw) + the ball's circle at (14, 0) and (19, 0). The fit does NOT determine the field of view:
55-70 deg vertical fit equally well (the camera's distance and pitch trade off against it). Hence several candidates:
a result that depends on which one is true is not trusted until an intrinsic (checkerboard) calibration exists.
Positions / quaternions are in the camera_mount body frame (a child of the gripper, rigid with the cup), fovy in
degrees; the lens's distortion is not modelled (pinhole).
"""

import mujoco
import numpy as np

CANDIDATES = {
    "fov55": {"pos": (0.00384, 0.09046, -0.0644), "quat": (0.81476, -0.57511, -0.06777, 0.02886), "fovy": 55.0},
    "fov65": {"pos": (0.00344, 0.06866, -0.0622), "quat": (0.85338, -0.51179, -0.09617, 0.02371), "fovy": 65.0},
    "fov70": {"pos": (0.00414, 0.06186, -0.0616), "quat": (0.86605, -0.48995, -0.09542, 0.02843), "fovy": 70.0},
}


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
