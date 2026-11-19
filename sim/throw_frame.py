"""The throw project's measurement frame (the "ruler frame"), moved unchanged from
experiments/throw/f3_plan.py (2026-11-19) so library code (the RL env) can use it.

Ruler frame: the sim's world frame rotated about the pan axis so that the arm at
config.THROW_STRAIGHT_PAN_COUNT (calibrated mapping) points along +x: the ruler's centre line.
x from the base's front edge = ruler x - config.THROW_F3_EDGE_X.
"""

import functools
import math

import mujoco
import numpy as np

import config
from sim.arm import MODEL_PATH
from sim.throw_model import counts_to_angles


@functools.cache
def ruler_heading():
    """(pan axis xy, heading rad): the sim's world heading of the arm at pan =
    THROW_STRAIGHT_PAN_COUNT (calibrated mapping), relative to its heading at pan angle 0."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    pan_body = model.jnt_bodyid[0]
    headings = []
    for angle in (0.0, counts_to_angles({1: config.THROW_STRAIGHT_PAN_COUNT, 2: 2048, 3: 2048,
                                          4: 2048, 5: 2048, 6: 2048}, calibrated=True)[0]):
        data.qpos[:] = 0
        data.qpos[0] = angle
        mujoco.mj_kinematics(model, data)
        tip = data.xpos[model.body("gripper").id][:2] - data.xpos[pan_body][:2]
        headings.append(math.atan2(tip[1], tip[0]))
    axis = data.xpos[pan_body][:2].copy()
    return axis, headings[1] - headings[0]


def to_ruler(xy):
    """Sim world xy (m, any shape (..., 2)) -> ruler frame: rotated about the pan axis so that
    the arm at THROW_STRAIGHT_PAN_COUNT points along +x (the ruler's centre line)."""
    axis, heading = ruler_heading()
    c, s = math.cos(-heading), math.sin(-heading)
    p = np.asarray(xy, float) - axis
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], axis=-1) + axis
