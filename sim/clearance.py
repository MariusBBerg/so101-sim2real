"""Safety check in simulation: how close does the gripper get to the table?

Assumes the table is at z = 0 (the bottom of the base) and that the joint mapping in
experiments/pan_step_sim.py is right (checked visually in exp 6; wrist ~10 deg off).
"""

import math

import mujoco
import numpy as np

from experiments.pan_step_sim import counts_to_sim_angles
from sim.fitted_servo import MODEL_PATH

COUNTS_TO_RAD = 2 * math.pi / 4096


def _gripper_geoms(model):
    gripper = model.body("gripper").id
    bodies = set()
    for body in range(model.nbody):
        parent = body
        while parent != 0:  # walk up the tree: is this body below the gripper?
            if parent == gripper:
                bodies.add(body)
                break
            parent = model.body_parentid[parent]
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies]


def lowest_gripper_point(pose_counts, motor=None, delta_counts=0):
    """Lowest point (m) of the gripper's bounding boxes, optionally with one motor moved,
    plus the torque gravity applies to that motor (N*m, + = pulls toward increasing counts)."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    angles = counts_to_sim_angles(pose_counts)
    if motor is not None:
        angles[motor - 1] += delta_counts * COUNTS_TO_RAD
    data.qpos[:6] = angles
    mujoco.mj_forward(model, data)
    lowest = math.inf
    for g in _gripper_geoms(model):
        center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
        rotation = data.geom_xmat[g].reshape(3, 3)
        for corner in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            z = (data.geom_xpos[g] + rotation @ (center + half * corner))[2]
            lowest = min(lowest, z)
    # qfrc_bias is what the motor must COUNTER (at zero speed: minus gravity's pull).
    gravity = -data.qfrc_bias[motor - 1] if motor is not None else float("nan")
    return lowest, gravity
