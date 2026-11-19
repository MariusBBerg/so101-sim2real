"""Safety check in simulation: how close does the gripper get to the table?

Assumes the table is at z = 0 (the bottom of the base; its lowest vertex is at -0.24 cm) and
that the joint mapping in experiments/pan_step_sim.py is right (checked visually in exp 6;
wrist ~10 deg off).

Uses the actual mesh vertices. An earlier version used rotated bounding boxes, which were
~2 cm too pessimistic. Joint angles are clamped to the model's ranges: the gripper mapping is
known to be wrong (maps to ~-54 deg, outside -10..100), which put an impossibly opened jaw
below the real gripper (2026-11-18: sim said 4.5 cm, real gripper was 10-15 cm up).
"""

import functools
import math

import mujoco
import numpy as np

from sim.arm import MODEL_PATH, counts_to_sim_angles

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


@functools.cache
def _model_and_data():
    """Loaded once: stream_test_real checks thousands of poses. Read-only use."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    return model, mujoco.MjData(model)


class GripperClearance:
    """Lowest point (m) of the gripper's geometry, for any model containing the SO-101 arm.
    One rule for the real-arm safety checks and the reach env (exp 9 change 7). Vertices are
    collected once; lowest(data) needs the kinematics already computed (mj_kinematics is enough)."""

    def __init__(self, model, *, exclude_geoms=()):
        self.geoms, self.points = [], []
        excluded = frozenset(exclude_geoms)
        for g in _gripper_geoms(model):
            if g in excluded:
                continue
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                points = model.mesh_vert[start:start + count].copy()
            else:  # primitive shapes: corners of their bounding box (exact enough, conservative)
                center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
                corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
                points = center + half * corners
            self.geoms.append(g)
            self.points.append(points)

    def lowest(self, data):
        lowest = math.inf
        for g, points in zip(self.geoms, self.points):
            # z of each point = row 3 of the rotation applied to the point, plus the geom's z
            z = points @ data.geom_xmat[g][6:9] + data.geom_xpos[g][2]
            lowest = min(lowest, z.min())
        return lowest


def lowest_gripper_point(pose_counts, motor=None, delta_counts=0):
    """Lowest point (m) of the gripper's geometry, optionally with one motor moved,
    plus the torque gravity applies to that motor (N*m, + = pulls toward increasing counts)."""
    model, data = _model_and_data()
    angles = counts_to_sim_angles(pose_counts)
    if motor is not None:
        angles[motor - 1] += delta_counts * COUNTS_TO_RAD
    angles = np.clip(angles, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
    data.qpos[:6] = angles
    mujoco.mj_forward(model, data)
    lowest = clearance_for(model).lowest(data)
    # qfrc_bias is what the motor must COUNTER (at zero speed: minus gravity's pull).
    gravity = -data.qfrc_bias[motor - 1] if motor is not None else float("nan")
    return lowest, gravity


@functools.cache
def clearance_for(model, *, exclude_geoms=()):
    """One GripperClearance per model (vertices collected once)."""
    return GripperClearance(model, exclude_geoms=exclude_geoms)
