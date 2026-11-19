"""MuJoCo model for the throw project: the SO-101 (unchanged XML) + a table plane + the ball.

Ball: rice-filled, taped practice golf ball, 28.5 g, 40 mm (plans/throw.md). Treated as a
solid sphere (packed full, so nothing shifts). Table: plane at z = 0 (the base's bottom).
Drag is not a MuJoCo option here: apply_drag() adds it explicitly each step (quadratic,
Cd 0.47 = smooth sphere; ~1 % of the ball's weight at 3 m/s, so a small term).

Motors 1-5: counts_to_angles(pose, calibrated=True) uses the stage-3 calibration
(sim/kinematic_mapping.py, 4.2 mm); the default is the ORIGINAL mapping (sim/arm.py), which throw
A and B were designed with. The two differ by pan 16.6 deg, lift 5.7, elbow 4.7, wrist 1.2: with
the calibrated one the sim explains throw B's real distance to 0.6 cm (LAB_NOTES Throw F3b).
CALIBRATION_DELTA_DEG (zeros) shifts the calibrated offsets: a perturbation for design checks.

Gripper counts <-> sim angle: the ORIGINAL mapping (sim/arm.py) is known to be wrong for the
gripper. Measured instead (2026-11-18, jaw tip gap by ruler vs count, LAB_NOTES Throw F2):
the sim's tip gap matches the real one at sim angle = (count - 2034) * 360/4096 - 13 deg
(within ~1 deg at 4 and 6 cm, ~2 deg at 13 cm).
"""

import functools
import json
import math

import mujoco
import numpy as np

from sim.arm import COUNTS_TO_RAD, MODEL_PATH, counts_to_sim_angles
from sim.kinematic_mapping import MAPPING_FILE, calibrated_angles

BALL_MASS = 0.0285       # kg, weighed
BALL_RADIUS = 0.020      # m, measured diameter 40 mm
BALL_FRICTION = 0.6      # tape on PLA, guessed (the gripper geoms have priority: theirs is used)
DRAG_CD = 0.47
AIR_DENSITY = 1.2        # kg/m^3
GRIPPER_CLOSED_COUNT = 2034
GRIPPER_OFFSET_DEG = 13.0
CALIBRATION_DELTA_DEG = [0.0] * 6   # added to the calibrated offsets (perturbation tests only)


@functools.cache
def _mapping():
    return json.loads(MAPPING_FILE.read_text())


def gripper_count_to_rad(count):
    return math.radians((count - GRIPPER_CLOSED_COUNT) * 360 / 4096 - GRIPPER_OFFSET_DEG)


def gripper_rad_to_count(angle):
    return math.degrees(angle) * 4096 / 360 + GRIPPER_CLOSED_COUNT + GRIPPER_OFFSET_DEG * 4096 / 360


def counts_to_angles(pose, calibrated=False):
    """{motor 1..6: counts} -> 6 sim angles. Motors 1-5: original mapping, or the stage-3
    calibrated one; motor 6: the measured gripper mapping either way."""
    if calibrated:
        mapping = dict(_mapping())
        mapping["offset_deg"] = [o + d for o, d in zip(mapping["offset_deg"], CALIBRATION_DELTA_DEG)]
        angles = np.array(calibrated_angles([pose[m] for m in range(1, 7)], mapping))
    else:
        angles = counts_to_sim_angles(pose)
    angles[5] = gripper_count_to_rad(pose[6])
    return angles


def throw_spec(timestep=0.001, *, mesh_only_fixed_finger=False, cup=False, cup_collision="fine"):
    """Build the throw model with optional fine or ball-only coarse cup collision."""
    if cup_collision not in ("fine", "coarse"):
        raise ValueError(f"Unknown cup collision model {cup_collision!r}")
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    if mesh_only_fixed_finger:
        # Retain the fixed-finger mesh and palm. Keep tip markers for placement.
        for name in ("fixed_jaw_sph_tip1", "fixed_jaw_sph_tip2", "fixed_jaw_sph_tip3",
                     "fixed_jaw_box3", "fixed_jaw_box4", "fixed_jaw_box5",
                     "fixed_jaw_box6", "fixed_jaw_box7"):
            geom = spec.geom(name)
            geom.contype = geom.conaffinity = 0
    spec.option.timestep = timestep
    world = spec.worldbody
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01],
                   pos=[0, 0, 0], friction=[0.6, 0.005, 0.0001])
    ball = world.add_body(name="ball", pos=[0.3, 0, 0.3])
    ball.add_freejoint(name="ball")
    ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0],
                  mass=BALL_MASS, condim=6, friction=[BALL_FRICTION, 0.005, 0.0001],
                  rgba=[1, 1, 1, 1])
    if cup:
        from sim.throw_cup import add_cup

        add_cup(spec, cup_collision)
    return spec


def build_model(timestep=0.001, *, mesh_only_fixed_finger=False, cup=False, cup_collision="fine"):
    return throw_spec(timestep, mesh_only_fixed_finger=mesh_only_fixed_finger,
                      cup=cup, cup_collision=cup_collision).compile()


def ball_ids(model):
    body = model.body("ball").id
    return body, model.jnt_qposadr[model.joint("ball").id], model.jnt_dofadr[model.joint("ball").id]


def apply_drag(model, data):
    """Quadratic air drag on the ball, as an external force at its centre."""
    body, _, dof = ball_ids(model)
    v = data.qvel[dof:dof + 3]
    area = math.pi * BALL_RADIUS ** 2
    data.xfrc_applied[body, :3] = -0.5 * AIR_DENSITY * DRAG_CD * area * np.linalg.norm(v) * v


__all__ = ["BALL_MASS", "BALL_RADIUS", "COUNTS_TO_RAD", "apply_drag", "ball_ids", "build_model",
           "counts_to_angles", "gripper_count_to_rad", "gripper_rad_to_count"]
