"""STS3215 position response to isolated steps between resting command references.

Public coordinates are absolute encoder counts, seconds and counts/s. Other joints
are held fixed. The reference completes a rest-to-rest triangular speed profile.
"""

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from experiments.pan_step_sim import counts_to_sim_angles
from sim.fitted_servo import COUNTS_TO_RAD, MODEL_PATH, effective_inertia

DT = 0.001  # s, integration interval


@dataclass(frozen=True)
class Parameters:
    acceleration: float    # counts/s², reference acceleration and braking magnitude
    stiffness: float       # N m/rad, effective position stiffness at P=16
    damping: float         # N m s/rad, effective velocity damping
    friction: float        # N m, unloaded Coulomb and breakaway torque
    load_friction: float   # additional friction torque per N m of gravity torque


FITTED = Parameters(
    acceleration=5214.787259,
    stiffness=17.494373,
    damping=1.07366787,
    friction=0.149121558,
    load_friction=0.41500891,
)


@dataclass(frozen=True)
class JointLoad:
    link_inertia: float   # kg m², fixed-pose link inertia about the moving joint
    origin: float         # encoder count at which gravity_cos was evaluated
    gravity_cos: float    # N m, signed gravity torque at origin
    gravity_sin: float    # N m, signed gravity torque a quarter turn after origin

    @classmethod
    def from_pose(cls, pose, motor):
        """Reduce the fixed-neighbour MuJoCo geometry to one revolute joint."""
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(model)
        pose = {int(key): value for key, value in pose.items()}
        data.qpos[:6] = counts_to_sim_angles(pose)
        joint = motor - 1
        inertia = effective_inertia(model, data, joint) - model.dof_armature[joint]
        gravity_cos = -data.qfrc_bias[joint]
        data.qpos[joint] += math.pi / 2
        mujoco.mj_forward(model, data)
        return cls(inertia, pose[motor], gravity_cos, -data.qfrc_bias[joint])


def position_reference(t, before, after, acceleration):
    """Position reference for one step, starting and ending at zero speed."""
    distance = abs(after - before)
    half_time = math.sqrt(distance / acceleration)
    first = 0.5 * acceleration * np.minimum(t, half_time) ** 2
    remaining = np.maximum(2 * half_time - t, 0)
    second = distance - 0.5 * acceleration * remaining ** 2
    return before + np.sign(after - before) * np.where(t <= half_time, first, second)


def simulate_hold(load, p_gain, before, after, x0, v0, duration, params=FITTED):
    """Advance one constant-goal interval. Returns times, positions and final speed.

    The previous *command reference* must be at rest. The joint can start away
    from it and in motion. Carry the last position and speed into the next hold.
    """
    steps = round(duration / DT)
    if steps < 0 or not math.isclose(steps * DT, duration, abs_tol=1e-10):
        raise ValueError("Duration must be a nonnegative multiple of the integration step")
    t = np.arange(steps + 1) * DT
    reference = position_reference(t[:-1], before, after, params.acceleration)
    stiffness = params.stiffness * (p_gain / 16) * COUNTS_TO_RAD
    # Implicit viscous drag and dry friction. If the available impulse cannot
    # overcome friction the speed goes exactly to zero, including during reversals.
    mass = float(load.link_inertia) * COUNTS_TO_RAD
    drag = params.damping * COUNTS_TO_RAD
    inverse_mass = 1 / (mass + DT * drag)
    gc, gs = float(load.gravity_cos), float(load.gravity_sin)
    origin = float(load.origin)
    x, v = float(x0), float(v0)
    xs = np.empty(steps + 1)
    xs[0] = x
    for i, target in enumerate(reference.tolist(), start=1):
        angle = (x - origin) * COUNTS_TO_RAD
        gravity = gc * math.cos(angle) + gs * math.sin(angle)
        impulse = mass * v + DT * (stiffness * (target - x) + gravity)
        dry_impulse = DT * (params.friction + params.load_friction * abs(gravity))
        v = math.copysign(max(0.0, abs(impulse) - dry_impulse), impulse) * inverse_mass
        x += DT * v
        xs[i] = x
    return t, xs, v
