"""Pure JAX controller for the frozen STS3215 v2 model.

Each call to torque uses the current reference and advances it one physics tick.
Use radians and radians/s. The plant supplies gravity, inertia, contacts and
the bounded joint friction constraint. Apply update_pose's result to the
selected dof_frictionloss entries before stepping the plant.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sim.arm import COUNTS_TO_RAD
from sim.servo_model_v2 import FITTED


class ServoConfig(NamedTuple):
    dt: float
    acceleration: float  # rad/s²
    stiffness: float
    damping: float
    friction: float
    load_friction: float


class ServoState(NamedTuple):
    reference: jax.Array
    speed: jax.Array


def make_config(dt, params=FITTED):
    """Convert the fitted parameters into a JAX pytree for the plant timestep."""
    return ServoConfig(dt, params.acceleration * COUNTS_TO_RAD, params.stiffness,
                       params.damping, params.friction, params.load_friction)


def reset(goal_rad, num_joints=6):
    """Start at rest at the previous goal, or at live q for an implicit CPU reset."""
    goal = jnp.asarray(goal_rad)
    reference = jnp.broadcast_to(goal.astype(jnp.result_type(goal, 0.0)), (num_joints,))
    return ServoState(reference, jnp.zeros_like(reference))


def torque(config, state, goal_rad, q_rad, v_rad, p_gain):
    """Return (next state, this tick's torque), with scalar or per-joint P gain."""
    r, v = state
    a, dt = config.acceleration, config.dt
    goal = jnp.broadcast_to(goal_rad, r.shape)
    stiffness = config.stiffness * (jnp.asarray(p_gain) / 16.0)
    drive = stiffness * (r - q_rad) - config.damping * v_rad

    distance = goal - r
    direction = jnp.where(distance >= v * jnp.abs(v) / (2 * a), 1.0, -1.0)
    peak = jnp.sqrt(jnp.maximum(0, a * direction * distance + 0.5 * v**2))
    accelerate = jnp.maximum(0, (peak - direction * v) / a)
    brake = peak / a
    t1 = jnp.minimum(dt, accelerate)
    t2 = jnp.minimum(dt - t1, brake)
    acc = direction * a

    r = r + (v * t1 + 0.5 * acc * t1**2)
    v = v + acc * t1
    r = r + (v * t2 - 0.5 * acc * t2**2)
    v = v - acc * t2
    arrived = dt >= accelerate + brake
    return ServoState(jnp.where(arrived, goal, r), jnp.where(arrived, 0, v)), drive


def update_pose(config, gravity_bias, friction_scale=1.0):
    """Return friction bounds from the selected dofs' zero-velocity gravity bias."""
    return jnp.asarray(friction_scale) * (
        config.friction + config.load_friction * jnp.abs(gravity_bias)
    )


def mjx_gravity_bias(model, data):
    """Evaluate gravity at live qpos with the MJX JAX backend, returning all dofs."""
    from mujoco import mjx

    static = data.replace(qvel=jnp.zeros_like(data.qvel))
    static = mjx.com_vel(model, mjx.com_pos(model, mjx.kinematics(model, static)))
    return mjx.rne(model, static).qfrc_bias
