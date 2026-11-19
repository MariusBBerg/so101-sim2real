"""GPU port, stage A: the reach env "fitted_delta" of sim/reach_env.py on MJX, one env per call,
batched with jax.vmap (notes/gpu_port.md, "Stage A").

Same observation, action, reward, safety stop, episode and randomization as
ReachEnv(actuator="fitted", randomize=True, action="delta"). The CPU env stays the reference.
Read sim/reach_env.py's docstring for the task; only the differences are listed here:

- Solver: Newton (MJX has no PGS). Everything else in the plant is ArmServos' setup.
- Contacts: only shoulder vs lower arm / wrist / gripper / jaw, the only ones the CPU env has
  in this task (see build_plant).
- Backend: impl="jax" (MJX-JAX, Mac CPU, tests) or impl="warp" (MuJoCo Warp, NVIDIA GPU).
  Warp computes in float32.
- Gravity load for the friction model: computed from the kinematics (sum over the bodies below
  each joint of m * g), because MJX's rne only exists for impl="jax". Equal to mj_rne at zero
  velocity (tests/test_reach_mjx.py).
- Table contact: geometric. A candidate geom (one that MuJoCo pairs with the table) touches the
  table when its lowest point is below z = 0, at the same pose the CPU contacts are computed at
  (the start of the last physics tick). Warp keeps one contact list for all worlds, which is
  awkward inside vmap; the geometric rule works for both backends and is tested against
  sim/reach_env.touches_table.
- Clearance: the same vertices as sim/clearance.py, reduced to their convex hull (the lowest
  point of a point set is always a hull vertex, so the result is identical, just cheaper).
- Random numbers: JAX keys, so a given seed gives different draws than the CPU env. For the
  equivalence tests, reset_from() takes an explicit draw (start, target, friction, P, delay).

Usage (one env; vmap for a batch):
    env = ReachMJX(impl="jax")
    state, obs = env.reset(key)
    state, obs, reward, terminated, truncated, info = env.step(state, action, key)
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src.collision_driver import geom_pairs
from scipy.spatial import ConvexHull

import config
from sim import servo_v2_jax as servo
from sim.arm import MODEL_PATH
from sim.clearance import clearance_for
from sim.reach_env import ACTUATED, COUNTS_TO_RAD, HISTORY, TABLE_PENALTY, build_model
from sim.servo_v2 import ArmServos

SETTLE_STEPS = round(0.5 * config.REACH_CONTROL_HZ)  # control steps held at the start (as CPU)


class Episode(NamedTuple):
    """One episode's random draw. Everything the CPU env samples in reset()."""
    start: jax.Array           # (4,) rad
    target: jax.Array          # (3,) m
    friction_scale: jax.Array  # (6,)
    p_gain: jax.Array          # (6,)
    delay_ticks: jax.Array     # () int: ticks the previous goal stays active in each step


class State(NamedTuple):
    data: mjx.Data
    servo: servo.ServoState
    episode: Episode
    goal: jax.Array            # (4,) last commanded arm goal
    active_goal: jax.Array     # (6,) goal active at the end of the last step
    goal_history: jax.Array    # (HISTORY, 4), oldest first
    prev_action: jax.Array     # (4,)
    step_count: jax.Array      # () int
    in_window: jax.Array       # () bool


MAX_CONTACTS = 8
SELF_CONTACT_A = ("shoulder",)
SELF_CONTACT_B = ("lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")


def build_plant():
    """The CPU env's fitted plant (build_model + ArmServos' setup), with the Newton solver and
    only the contacts this task can have.

    Contacts: a CPU census of 2,400 aggressive random-action episodes found contacts in 73, all
    between the shoulder and the lower arm or gripper (the arm folded back, lift near its limit);
    policy episodes had none. So MJX keeps every pair between the shoulder's collision geoms
    and all geoms of the bodies in SELF_CONTACT_B (52 candidate pairs instead of 602; all 602
    made MJX-JAX ~900x slower). Geom friction, condim and solver parameters are unchanged.
    MAX_CONTACTS: MJX passes only the deepest MAX_CONTACTS contacts per condim to the solver
    (without it, 168 always-present slots = 900 constraint rows made a tick 6x slower). Exact
    while fewer are active; the CPU census in experiments/gpu/reach_equivalence.py checks it.
    The table is checked geometrically (touches_table): touching it ends the episode, and the
    clearance stop always fires first in practice. Stage B (ball, cup) needs its own contacts.
    """
    # build_model() of sim/reach_env.py, plus MJX's cap on contacts passed to the solver.
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01])
    spec.option.timestep = 1.0 / (config.REACH_CONTROL_HZ * config.REACH_PHYSICS_STEPS)
    spec.add_numeric(name="max_contact_points", data=[MAX_CONTACTS])
    model = spec.compile()
    ArmServos(model, range(6), config.REACH_P_GAIN)  # sets actuators, armature, friction rows
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    a_bodies = {model.body(name).id for name in SELF_CONTACT_A}
    b_bodies = {model.body(name).id for name in SELF_CONTACT_B}
    for g in range(model.ngeom):
        collides = model.geom_contype[g] or model.geom_conaffinity[g]
        body = model.geom_bodyid[g]
        if collides and body in a_bodies:
            model.geom_contype[g], model.geom_conaffinity[g] = 2, 0
        elif collides and body in b_bodies:
            model.geom_contype[g], model.geom_conaffinity[g] = 0, 2
        else:
            model.geom_contype[g], model.geom_conaffinity[g] = 0, 0
    return model


def _hull_points(points):
    """Convex-hull vertices of a point set (same lowest point under any rotation)."""
    if len(points) <= 8:
        return points
    return points[ConvexHull(points).vertices]


class ReachMJX:
    def __init__(self, impl="jax", naconmax=None, njmax=None):
        self.impl = impl
        model = build_plant()
        self.model = model
        self.mx = mjx.put_model(model, impl=impl)
        if impl == "warp":
            self.data0 = mjx.make_data(model, impl="warp", naconmax=naconmax, njmax=njmax)
        else:
            self.data0 = mjx.make_data(self.mx)
        self.servo_config = servo.make_config(model.opt.timestep)
        self.dt = model.opt.timestep

        # Task constants, as in ReachEnv.__init__ (radians).
        goal_box = np.radians(config.REACH_GOAL_BOX)
        self.goal_low, self.goal_high = jnp.asarray(goal_box[:, 0]), jnp.asarray(goal_box[:, 1])
        target_box = np.radians(config.REACH_TARGET_BOX)
        self.target_low, self.target_high = jnp.asarray(target_box[:, 0]), jnp.asarray(target_box[:, 1])
        self.hold = jnp.asarray(np.radians(config.REACH_HOLD_ROLL_GRIPPER))
        self.ready = jnp.asarray(np.radians(config.REACH_READY_POSE))
        self.start_noise = float(np.radians(config.REACH_START_NOISE))
        self.delta_max = float(np.radians(config.REACH_DELTA_MAX_DEG))
        self.steps_per_episode = round(config.REACH_EPISODE_S * config.REACH_CONTROL_HZ)
        self.success_from_step = round(config.REACH_SUCCESS_FROM_S * config.REACH_CONTROL_HZ)
        self.obs_noise = config.REACH_RAND_OBS_NOISE_COUNTS * COUNTS_TO_RAD
        self.site = model.site("gripperframe").id

        # Gravity load per joint: which bodies hang below each joint (hinge joints, dof = joint).
        assert (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE).all() and model.nv == model.njnt
        below = np.zeros((model.njnt, model.nbody))
        for j in range(model.njnt):
            for b in range(model.nbody):
                parent = b
                while parent != 0:
                    if parent == model.jnt_bodyid[j]:
                        below[j, b] = 1.0
                        break
                    parent = model.body_parentid[parent]
        self.weight = jnp.asarray(below * model.body_mass[None, :])   # (njnt, nbody) kg
        self.gravity = jnp.asarray(model.opt.gravity)

        # Clearance: sim/clearance.py's vertices, reduced to each geom's hull.
        clearance = clearance_for(model)
        points, geoms = [], []
        for g, p in zip(clearance.geoms, clearance.points):
            hull = _hull_points(np.asarray(p))
            points.append(hull)
            geoms.append(np.full(len(hull), g))
        self.clear_points = jnp.asarray(np.concatenate(points))
        self.clear_geoms = jnp.asarray(np.concatenate(geoms))

        # Table contact: the geoms MuJoCo pairs with the table, and their shape.
        table = model.geom("table").id
        touch = sorted({int(b if a == table else a) for a, b, _ in geom_pairs(build_model()) if table in (a, b)})
        self.touch_mesh_points, self.touch_mesh_geoms, self.touch_prims = [], [], []
        mesh_points, mesh_geoms, prims = [], [], []
        for g in touch:
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                hull = _hull_points(model.mesh_vert[start:start + count].astype(float))
                mesh_points.append(hull)
                mesh_geoms.append(np.full(len(hull), g))
            else:
                prims.append(g)
        allowed = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                   int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_BOX)}
        assert all(int(model.geom_type[g]) in allowed for g in prims), "unsupported table-contact geom"
        self.touch_mesh_points = jnp.asarray(np.concatenate(mesh_points))
        self.touch_mesh_geoms = jnp.asarray(np.concatenate(mesh_geoms))
        self.touch_prims = jnp.asarray(np.array(prims, dtype=int))
        self.touch_prim_type = jnp.asarray(model.geom_type[prims])
        self.touch_prim_size = jnp.asarray(model.geom_size[prims])

    # ---- kinematics helpers ----

    def kinematics(self, data, q6):
        """Data with xpos/xmat/site/geom poses computed at joint angles q6."""
        return mjx.kinematics(self.mx, data.replace(qpos=q6))

    def gravity_bias(self, kin):
        """qfrc_bias at zero velocity (gravity only) from computed kinematics: (nv,)."""
        r = kin.xipos[None, :, :] - kin.xanchor[:, None, :]          # (njnt, nbody, 3)
        moment = jnp.cross(r, self.gravity)                           # per kg
        torque = jnp.einsum("jbk,jk->jb", moment, kin.xaxis)          # about each joint axis
        return -jnp.sum(self.weight * torque, axis=1)

    def lowest_gripper(self, kin):
        """sim/clearance.py GripperClearance.lowest on computed kinematics."""
        rows = kin.geom_xmat[self.clear_geoms, 2, :]
        z = jnp.sum(self.clear_points * rows, axis=1) + kin.geom_xpos[self.clear_geoms, 2]
        return jnp.min(z)

    def touches_table(self, kin):
        """True if a table-contact candidate's lowest point is below z = 0."""
        rows = kin.geom_xmat[self.touch_mesh_geoms, 2, :]
        z_mesh = jnp.sum(self.touch_mesh_points * rows, axis=1) + kin.geom_xpos[self.touch_mesh_geoms, 2]
        xmat = kin.geom_xmat[self.touch_prims]                        # (n, 3, 3)
        z = kin.geom_xpos[self.touch_prims, 2]
        size = self.touch_prim_size
        axis_z = jnp.abs(xmat[:, 2, 2])                               # |z of the local z axis|
        sphere = z - size[:, 0]
        capsule = z - axis_z * size[:, 1] - size[:, 0]
        cylinder = z - axis_z * size[:, 1] - size[:, 0] * jnp.sqrt(jnp.maximum(0.0, 1 - axis_z**2))
        box = z - jnp.sum(jnp.abs(xmat[:, 2, :]) * size, axis=1)
        t = self.touch_prim_type
        lowest = jnp.where(t == int(mujoco.mjtGeom.mjGEOM_SPHERE), sphere,
                           jnp.where(t == int(mujoco.mjtGeom.mjGEOM_CAPSULE), capsule,
                                     jnp.where(t == int(mujoco.mjtGeom.mjGEOM_CYLINDER), cylinder, box)))
        return (jnp.min(lowest) < 0) | (jnp.min(z_mesh) < 0)

    def arm_pose(self, q_arm):
        return jnp.concatenate([q_arm, self.hold])

    # ---- physics ----

    def tick(self, carry, goal6, friction_scale, p_gain):
        """One physics tick, like ReachEnv._run's loop body: friction update, torque, step."""
        data, servo_state = carry
        kin = mjx.kinematics(self.mx, data)
        friction = servo.update_pose(self.servo_config, self.gravity_bias(kin), friction_scale)
        servo_state, torque = servo.torque(self.servo_config, servo_state, goal6,
                                           data.qpos, data.qvel, p_gain)
        model = self.mx.replace(dof_frictionloss=friction)
        data = mjx.step(model, data.replace(ctrl=torque))
        return data, servo_state

    def run(self, data, servo_state, episode, previous_goal6, goal6, ticks):
        """ReachEnv._run: goal6 for `ticks` ticks, the previous goal active for the first
        episode.delay_ticks of them."""
        def body(carry, tick):
            active = jnp.where(tick < episode.delay_ticks, previous_goal6, goal6)
            return self.tick(carry, active, episode.friction_scale, episode.p_gain), None

        (data, servo_state), _ = jax.lax.scan(body, (data, servo_state), jnp.arange(ticks))
        return data, servo_state

    # ---- reset ----

    def tip(self, q_arm):
        return self.kinematics(self.data0, self.arm_pose(q_arm)).site_xpos[self.site]

    def sample_target(self, key, start_tip):
        """sample_target of sim/reach_env.py: rejection sampling in REACH_TARGET_BOX."""
        def candidate(key):
            q = jax.random.uniform(key, (ACTUATED,), minval=self.target_low, maxval=self.target_high)
            kin = self.kinematics(self.data0, self.arm_pose(q))
            tip = kin.site_xpos[self.site]
            radius = jnp.hypot(tip[0], tip[1])
            ok = ((tip[2] <= config.REACH_TARGET_MAX_Z)
                  & (radius >= config.REACH_TARGET_RADIUS[0]) & (radius <= config.REACH_TARGET_RADIUS[1])
                  & (jnp.linalg.norm(tip - start_tip) >= config.REACH_TARGET_MIN_MOVE)
                  & (self.lowest_gripper(kin) >= config.MIN_CLEARANCE_M))
            return ok, tip

        def not_done(carry):
            return ~carry[0]

        def body(carry):
            _, _, key = carry
            key, sub = jax.random.split(key)
            ok, tip = candidate(sub)
            return ok, tip, key

        _, target, _ = jax.lax.while_loop(not_done, body, (jnp.array(False), jnp.zeros(3), key))
        return target

    def sample_episode(self, key):
        """The randomization of ReachEnv.reset (config.REACH_RAND_*), plus start and target."""
        k_delay, k_friction, k_stiff, k_start, k_target = jax.random.split(key, 5)
        delay_s = jax.random.uniform(k_delay, (), minval=config.REACH_RAND_DELAY_S[0],
                                     maxval=config.REACH_RAND_DELAY_S[1])
        friction = jax.random.uniform(k_friction, (6,), minval=config.REACH_RAND_FRICTION[0],
                                      maxval=config.REACH_RAND_FRICTION[1])
        p_gain = config.REACH_P_GAIN * jax.random.uniform(
            k_stiff, (6,), minval=config.REACH_RAND_STIFFNESS[0], maxval=config.REACH_RAND_STIFFNESS[1])
        start = self.ready + jax.random.uniform(k_start, (ACTUATED,), minval=-1, maxval=1) * self.start_noise
        target = self.sample_target(k_target, self.tip(start))
        return Episode(start, target, friction, p_gain, jnp.round(delay_s / self.dt).astype(jnp.int32))

    def reset_from(self, episode, noise_key):
        """ReachEnv.reset for a given draw: start pose, 0.5 s hold, then the first observation."""
        return self.reset_from_noise(episode, self.noise(noise_key))

    def reset_from_noise(self, episode, noise):
        """reset_from with given observation noise (rad, 4 values)."""
        goal6 = self.arm_pose(episode.start)
        data = self.data0.replace(qpos=goal6, qvel=jnp.zeros_like(self.data0.qvel))
        servo_state = servo.reset(goal6)
        data, servo_state = self.run(data, servo_state, episode, goal6, goal6,
                                     SETTLE_STEPS * config.REACH_PHYSICS_STEPS)
        state = State(data=data, servo=servo_state, episode=episode, goal=episode.start,
                      active_goal=goal6,
                      goal_history=jnp.tile(episode.start, (HISTORY, 1)),
                      prev_action=jnp.zeros(ACTUATED), step_count=jnp.array(0, jnp.int32),
                      in_window=jnp.array(True))
        return state, self.observation(state, noise)

    def reset(self, key):
        k_episode, k_noise = jax.random.split(key)
        return self.reset_from(self.sample_episode(k_episode), k_noise)

    # ---- step ----

    def noise(self, key):
        return jax.random.normal(key, (ACTUATED,)) * self.obs_noise

    def observation(self, state, noise):
        """ReachEnv._observation with the given encoder noise (rad, 4 values)."""
        q = state.data.qpos[:ACTUATED] + noise
        tip = self.tip(q)
        return jnp.concatenate([
            q,
            state.data.qvel[:ACTUATED] / 3.0,
            state.goal_history.reshape(-1),
            state.episode.target,
            state.episode.target - tip,
        ]).astype(jnp.float32)

    def step(self, state, action, key):
        """ReachEnv.step. Returns (state, obs, reward, terminated, truncated, info)."""
        return self.step_with_noise(state, action, self.noise(key))

    def step_with_noise(self, state, action, noise):
        action = jnp.clip(action, -1.0, 1.0)
        goal = jnp.clip(state.goal + action * self.delta_max, self.goal_low, self.goal_high)
        goal6 = self.arm_pose(goal)
        data, servo_state = self.run(state.data, state.servo, state.episode, state.active_goal,
                                     goal6, config.REACH_PHYSICS_STEPS)
        step_count = state.step_count + 1

        # Tip from the last tick's kinematics (as CPU: data.site_xpos after mj_step).
        distance = jnp.linalg.norm(data.site_xpos[self.site] - state.episode.target)
        reward = (1 - jnp.tanh(distance / 0.15)) + 0.5 * (1 - jnp.tanh(distance / 0.015))
        reward = reward - 0.1 * jnp.mean((action - state.prev_action) ** 2)

        touched = self.touches_table(data)  # pose at the start of the last tick, as CPU contacts
        lowest_actual = self.lowest_gripper(mjx.kinematics(self.mx, data))
        lowest_goal = self.lowest_gripper(self.kinematics(self.data0, goal6))
        too_low = jnp.minimum(lowest_actual, lowest_goal) < config.MIN_CLEARANCE_M
        terminated = touched | too_low
        reward = jnp.where(terminated, reward - TABLE_PENALTY, reward)
        in_window = state.in_window & ~((step_count >= self.success_from_step)
                                        & (distance > config.REACH_SUCCESS_M))
        truncated = step_count >= self.steps_per_episode

        state = State(data=data, servo=servo_state, episode=state.episode, goal=goal,
                      active_goal=goal6,
                      goal_history=jnp.concatenate([state.goal_history[1:], goal[None]]),
                      prev_action=action, step_count=step_count, in_window=in_window)
        info = {"distance": distance, "touched_table": touched, "too_low": too_low,
                "lowest_actual": lowest_actual, "lowest_goal": lowest_goal,
                "is_success": ~terminated & in_window}
        return state, self.observation(state, noise), reward, terminated, truncated, info
