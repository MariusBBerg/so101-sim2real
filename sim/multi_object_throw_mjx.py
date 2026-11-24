"""Step 7 bowl throwing. The Step 4 controls and tabletop scoring use a four-object plant."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math

import config
from hardware.throw_cup.geometry import EXPONENT, FLOOR, RADIUS, STEEPNESS, wall
from sim import servo_v2_jax as servo
from sim import throw_env_mjx as T
from sim.multi_object_model import NAMES, TYPES, Object, drag_force, make_object, properties
from sim.servo_v2 import ArmServos
from sim.throw_cup import CUP_BODY, add_table_proxies
from sim.throw_model import BALL_MASS, BALL_RADIUS, DRAG_CD, throw_spec

ACTION_DIM = 4
OBS_DIM = 23
OBJECT_SPAN_M = (0.018, 0.046)
OBJECT_MASS_KG = (0.003, 0.060)
OBJECT_DRAG_CD = (0.35, 1.30)
ESTIMATE_NOISE = (0.12, 0.07, 0.15)  # relative mass, extents and Cd noise, in log space
OBJECT_SLIDE = (0.30, 0.80)
OBJECT_ROLL = (0.00005, 0.0005)
CYLINDER_BIT = 16
NONSPHERE_BIT = 32
PARKED_Z_M = 3.0
CUP_RIM_Z_M = float(wall(1)[1]) * 0.001
SEAT_CLEARANCE_M = 0.0005  # CAD tangent tessellation and coarse collision proxy tolerances
SEAT_SETTLE_STEPS = 80


class ObjectEstimate(NamedTuple):
    mass: jax.Array
    extents_xyz: jax.Array
    drag_coeff: jax.Array


class Episode(NamedTuple):
    """Fixed draw for one rollout, including the noisy metadata seen by the actor."""

    throw: T.Episode
    obj: Object
    estimate: ObjectEstimate
    slide: jax.Array
    roll: jax.Array
    yaw: jax.Array
    reference: bool = False

    @property
    def target_x(self):
        return self.throw.target_x

    @property
    def seat(self):
        return self.throw.seat

    @property
    def acceleration(self):
        return self.throw.acceleration


class Frame(NamedTuple):
    """Persistent per-world state, excluding Warp's batch-global workspaces."""

    qpos: jax.Array
    qvel: jax.Array
    qacc_warmstart: jax.Array
    qfrc_constraint: jax.Array
    time: jax.Array
    xpos: jax.Array
    xmat: jax.Array
    geom_xpos: jax.Array
    geom_xmat: jax.Array

    @classmethod
    def from_data(cls, data):
        return cls(*(getattr(data, field) for field in cls._fields))


class State(NamedTuple):
    data: Frame
    servo: servo.ServoState
    episode: Episode
    book: T.Book
    goal_counts: jax.Array
    command: jax.Array
    prev_action: jax.Array
    step_count: jax.Array
    rest: jax.Array
    last_support_vel: jax.Array
    overflow: jax.Array


def sample_throw_object(key):
    """Draw a cup-compatible upright primitive; spans are full dimensions."""
    ks, ku = jax.random.split(key)
    shape = jax.random.randint(ks, (), 0, len(NAMES))
    u = jax.random.uniform(ku, (5,))
    return make_object(
        shape,
        OBJECT_SPAN_M[0] + u[0] * (OBJECT_SPAN_M[1] - OBJECT_SPAN_M[0]),
        1.0 + 0.8 * u[1],
        OBJECT_MASS_KG[0] + u[2] * (OBJECT_MASS_KG[1] - OBJECT_MASS_KG[0]),
        OBJECT_DRAG_CD[0] + u[3] * (OBJECT_DRAG_CD[1] - OBJECT_DRAG_CD[0]),
        0.001 + 0.008 * u[4],
    )


def _support(obj, local_normals):
    """Support function in the primitive's frame, including non-unit normals."""
    half = obj.extents_xyz * 0.5
    radial = jnp.sqrt(jnp.maximum(jnp.sum(local_normals[..., :2] ** 2, axis=-1), 1e-20))
    norm = jnp.sqrt(jnp.maximum(jnp.sum(local_normals**2, axis=-1), 1e-20))
    axial = jnp.abs(local_normals[..., 2])
    return jnp.stack([
        half[0] * norm,
        jnp.abs(local_normals) @ half,
        half[0] * radial + half[2] * axial,
        half[0] * norm + (half[2] - half[0]) * axial,
    ])[obj.shape_id]


def _multi_plant(reference):
    """Copy Step 4 arm masks and add contacts for the three extra primitives."""
    spec = throw_spec(0.001, cup=True, cup_collision="coarse")
    spec.compile()  # assigns geom ids in compiled (rather than spec traversal) order
    spec.add_numeric(name="max_contact_points", data=[T.CONTACT_CAP])
    spec.add_numeric(name="max_geom_pairs", data=[T.CONTACT_CAP])
    for g in spec.geoms:
        old_ct, old_ca = reference.geom_contype[g.id], reference.geom_conaffinity[g.id]
        g.contype, g.conaffinity = int(old_ct), int(old_ca)
        if old_ca & T.BALL_BIT and not g.name.startswith("throw_cup_lip_"):
            g.conaffinity |= NONSPHERE_BIT
        if old_ca & T.BALL_BIT and g.type in (TYPES[0], TYPES[3]):
            g.conaffinity |= CYLINDER_BIT
    spec.body("ball").gravcomp = 1.0
    for i, (name, kind) in enumerate(zip(NAMES[1:], TYPES[1:]), 1):
        body = spec.worldbody.add_body(name=name, pos=[float(i), 0, PARKED_Z_M], gravcomp=1.0)
        body.add_freejoint(name=name)
        body.add_geom(name=name, type=kind, size=[0.014, 0.018, 0.012], mass=BALL_MASS,
                      condim=6, contype=CYLINDER_BIT if name == "cylinder" else NONSPHERE_BIT,
                      conaffinity=0, friction=[0.6, 0.005, 0.0001])
    # MJX-JAX supports cylinders against spheres and capsules. The rounded lip
    # and jaw proxies provide these contacts where Step 4 uses convex meshes.
    extra = set(add_table_proxies(spec, CYLINDER_BIT | NONSPHERE_BIT))
    for name in extra:
        if name.startswith("throw_cup_twall"):
            spec.geom(name).conaffinity = 0
    for jaw, first, last in (
        ("moving_jaw_so101_v1", "moving_jaw_box2", "moving_jaw_box3"),
        ("gripper", "fixed_jaw_sph_tip1", "fixed_jaw_box7"),
    ):
        name = jaw + "_throw_cylinder_pad"
        spec.body(jaw).add_geom(name=name, type=TYPES[3], size=[0.003, 0, 0],
                                fromto=np.r_[spec.geom(first).pos, spec.geom(last).pos],
                                mass=0, group=4, contype=0, conaffinity=CYLINDER_BIT, condim=6)
        extra.add(name)
    model = spec.compile()
    ArmServos(model, range(6), T.P_GAIN)
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    extra.update(NAMES[1:])
    remap = np.array([g for g in range(model.ngeom) if model.geom(g).name not in extra])
    return model, remap


class MultiObjectThrowMJX(T.ThrowMJX):
    """Step 4 throw API with noisy object estimates appended to the actor input."""

    action_dim = ACTION_DIM
    obs_dim = OBS_DIM

    def __init__(self, impl="jax", constants=None, worlds=1, naconmax=None, njmax=None, naccdmax=None,
                 estimate_noise=ESTIMATE_NOISE):
        if constants is None:
            from sim.throw_env import v7_start
            constants = T.cpu_constants(start=v7_start(), mount_rule="zone")
        # The reference initializes the shared count transforms, clearance
        # hulls, and contact geometry. The rollout owns a separate MJX model.
        super().__init__(impl="jax", constants={**constants, "ruler_axis": np.array(constants["ruler_axis"], copy=True)})
        old_geoms = self.distance.geoms
        model, remap = _multi_plant(self.model)
        self.model = model
        self.impl = impl
        self.estimate_noise = tuple(estimate_noise)
        self.mx = mjx.put_model(model, impl=impl)
        if impl == "warp":
            self.mx = self.mx.replace(opt=self.mx.opt.replace(_impl=self.mx.opt._impl.replace(warn_overflow=0)))
            self.data0 = mjx.make_data(
                model, impl=impl,
                naconmax=naconmax if naconmax is not None else config.PICKUP_WARP_CONTACTS_PER_ENV * worlds,
                naccdmax=naccdmax if naccdmax is not None else config.PICKUP_WARP_CCD_PER_ENV * worlds,
                njmax=njmax if njmax is not None else config.GPU_THROW_WARP_NJMAX,
            )
        else:
            self.data0 = mjx.make_data(self.mx)

        self.geoms = jnp.asarray([model.geom(name).id for name in NAMES])
        self.ball_geom = model.geom("ball").id
        self.bodies = jnp.asarray([model.body(name).id for name in NAMES])
        joint_ids = [model.joint(name).id for name in NAMES]
        self.qadr = jnp.asarray(model.jnt_qposadr[joint_ids])
        self.vadr = jnp.asarray(model.jnt_dofadr[joint_ids])
        self.clear_geoms = remap[self.clear_geoms]
        self.weight = jnp.pad(self.weight, ((0, 0), (0, len(NAMES) - 1)))
        self.jaw_mask = jnp.zeros(model.ngeom).at[remap].set(self.jaw_mask)
        self.bounce_mask = self.jaw_mask.at[self.geoms].set(1.0)
        self.base_friction = jnp.asarray(model.geom_friction)
        self.base_solref = jnp.asarray(model.geom_solref)

        bits = [T.BALL_BIT, NONSPHERE_BIT, CYLINDER_BIT, NONSPHERE_BIT]
        contacts = np.stack([(model.geom_conaffinity & bit) != 0 for bit in bits])
        self.friction_mask = jnp.asarray(contacts)
        self.guard_distance = T._GeomDistance(model, remap[old_geoms[np.r_[self.arm_idx, self.mount_idx]]])
        self.guard_arm_count = len(self.arm_idx)
        self.distance.geoms = remap[old_geoms]

        radial = np.linspace(0, 1, 17)
        sine = STEEPNESS * radial**EXPONENT
        slope = sine / np.sqrt(1 - sine**2)
        angle = np.arange(24) * (2 * np.pi / 24)
        self.seat_normals = jnp.asarray(np.stack(np.broadcast_arrays(
            slope[:, None] * np.cos(angle), slope[:, None] * np.sin(angle), np.ones((len(radial), len(angle)))
        ), axis=-1).reshape(-1, 3))
        self.seat_intercepts = jnp.asarray(np.repeat((wall(radial)[:, 1] - slope * RADIUS * radial) * 0.001, len(angle)))
        xy = np.stack(np.meshgrid(np.linspace(-0.012, 0.012, 17), np.linspace(-0.012, 0.012, 17)), -1)
        self.seat_xy = jnp.asarray(xy.reshape(-1, 2))
        self.seat_heights = self.seat_intercepts + self.seat_xy @ self.seat_normals[:, :2].T

    def sample_episode(self, key, level=1.0):
        k_base, k_obj, k_est, k_misc = jax.random.split(key, 4)
        obj = sample_throw_object(k_obj)
        noise = jax.random.normal(k_est, (5,))
        mass_noise, extent_noise, drag_noise = self.estimate_noise
        estimate = ObjectEstimate(
            jnp.clip(obj.mass * jnp.exp(mass_noise * noise[0]), 0.001, 0.12),
            jnp.clip(obj.extents_xyz * jnp.exp(extent_noise * noise[1:4]), 0.004, 0.065),
            jnp.clip(obj.drag_coeff * jnp.exp(drag_noise * noise[4]), 0.10, 2.0),
        )
        u = jax.random.uniform(k_misc, (3,))
        return Episode(
            super().sample_episode(k_base, level), obj, estimate,
            OBJECT_SLIDE[0] + u[0] * (OBJECT_SLIDE[1] - OBJECT_SLIDE[0]),
            OBJECT_ROLL[0] + u[1] * (OBJECT_ROLL[1] - OBJECT_ROLL[0]),
            u[2] * (2 * jnp.pi),
        )

    def legacy_episode(self, throw_episode):
        """Put a Step 4 fixture through the ordinary multi-object reset and step."""
        obj = make_object(0, 2 * BALL_RADIUS, 1.0, BALL_MASS, DRAG_CD, self.base_friction[self.ball_geom, 1])
        slide, _, roll = self.base_friction[self.ball_geom]
        estimate = ObjectEstimate(obj.mass, obj.extents_xyz, obj.drag_coeff)
        return Episode(throw_episode, obj, estimate, slide, roll, jnp.array(0.0), reference=True)

    def observation(self, state, noise):
        estimate = state.episode.estimate
        features = jnp.concatenate([
            jnp.atleast_1d(estimate.mass / OBJECT_MASS_KG[1]),
            estimate.extents_xyz / OBJECT_SPAN_M[1],
            jnp.atleast_1d(estimate.drag_coeff / OBJECT_DRAG_CD[1]),
        ])
        return jnp.concatenate([super().observation(state, noise), features]).astype(jnp.float32)

    def episode_model(self, episode):
        model = super().episode_model(episode.throw)
        obj = episode.obj
        g, b = self.geoms[obj.shape_id], self.bodies[obj.shape_id]
        dofs = self.vadr[obj.shape_id] + jnp.arange(6)
        size, half, inertia = properties(obj)
        inv = jnp.stack([1 / obj.mass, jnp.mean(1 / inertia)])
        subtree = model.body_subtreemass.at[0].add(obj.mass - model.body_mass[b]).at[b].set(obj.mass)
        coefficients = jnp.stack([episode.slide * episode.throw.jaw_friction, obj.torsional, episode.roll])
        # Cup faces have higher MuJoCo contact priority than the object, so
        # put the sampled interface friction on both sides of the contact.
        mask = self.friction_mask[obj.shape_id].at[g].set(True) & ~jnp.asarray(episode.reference)
        friction = jnp.where(mask[:, None], coefficients, model.geom_friction)
        return model.replace(
            geom_size=model.geom_size.at[g].set(size),
            geom_rbound=model.geom_rbound.at[g].set(obj.bounding_radius),
            geom_aabb=model.geom_aabb.reshape(-1, 6).at[g, 3:].set(half).reshape(model.geom_aabb.shape),
            geom_friction=friction,
            body_mass=model.body_mass.at[b].set(obj.mass),
            body_inertia=model.body_inertia.at[b].set(inertia),
            body_gravcomp=model.body_gravcomp.at[b].set(0),
            body_subtreemass=subtree,
            body_invweight0=model.body_invweight0.at[b].set(inv),
            dof_invweight0=model.dof_invweight0.at[dofs].set(jnp.repeat(inv, 3)),
            dof_M0=model.dof_M0.at[dofs].set(jnp.concatenate([jnp.full(3, obj.mass), inertia])),
        )

    def _seat(self, obj, yaw, cup_rotation):
        """Minimize gravitational height over non-penetrating placements on the CAD profile."""
        relative_quat = jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])
        rotated_normals = self.seat_normals @ mjx_math.quat_to_mat(relative_quat)
        heights = jnp.max(self.seat_heights + _support(obj, rotated_normals), axis=1) + SEAT_CLEARANCE_M
        positions = jnp.column_stack([self.seat_xy, heights])
        # The finite rim supports an object only while its COM is over the cup.
        inside = jnp.linalg.norm(self.seat_xy, axis=1) <= 0.012
        world_height = positions @ cup_rotation[2]
        index = jnp.argmin(jnp.where(inside, world_height, jnp.inf))
        return positions[index], relative_quat

    def _settle(self, model, qpos, obj, cup_position, cup_rotation):
        """Let contact orient the object with the arm fixed, then clear soft penetration."""
        address = self.qadr[obj.shape_id]
        velocity_indices = self.vadr[obj.shape_id] + jnp.arange(6)
        indices = address + jnp.arange(7)
        hard_start = qpos[indices]

        def tick(carry, k):
            data, best, score, overflow = carry
            pinned = data.replace(qpos=data.qpos.at[:6].set(self.held), qvel=data.qvel.at[:6].set(0))
            stepped = mjx.step(model, pinned)
            pose = stepped.qpos[indices]
            vel = stepped.qvel[velocity_indices]
            local = cup_rotation.T @ (pose[:3] - cup_position)
            supported = jnp.max(jnp.abs(stepped.qfrc_constraint[velocity_indices])) > 1e-8
            seated = (jnp.linalg.norm(local[:2]) < 0.018) & (local[2] >= FLOOR * 0.001)
            speed = jnp.linalg.norm(vel[:3]) + obj.bounding_radius * jnp.linalg.norm(vel[3:])
            update = (k >= SEAT_SETTLE_STEPS // 2) & supported & seated & (speed < score)
            if self.impl == "warp":
                overflow = overflow | stepped._impl.overflow
            return (stepped, jnp.where(update, pose, best), jnp.where(update, speed, score), overflow), None

        start = self.data0.replace(qpos=qpos)
        initial = (start, hard_start, jnp.asarray(jnp.inf, dtype=qpos.dtype), jnp.int32(0))
        (_, pose, _, overflow), _ = jax.lax.scan(tick, initial, jnp.arange(SEAT_SETTLE_STEPS))
        local = cup_rotation.T @ (pose[:3] - cup_position)
        relative_rotation = cup_rotation.T @ mjx_math.quat_to_mat(pose[3:])
        z = jnp.max(self.seat_intercepts + self.seat_normals[:, :2] @ local[:2]
                    + _support(obj, self.seat_normals @ relative_rotation)) + SEAT_CLEARANCE_M
        position = cup_position + cup_rotation @ local.at[2].set(jnp.maximum(local[2], z))
        return qpos.at[indices].set(pose.at[:3].set(position)), overflow

    def reset_from(self, episode, noise):
        qpos = self.data0.qpos.at[:6].set(self.held)
        qpos = qpos.at[self.qadr + 2].set(PARKED_Z_M)
        baseline_qpos = qpos.at[:self.seat_qpos.shape[1]].set(self.seat_qpos[episode.seat])
        kin = mjx.kinematics(self.mx, self.data0.replace(qpos=qpos))
        cup_rotation = kin.xmat[self.cup_body]
        local, quat = self._seat(episode.obj, episode.yaw, cup_rotation)
        seat = kin.xpos[self.cup_body] + cup_rotation @ local
        quat = mjx_math.quat_mul(kin.xquat[self.cup_body], quat)
        address = self.qadr[episode.obj.shape_id]
        qpos = qpos.at[address + jnp.arange(7)].set(jnp.concatenate([seat, quat]))
        qvel_ref = self.data0.qvel.at[:self.seat_qvel.shape[1]].set(self.seat_qvel[episode.seat])
        warmstart_ref = self.data0.qacc_warmstart.at[:self.seat_warmstart.shape[1]].set(self.seat_warmstart[episode.seat])
        model = self.episode_model(episode)
        qpos, seat_overflow = jax.lax.cond(
            episode.reference, lambda: (baseline_qpos, jnp.int32(0)),
            lambda: self._settle(model, qpos, episode.obj, kin.xpos[self.cup_body], cup_rotation),
        )
        data = mjx.forward(model, self.data0.replace(
            qpos=qpos, qvel=jnp.where(episode.reference, qvel_ref, self.data0.qvel),
            qacc_warmstart=jnp.where(episode.reference, warmstart_ref, self.data0.qacc_warmstart),
        ))
        body = self.bodies[episode.obj.shape_id]
        rest = data.xmat[self.cup_body].T @ (data.xpos[body] - data.xpos[self.cup_body])
        zero = jnp.zeros(3, dtype=qpos.dtype)
        no = jnp.array(False)
        tick = jnp.array(-1, jnp.int32)
        book = T.Book(
            outcome=jnp.array(0, jnp.int32), outcome_tick=tick, supported_once=no, released=no,
            off_support_ms=jnp.array(0, jnp.int32), release_pos=zero, release_vel=zero,
            left_seat=no, left_pos=zero, left_vel=zero, left_tick=tick, support_tick=tick,
            end_pos=zero, min_mount=jnp.array(jnp.inf, dtype=qpos.dtype), in_cup=jnp.array(True),
        )
        overflow = seat_overflow | data._impl.overflow if self.impl == "warp" else seat_overflow
        state = State(Frame.from_data(data), servo.reset(self.held), episode, book, self.start_arm.astype(qpos.dtype), self.held,
                      jnp.zeros(ACTION_DIM, dtype=qpos.dtype), jnp.array(0, jnp.int32), rest, zero, overflow)
        return state, self.observation(state, noise)

    def step_with_noise(self, state, action, noise):
        # The Step 4 step uses its indexed rest as an argument to tick. Each
        # object draws its own rest, so route it through a shape-aware scan.
        action = jnp.clip(action, -1.0, 1.0)
        control = state.step_count < self.steps
        goal = jnp.where(control, jnp.clip(state.goal_counts + action[:3] * T.MAX_DELTA_COUNTS,
                                           self.low, self.high), state.goal_counts)
        command = jnp.where(control, self.arm_command(goal), state.command)
        reward = jnp.where(control, -T.ACTION_RATE_PENALTY * jnp.mean((action[:3] - state.prev_action[:3])**2), 0.0)
        prev_action = jnp.where(control, action, state.prev_action)
        goal_q = jnp.clip(command, self.jnt_low, self.jnt_high)
        goal_kin = mjx.kinematics(self.mx, self.data0.replace(qpos=self.data0.qpos.at[:6].set(goal_q)))
        goal_code = jnp.where(control, self.arm_clear(goal_kin)[0], 0)
        first_tick = state.step_count * T.PHYSICS_PER_CONTROL
        goal_fail = (state.book.outcome == 0) & (goal_code != 0)
        book = state.book._replace(
            outcome=jnp.where(goal_fail, goal_code, state.book.outcome).astype(jnp.int32),
            outcome_tick=jnp.where(goal_fail, first_tick - 1, state.book.outcome_tick).astype(jnp.int32),
        )
        episode = state.episode
        model = self.episode_model(episode)
        servo_config = self.servo_config._replace(acceleration=self.servo_config.acceleration * episode.acceleration)
        frame = state.data
        physics = self.data0.replace(qpos=frame.qpos, qvel=frame.qvel, qacc_warmstart=frame.qacc_warmstart, time=frame.time)
        (data, servo_state, book, last_support_vel), overflow = jax.lax.scan(
            lambda carry, k: self.tick(carry, k, first_tick, model, episode, servo_config, command, state.rest),
            (physics, state.servo, book, state.last_support_vel), jnp.arange(T.PHYSICS_PER_CONTROL),
        )
        step_count = state.step_count + 1
        timeout = (book.outcome == 0) & (step_count >= self.steps + T.FLIGHT_STEPS)
        book = book._replace(outcome=jnp.where(timeout, T.CODE["no_landing"], book.outcome).astype(jnp.int32))
        reward, outcome, extra = self.terminal(book, episode, reward)
        overflow = state.overflow | jnp.bitwise_or.reduce(overflow)
        state = State(Frame.from_data(data), servo_state, episode, book, goal, command, prev_action, step_count,
                      state.rest, last_support_vel, overflow)
        return (
            state, self.observation(state, noise), reward, outcome != 0, jnp.array(False),
            {"outcome": outcome, "overflow": overflow, **extra},
        )

    def tick(self, carry, k, first_tick, model, episode, servo_config, command, rest):
        data, servo_state, book, last_support_vel = carry
        kin = mjx.kinematics(self.mx, data)
        friction = servo.update_pose(servo_config, self.gravity_bias(kin), episode.throw.joint_friction)
        servo_state, torque = servo.torque(servo_config, servo_state, command, data.qpos[:6], data.qvel[:6], T.P_GAIN)
        obj = episode.obj
        body = self.bodies[obj.shape_id]
        velocity = data.qvel[self.vadr[obj.shape_id] + jnp.arange(3)]
        drag = drag_force(obj, velocity, kin.xmat[body])
        if episode.throw.ball_pushes is not None:
            push = episode.throw.ball_pushes[(first_tick + k) // self.ball_noise["push_ms"]]
            local = jnp.array([episode.throw.ball_bias, 0.0, 0.0]) + push
            drag += jnp.where(book.in_cup, kin.xmat[self.cup_body] @ local * obj.mass / BALL_MASS, 0.0)
        xfrc = jnp.zeros_like(data.xfrc_applied).at[body, :3].set(drag)
        frictionloss = jnp.zeros_like(model.dof_frictionloss).at[:6].set(friction)
        stepped = mjx.step(model.replace(dof_frictionloss=frictionloss), data.replace(ctrl=torque, xfrc_applied=xfrc))
        book, last_support_vel = self._object_bookkeep(
            book, stepped, velocity, last_support_vel, k, first_tick + k, rest, obj
        )
        overflow = stepped._impl.overflow if self.impl == "warp" else jnp.int32(0)
        return (stepped, servo_state, book, last_support_vel), overflow

    def object_contacts(self, data, obj):
        """Orientation-aware support and landing, conservative arm and mount safeguards."""
        body = self.bodies[obj.shape_id]
        point, rotation = data.xpos[body], data.xmat[body]
        # The active free joint's only constraints come from the cup and jaws.
        # Its generalized force reports physical support on both backends
        # without indexing Warp's batch-global contact records.
        dofs = self.vadr[obj.shape_id] + jnp.arange(6)
        supported = jnp.max(jnp.abs(data.qfrc_constraint[dofs])) > 1e-8
        cup_rotation = data.xmat[self.cup_body]
        local = cup_rotation.T @ (point - data.xpos[self.cup_body])
        cup_up = cup_rotation[:, 2] @ rotation
        bottom = local[2] - _support(obj, cup_up)
        cup = (supported & (bottom <= CUP_RIM_Z_M + 0.002) & (local[2] >= FLOOR * 0.001)
               & (jnp.linalg.norm(local[:2]) <= RADIUS * 0.001 + obj.bounding_radius))
        # The nearest surface plane of a convex arm part bounds its clearance
        # from below. Use the extent along that plane's normal rather than a
        # circumsphere, which is unnecessarily wide for rotated boxes/capsules.
        def sdf(x):
            return self.guard_distance(data, x, 0.0)

        distance, linear = jax.linearize(sdf, point)
        normal = jax.vmap(linear)(jnp.eye(3, dtype=point.dtype)).T
        length = jnp.linalg.norm(normal, axis=1, keepdims=True)
        unit = jnp.nan_to_num(normal / jnp.maximum(length, 1e-8))
        radius = jnp.where(length[:, 0] > 1e-8, _support(obj, unit @ rotation), obj.bounding_radius)
        safety = distance - radius
        floor = point[2] - _support(obj, rotation[2])
        return (supported, cup, jnp.any(safety[:self.guard_arm_count] < 0), floor <= 0,
                jnp.min(safety[self.guard_arm_count:]))

    def _object_bookkeep(self, book, data, velocity, last_support_vel, k, tick, rest, obj):
        point = data.xpos[self.bodies[obj.shape_id]]
        support, cup, arm, table, mount = self.object_contacts(data, obj)
        code = T.CODE
        running = book.outcome == 0
        clear = jax.lax.cond(k % T.CHECK_EVERY == 0, lambda: self.arm_clear(data)[0].astype(jnp.int32),
                             lambda: jnp.zeros((), jnp.int32))
        new = jnp.where(arm, code["touched_arm"], clear)
        local = data.xmat[self.cup_body].T @ (point - data.xpos[self.cup_body])
        dev = jnp.linalg.norm(local - rest)
        seated = cup & (dev <= T.SEATED_RADIUS_M)
        in_zone = (~book.released & (dev <= T.SEATED_RADIUS_M)) if self.mount_rule == "zone" else seated
        margin = jnp.where(in_zone, T.MOUNT_MARGIN_IN_CUP_M, T.MOUNT_MARGIN_M)
        new = jnp.where((new == 0) & (mount < margin), code["near_mount"], new)
        go = running & (new == 0)

        active = go & ~book.released
        resettle = active & seated
        leave = active & ~seated & ~book.left_seat & (dev > T.SEATED_RADIUS_M)
        recaught = go & support & book.released
        new = jnp.where(recaught, code["recaught"], new)
        hold = active & support
        supported_once = book.supported_once | hold
        off = jnp.where(hold, 0, jnp.where(go & ~support & book.supported_once,
                                           book.off_support_ms + 1, book.off_support_ms))
        confirm = go & ~support & book.supported_once & ~book.released & (off >= T.RELEASE_MS)
        released = book.released | confirm
        go = go & ~recaught
        rim = self.rim_clearance(point) + BALL_RADIUS - obj.bounding_radius
        hit = go & released & (rim < 0)
        new = jnp.where(hit, code["hit_tray"], new)
        land = go & ~hit & table
        new = jnp.where(land, jnp.where(released, code["landed"], code["dropped_on_table"]), new)
        ended = running & (new != 0)
        integrated_vel = data.qvel[self.vadr[obj.shape_id] + jnp.arange(3)]
        updated = T.Book(
            outcome=jnp.where(running, new, book.outcome).astype(jnp.int32),
            outcome_tick=jnp.where(ended, tick, book.outcome_tick).astype(jnp.int32),
            supported_once=supported_once, released=released, off_support_ms=off.astype(jnp.int32),
            release_pos=jnp.where(hold, point, book.release_pos),
            release_vel=jnp.where(confirm, last_support_vel, book.release_vel),
            left_seat=(book.left_seat & ~resettle) | leave,
            left_pos=jnp.where(leave, point, book.left_pos),
            left_vel=jnp.where(leave, integrated_vel, book.left_vel),
            left_tick=jnp.where(leave, tick, book.left_tick).astype(jnp.int32),
            support_tick=jnp.where(hold, tick, book.support_tick).astype(jnp.int32),
            end_pos=jnp.where(ended, point, book.end_pos),
            min_mount=jnp.where(running, jnp.minimum(book.min_mount, mount), book.min_mount),
            in_cup=jnp.where(running, cup, book.in_cup),
        )
        return updated, jnp.where(hold, velocity, last_support_vel)
