"""Step 7 pickup. One state per world, batch reset and step with jax.vmap.

The 42 actor inputs keep the calibrated Step 6 sensor frame. Only the sim critic
sees object metadata. post_seat_hold_steps counts extra consecutive handoff states
after the original ten. Dropped-object negatives relocate a carried object onto
the table before the next control interval. Their sensor history survives the drop.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

import config
from hardware.throw_cup.geometry import EXPONENT, RADIUS, STEEPNESS, wall
from sim import pickup_env_mjx as E, pickup_rl_mjx as R, sensor_model as S, servo_v2_jax as servo
from sim.multi_object_model import NAMES, Object, build_model, drag_force, properties, sample_object
from sim.pickup_model import FORBIDDEN_ON_TABLE, ball_rest_in_cup
from sim.pickup_safety import ALLOWED_ON_TABLE, count_ranges, torque_limit_nm
from sim.throw_cup import CUP_BODY, CUP_VISUAL
from sim.throw_frame import ruler_heading
from mujoco.mjx._src import math as mjx_math
from mujoco.mjx._src.solver import Context as ConstraintContext
from sim.throw_model import BALL_RADIUS, CALIBRATION_DELTA_DEG, _mapping, gripper_count_to_rad

EMPTY_CUP_POSE = (1381, 2000, 2900, 1250, 2048, 3200)  # screened, open and level
PRIV_DIM = R.PRIV_DIM + 10  # shape one-hot, extents, radius, mass, Cd
# Exclude non-buffer Warp solver/linesearch iteration-limit flags (OverflowType.ITERATIONS=1<<9, LS_ITERATIONS=1<<10).
_WARP_BUFFER_OVERFLOW_MASK = ~((1 << 9) | (1 << 10))


class Frame(NamedTuple):
    """Persistent integration state and the observed FK snapshot. Warp contact
    workspaces are batch-global scratch and must never be selected per world.
    The torque actuators have no activation state. Each tick writes ctrl/forces.
    """

    qpos: jax.Array
    qvel: jax.Array
    qacc_warmstart: jax.Array
    qfrc_constraint: jax.Array
    time: jax.Array
    xpos: jax.Array
    xmat: jax.Array
    xquat: jax.Array
    geom_xpos: jax.Array

    @classmethod
    def from_data(cls, data):
        return cls(*(getattr(data, name) for name in cls._fields))


class Draw(NamedTuple):
    plant: E.Episode
    object: Object
    drop_planned: jax.Array


class State(NamedTuple):
    env: E.State
    object: Object
    drop_planned: jax.Array
    dropped: jax.Array
    sensors: R.Sensors
    sev: jax.Array
    nudge_mode: jax.Array
    nudge_step: jax.Array
    nudge_above: jax.Array
    nudge_dist: jax.Array
    nudged: jax.Array
    obs: jax.Array
    priv: jax.Array
    done_label: jax.Array


@jax.custom_jvp
def _solve_constraints(model, data):
    """Keep MJX's native Newton solve for the forward trajectory."""
    solved = mjx.solve(model, data)
    return solved.qacc, solved.qfrc_constraint


@_solve_constraints.defjvp
def _constraint_jvp(primals, tangents):
    # MJX 4.0.1's elliptic line search differentiates sqrt(0) on inactive
    # contact rows. Differentiate the solved force balance at its active set
    # instead: R(a, x) = M(x)a - smooth(x) - constraint(a,x) = 0.
    model, data = primals
    accel, force = _solve_constraints(model, data)

    def residual(m, d, a):
        ctx = ConstraintContext.create(m, d.replace(qacc=a), grad=False)
        return ctx.Ma - d.qfrc_smooth - ctx.qfrc_constraint

    hessian = jax.jacfwd(lambda a: residual(model, data, a))(accel)
    _, rhs = jax.jvp(lambda m, d: residual(m, d, accel), primals, tangents)
    da = jnp.linalg.solve(hessian, -rhs)
    # At the solution, constraint force also equals M*a - smooth.
    _, df = jax.jvp(lambda m, d, a: mjx.mul_m(m, d, a) - d.qfrc_smooth, (*primals, accel), (*tangents, da))
    return (accel, force), (da, df)


def _jax_physics_step(model, data):
    # This fixed model has torque actuators, no MJCF sensors and implicitfast.
    # The simulated cameras are advanced once per control step in observe().
    data = mjx.fwd_position(model, data)
    data = mjx.fwd_velocity(model, data)
    data = mjx.fwd_actuation(model, data)
    data = mjx.fwd_acceleration(model, data)
    accel, force = _solve_constraints(model, data)
    return mjx.implicit(model, data.replace(qacc=accel, qfrc_constraint=force))


class Plant(E.PickupMJX):
    """PickupMJX servo v2, gravity bias, count mapping and goal screen."""

    def __init__(self, impl, worlds, buffers):
        model = self.model = build_model()
        self.impl = impl
        self.mx = mjx.put_model(model, impl=impl)
        if impl == "warp":
            self.mx = self.mx.replace(opt=self.mx.opt.replace(_impl=self.mx.opt._impl.replace(warn_overflow=0)))
            limits = dict(
                naconmax=config.PICKUP_WARP_CONTACTS_PER_ENV * worlds,
                naccdmax=config.PICKUP_WARP_CCD_PER_ENV * worlds,
                njmax=config.PICKUP_WARP_NJMAX,
            )
            self.data0 = mjx.make_data(model, impl=impl, **(limits | buffers))
        else:
            self.data0 = mjx.make_data(self.mx)
        self.servo_config = servo.make_config(model.opt.timestep)
        self.torque_max = torque_limit_nm()
        # Count mapping (calibrated, motors 1-5; the gripper's own linear mapping).
        mapping = _mapping()
        self.center = jnp.asarray(np.array(mapping["center_counts"], float))
        self.sign = jnp.asarray(np.array(mapping["sign"], float))
        self.offset = jnp.asarray(np.radians(np.array(mapping["offset_deg"], float) + np.array(CALIBRATION_DELTA_DEG)))
        g0, g1 = gripper_count_to_rad(0.0), gripper_count_to_rad(1.0)
        self.grip_a, self.grip_b = float(g0), float(g1 - g0)  # q6 = a + b * count
        ranges = count_ranges()
        self.low = jnp.asarray([ranges[m][0] for m in range(1, 7)], dtype=jnp.float32)
        self.high = jnp.asarray([ranges[m][1] for m in range(1, 7)], dtype=jnp.float32)
        self.max_delta = jnp.asarray(config.PICKUP_MAX_DELTA_COUNTS, dtype=jnp.float32)
        self.jnt_low = jnp.asarray(model.jnt_range[:6, 0])
        self.jnt_high = jnp.asarray(model.jnt_range[:6, 1])

        # Frames: the ruler frame (x along the arm at the straight pan count), the pan axis, the base edge.
        axis, heading = ruler_heading()
        self.axis = jnp.asarray(np.asarray(axis, float))
        c, s = math.cos(-heading), math.sin(-heading)
        self.to_ruler_rot = jnp.asarray([[c, -s], [s, c]])  # world -> ruler: (xy - axis) @ rot.T + axis
        self.edge_x = config.THROW_F3_EDGE_X

        # Bodies, the ball, the seat point.
        self.ball_body = model.body("ball").id
        joint = model.joint("ball").id
        self.ball_q, self.ball_v = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        self.ball_geom = model.geom("ball").id
        self.cup_body = model.body(CUP_BODY).id
        self.tip_geom = model.geom("moving_jaw_sph_tip1").id
        self.rest = jnp.asarray(ball_rest_in_cup())

        # Geometry for the goal screen: hull points of the forbidden and the allowed parts (sim/pickup_safety.py).
        forbidden_bodies = {model.body(n).id for n in FORBIDDEN_ON_TABLE}
        allowed_bodies = {model.body(n).id for n in ALLOWED_ON_TABLE}
        cup_visual = model.geom(CUP_VISUAL).id

        def points(bodies, geom_ok):
            out = []
            for g in range(model.ngeom):
                if model.geom_bodyid[g] not in bodies or not geom_ok(g) or model.geom(g).name.endswith("_cylinder_pad"):
                    continue
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[g]
                    p = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                else:
                    centre, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
                    p = centre + half * np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
                out.append((g, jnp.asarray(E._hull(np.asarray(p, float)))))
            return out

        self.forbidden_pts = points(forbidden_bodies, lambda g: True)
        self.allowed_pts = points(allowed_bodies, lambda g: model.geom_bodyid[g] != self.cup_body or g == cup_visual)

        # Gravity load per joint (the servo's load-dependent friction), as sim/throw_env_mjx.py.
        below = np.zeros((6, model.nbody))
        for j in range(6):
            for b in range(model.nbody):
                parent = b
                while parent != 0:
                    if parent == model.jnt_bodyid[j]:
                        below[j, b] = 1.0
                        break
                    parent = model.body_parentid[parent]
        self.weight = jnp.asarray(below * model.body_mass[None, :])
        self.gravity = jnp.asarray(model.opt.gravity)

        # Randomized geoms.
        grip_bodies = {model.body(n).id for n in ("gripper", "moving_jaw_so101_v1", "camera_mount", CUP_BODY)}
        grip = [g for g in range(model.ngeom) if model.geom_bodyid[g] in grip_bodies]
        self.jaw_mask = jnp.zeros(model.ngeom).at[jnp.asarray(grip)].set(1.0)
        self.base_friction = jnp.asarray(model.geom_friction)
        self.bodies = jnp.array([model.body(n).id for n in NAMES])
        self.geoms = jnp.array([model.geom(n).id for n in NAMES])
        self.qadr = jnp.array([model.jnt_qposadr[model.joint(n).id] for n in NAMES])
        self.vadr = jnp.array([model.jnt_dofadr[model.joint(n).id] for n in NAMES])
        # Tangent planes of the CAD bowl, sampled in radius and azimuth. For a
        # centred, oriented solid, the lowest feasible COM touches one of them.
        t = np.linspace(0, 1, 9)
        sine = STEEPNESS * t**EXPONENT
        slope = sine / np.sqrt(1 - sine**2)
        a = np.arange(16) * (2 * np.pi / 16)
        self.normals = jnp.array(
            np.stack(
                np.broadcast_arrays(slope[:, None] * np.cos(a), slope[:, None] * np.sin(a), np.ones((9, 16))), -1
            ).reshape(-1, 3)
        )
        self.intercepts = jnp.array(np.repeat((wall(t)[:, 1] - slope * RADIUS * t) * 0.001, 16))
        self.ref_z = jnp.max(self.intercepts + BALL_RADIUS * jnp.linalg.norm(self.normals, axis=1))

    def tick(self, carry, k, model, episode, servo_config, previous, new, tau_max):
        data, servo_state, saturated = carry
        command = jnp.where(k < episode.delay_ticks, previous, new)
        kin = mjx.kinematics(self.mx, data)
        friction = servo.update_pose(servo_config, self.gravity_bias(kin), episode.joint_friction)
        servo_state, torque = servo.torque(servo_config, servo_state, command, data.qpos[:6], data.qvel[:6], E.P_GAIN)
        saturated += jnp.mean((jnp.abs(torque[:5]) >= tau_max).astype(jnp.float32))
        frictionloss = jnp.zeros_like(model.dof_frictionloss).at[:6].set(friction)
        physics = _jax_physics_step if self.impl == "jax" else mjx.step
        data = physics(
            model.replace(dof_frictionloss=frictionloss), data.replace(ctrl=jnp.clip(torque, -tau_max, tau_max))
        )
        return (data, servo_state, saturated), None

    def episode_model(self, episode, obj):
        m = self.mx
        i = obj.shape_id
        g, b = self.geoms[i], self.bodies[i]
        size, half, inertia = properties(obj)
        dofs = self.vadr[i] + jnp.arange(6)
        diag = jnp.concatenate([jnp.full(3, obj.mass), inertia])
        inv = jnp.stack([1 / obj.mass, jnp.mean(1 / inertia)])
        friction = self.base_friction.at[:, 0].multiply(1 + self.jaw_mask * (episode.jaw_friction - 1))
        friction = friction.at[g].set(jnp.stack([episode.ball_slide, obj.torsional, episode.ball_roll]))
        subtree = m.body_subtreemass.at[0].add(obj.mass - m.body_mass[b]).at[b].set(obj.mass)
        return m.replace(
            geom_size=m.geom_size.at[g].set(size),
            geom_rbound=m.geom_rbound.at[g].set(obj.bounding_radius),
            geom_aabb=m.geom_aabb.reshape(-1, 6).at[g, 3:].set(half).reshape(m.geom_aabb.shape),
            geom_friction=friction,
            body_mass=m.body_mass.at[b].set(obj.mass),
            body_inertia=m.body_inertia.at[b].set(inertia),
            body_gravcomp=m.body_gravcomp.at[b].set(0),
            body_subtreemass=subtree,
            body_invweight0=m.body_invweight0.at[b].set(inv),
            dof_invweight0=m.dof_invweight0.at[dofs].set(jnp.repeat(inv, 3)),
            dof_M0=m.dof_M0.at[dofs].set(diag),
        )

    def geometry(self, data, obj):
        body = self.bodies[obj.shape_id]
        rot = data.xmat[self.cup_body]
        local = rot.T @ (data.xpos[body] - data.xpos[self.cup_body])
        n = self.normals @ (rot.T @ data.xmat[body])
        half = obj.extents_xyz / 2
        radial = jnp.sqrt(jnp.maximum(jnp.sum(n[:, :2] ** 2, axis=1), 1e-20))
        length = jnp.linalg.norm(self.normals, axis=1)
        supports = jnp.stack(
            [
                half[0] * length,
                jnp.abs(n) @ half,
                half[0] * radial + half[2] * jnp.abs(n[:, 2]),
                half[0] * length + (half[2] - half[0]) * jnp.abs(n[:, 2]),
            ]
        )
        dz = jnp.max(self.intercepts + supports[obj.shape_id]) - self.ref_z
        rest = self.rest.at[2].add(dz)
        rel = local - rest
        tilt = jnp.arccos(jnp.clip(rot[2, 2], -1.0, 1.0))
        xy_tol = jnp.maximum(0.003, E.IN_CUP_RADIAL_M + BALL_RADIUS - half[0])
        seated = (
            (jnp.linalg.norm(rel[:2]) < xy_tol)
            & (rel[2] > -E.IN_CUP_BELOW_M)
            & (rel[2] < E.IN_CUP_ABOVE_M)
            & (tilt < math.radians(E.IN_CUP_MAX_TILT_DEG))
        )
        dist = jnp.linalg.norm(rel)
        height = data.xpos[body, 2] - obj.z0
        near = (dist < E.NEAR_SEAT_M + obj.bounding_radius - BALL_RADIUS) & (height > E.NEAR_MIN_HEIGHT_M)
        return seated, near, dist, tilt, height, data.xpos[self.cup_body] + rot @ rest


class MultiObjectMJX(R.PickupRLMJX):
    def __init__(
        self,
        impl="jax",
        steps=R.EPISODE_STEPS,
        post_seat_hold_steps=30,
        drop_probability=0.15,
        drag_probability=0.5,
        nudge_p=R.NUDGE_P,
        worlds=1,
        sensor_params=None,
        empty_probability=0.05,
        min_extent_m=0.018,
        timeout_penalty=False,
        **warp_buffers,
    ):
        if steps < 1 or post_seat_hold_steps < 0 or worlds < 1:
            raise ValueError("invalid episode length, hold or world count")
        if any(not 0 <= p <= 1 for p in (drop_probability, drag_probability, nudge_p, empty_probability)):
            raise ValueError("episode probabilities must be in [0, 1]")
        self.base = Plant(impl, worlds, warp_buffers)
        self.steps, self.post_seat_hold_steps = steps, post_seat_hold_steps
        self.empty_probability = empty_probability
        # Step 7 run 2 options (defaults = run 1): the smallest object's longest extent, and whether a timeout ends with
        # the lost penalty (run 2B: otherwise running out the clock is free and losing the object is not).
        self.min_extent_m, self.timeout_penalty = min_extent_m, timeout_penalty
        self.drop_probability, self.drag_probability = drop_probability, drag_probability
        self.nudge_cfg = jnp.asarray([nudge_p, R.NUDGE_GEOMETRIC_SHARE, *R.NUDGE_ABOVE_M, *R.NUDGE_M], jnp.float32)
        self.P = jax.tree.map(jnp.asarray, S.load_params() if sensor_params is None else sensor_params)
        self.mount_body = self.base.model.body("camera_mount").id

    def sample_episode(self, key):
        b = self.base
        k = jax.random.split(key, 15)

        def uniform(i, bounds, shape=()):
            return jax.random.uniform(k[i], shape, minval=bounds[0], maxval=bounds[1])

        r = uniform(0, E.ZONE_X_CM) * 0.01 + b.edge_x - b.axis[0]
        theta = jnp.radians(uniform(1, (-E.ZONE_ANGLE_DEG, E.ZONE_ANGLE_DEG)))
        xy = b.from_ruler(b.axis + r * jnp.array([jnp.cos(theta), jnp.sin(theta)]))
        start = jnp.clip(
            jnp.array(R.V7_START) + uniform(2, (-1.0, 1.0), (6,)) * jnp.array(E.START_JITTER), b.low, b.high
        )
        start = jnp.where(b.goal_unsafe(start), jnp.asarray(R.V7_START), start)
        # Hard negative even before a policy learns to carry: the open, upright
        # cup is already raised while the actual object remains on the table.
        start = jnp.where(uniform(14, (0.0, 1.0)) < self.empty_probability, jnp.asarray(EMPTY_CUP_POSE), start)
        plant = E.Episode(
            xy,
            start,
            uniform(3, E.BALL_SLIDE),
            uniform(4, E.BALL_ROLL),
            uniform(5, E.JAW_FRICTION),
            uniform(6, E.JOINT_FRICTION, (6,)),
            uniform(7, E.ACCELERATION),
            uniform(8, E.TORQUE_SCALE),
            jnp.radians(uniform(9, E.LIFT_OFFSET_DEG)),
            jax.random.normal(k[10], (2,)) * E.BALL_BIAS_M,
            jax.random.randint(k[11], (), E.DELAY_TICKS[0], E.DELAY_TICKS[1] + 1),
            0,
            start,
            0,
        )
        return Draw(plant, sample_object(k[12], self.drag_probability, self.min_extent_m), uniform(13, (0.0, 1.0)) < self.drop_probability)

    def reset_from(self, draw, key, sev=None, nudge_cfg=None):
        cfg = self.nudge_cfg if nudge_cfg is None else nudge_cfg
        b, e, obj = self.base, draw.plant, draw.object
        k = jax.random.split(key, 8)
        q = b.counts_to_q(e.start, e.lift_offset)
        # Park *all* candidates, including the original sphere whose XML start is
        # in the workspace, then place one object. Every reset starts at identity.
        qpos = b.data0.qpos.at[:6].set(q).at[b.qadr + 2].set(2.0)
        xyz = jnp.append(e.ball_xy, obj.z0 + 0.0005)
        qpos = qpos.at[b.qadr[obj.shape_id] + jnp.arange(3)].set(xyz)
        data = mjx.kinematics(b.mx, b.data0.replace(qpos=qpos))
        distance = b.geometry(data, obj)[2]
        env_state = E.State(
            Frame.from_data(data),
            servo.reset(q),
            e,
            e.start,
            jnp.zeros(6),
            q,
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.minimum(distance, E.PROGRESS_CLIP_M),
            jnp.array(False),
        )
        if sev is None:
            sev = jax.random.choice(k[1], 3, p=jnp.asarray(S.SEVERITY_P))
        sev = jnp.asarray(sev, jnp.int32)
        wrist = S.wrist_reset(
            jnp, self.P, sev, jax.random.uniform(k[2], (S.WRIST_EP_U,)), jax.random.normal(k[3], (S.WRIST_EP_N,))
        )
        c920 = S.c920_reset(
            jnp, self.P, sev, jax.random.uniform(k[4], (S.C920_EP_U,)), jax.random.normal(k[5], (S.C920_EP_N,))
        )
        u = jax.random.uniform(k[6], (5,))
        mode = jnp.where(u[0] < cfg[0], jnp.where(u[1] < cfg[1], 1, 2), 0).astype(jnp.int32)
        state = State(
            env=env_state,
            object=obj,
            drop_planned=draw.drop_planned,
            dropped=jnp.array(False),
            sensors=R.Sensors(wrist, c920),
            sev=sev,
            nudge_mode=mode,
            nudge_step=jnp.floor(R.NUDGE_STEP[0] + u[2] * (R.NUDGE_STEP[1] - R.NUDGE_STEP[0])).astype(jnp.int32),
            nudge_above=cfg[2] + u[3] * (cfg[3] - cfg[2]),
            nudge_dist=cfg[4] + u[4] * (cfg[5] - cfg[4]),
            nudged=jnp.array(False),
            obs=jnp.zeros(R.OBS_DIM, jnp.float32),
            priv=jnp.zeros(PRIV_DIM, jnp.float32),
            done_label=jnp.array(0.0),
        )
        return self.observe(state, k[7])

    # ---- observation ----

    def observe(self, state, key):
        """Advance the simulated sensors on the current physical state; build the actor and critic inputs."""
        b, d, e = self.base, state.env.data, state.env.episode
        k = jax.random.split(key, 5)
        rot = d.xmat[b.cup_body]
        seat = d.xpos[b.cup_body] + rot @ b.rest
        obj = state.object
        ball = d.xpos[b.bodies[obj.shape_id]]
        ball_cup = rot.T @ (ball - seat)
        m_pos, m_rot = d.xpos[self.mount_body], d.xmat[self.mount_body]
        cam_pos = m_pos + m_rot @ jnp.asarray(S.CAM_POS)
        ball_cam = (m_rot @ jnp.asarray(S.CAM_ROT)).T @ (ball - cam_pos)
        lifted = d.xpos[b.cup_body][2] > S.LIFTED_Z
        ball_cm = self._cm(ball[:2])
        over = jnp.linalg.norm(seat[:2] - ball[:2])
        (rel, p), wrist = S.wrist_step(
            jnp,
            self.P,
            state.sensors.wrist,
            ball_cup,
            ball_cam,
            lifted,
            jax.random.uniform(k[0], (S.WRIST_U,)),
            jax.random.normal(k[1], (S.WRIST_N,)),
        )
        (cx, cy, cp, fresh, age), c920 = S.c920_step(
            jnp,
            self.P,
            state.sensors.c920,
            ball_cm,
            over,
            jax.random.uniform(k[2], (S.C920_U,)),
            jax.random.normal(k[3], (S.C920_N,)),
            ball[2] - obj.z0,
        )
        c920_vec = jnp.stack([(cx - 18.0) / 12.0, cy / 20.0, cp, fresh, jnp.minimum(age, 30.0) / 30.0])
        # Proprio from the noisy encoders (the hidden sag removed), as PickupCPU.encoders + ActorInputs.
        enc = d.qpos[:6].at[1].add(-e.lift_offset) + jax.random.normal(k[4], (6,)) * (
            E.OBS_NOISE_COUNTS * E.COUNTS_TO_RAD
        )
        kin = E.mjx.kinematics(b.mx, b.data0.replace(qpos=b.data0.qpos.at[:6].set(enc)))
        cr = kin.xmat[b.cup_body]
        k_seat = kin.xpos[b.cup_body] + cr @ b.rest
        seat_cm = self._cm(k_seat[:2])
        goal = state.env.goal_counts
        obs = jnp.concatenate(
            [
                rel / 0.10,
                p[None],
                c920_vec,
                enc,
                d.qvel[:6] * 0.1,
                (goal - 2048.0) / 1000.0,
                jnp.stack([(seat_cm[0] - 18.0) / 12.0, seat_cm[1] / 20.0, k_seat[2] * 10]),
                cr[:, 0],
                cr[:, 2],
                b.counts_to_q(goal, 0.0) - enc,
            ]
        ).astype(jnp.float32)
        in_cup, near, _, tilt, height, _ = b.geometry(d, obj)
        done = (
            in_cup
            & (height >= E.SUCCESS_HEIGHT_M)
            & (tilt <= math.radians(E.SUCCESS_TILT_DEG))
            & (goal[5] >= E.SUCCESS_GRIPPER_MIN)
        ).astype(jnp.float32)
        v = d.qvel[b.vadr[obj.shape_id] + jnp.arange(3)]
        priv = jnp.concatenate(
            [
                obs,
                jnp.concatenate([b.to_ruler(ball[:2]) - b.axis, ball[2:3]]) * 5,
                jnp.concatenate([v[:2] @ b.to_ruler_rot.T, v[2:3]]) * 0.5,
                ball_cup * 10,
                jnp.stack(
                    [
                        jnp.degrees(e.lift_offset) / 5,
                        e.ball_slide,
                        e.ball_roll * 1e3,
                        e.jaw_friction,
                        e.torque_scale,
                        e.acceleration,
                        in_cup.astype(jnp.float32),
                        near.astype(jnp.float32),
                        tilt / jnp.pi,
                        height * 10,
                        state.env.held_steps / 10.0,
                        state.env.step_count / self.steps,
                    ]
                ),
                jax.nn.one_hot(state.sev, 3),
                jnp.stack(
                    [
                        wrist["drop"],
                        (wrist["burst"] > 0).astype(jnp.float32),
                        wrist["phantom"] * (wrist["burst"] > 0),
                        c920["age"] / 30.0,
                        state.nudged.astype(jnp.float32),
                        done,
                    ]
                ),
                jax.nn.one_hot(obj.shape_id, 4),
                obj.extents_xyz * 25,
                jnp.stack([obj.bounding_radius * 50, obj.mass * 20, obj.drag_coeff]),
            ]
        ).astype(jnp.float32)
        return state._replace(sensors=R.Sensors(wrist, c920), obs=obs, priv=priv, done_label=done)

    def _displace(self, state, key):
        """Table nudge or a one-shot drop, with a fresh progress reference on either."""
        b, s, obj = self.base, state.env, state.object
        d = s.data
        i = obj.shape_id
        ball = d.xpos[b.bodies[i]]
        seated, near, _, _, height, seat = b.geometry(d, obj)
        offset = seat - ball
        geometric = (
            (0 < offset[2]) & (offset[2] < state.nudge_above) & (jnp.linalg.norm(offset[:2]) < R.NUDGE_LATERAL_M)
        )
        timed = s.step_count >= state.nudge_step
        trigger = ((state.nudge_mode == 1) & geometric) | ((state.nudge_mode == 2) & timed)
        angle = jax.random.uniform(key, (), minval=-jnp.pi, maxval=jnp.pi)
        direction = jnp.array([jnp.cos(angle), jnp.sin(angle)])
        drop = state.drop_planned & ~state.dropped & (seated | near) & (height > E.MILESTONE_HEIGHT_M)
        # A drop lands within +-90 deg of the direction to the pickup zone's centre (Neon audit 2026-11-24: a fully
        # random 9 cm jump could land behind the object, at the base or out of reach). Nudges keep any direction.
        centre = b.from_ruler(b.axis + (0.005 * sum(E.ZONE_X_CM) + b.edge_x - b.axis[0]) * jnp.array([1.0, 0.0]))
        inward = jnp.arctan2(centre[1] - ball[1], centre[0] - ball[0]) + angle / 2
        direction = jnp.where(drop, jnp.array([jnp.cos(inward), jnp.sin(inward)]), direction)
        dist = jnp.where(drop, 0.09, state.nudge_dist)
        # Preserve orientation on a table nudge. Restore upright posture on a drop.
        moved = jnp.append(ball[:2] + dist * direction, jnp.where(drop, obj.z0 + 0.0005, ball[2]))
        extra = jnp.maximum(obj.bounding_radius - BALL_RADIUS, 0.0)
        clear = (jnp.linalg.norm(moved - seat) > R.NUDGE_CLEAR_SEAT_M + extra) & (
            jnp.linalg.norm(moved - d.geom_xpos[b.tip_geom]) > R.NUDGE_CLEAR_TIP_M + extra
        )
        # A toppled prism may rest on a different face from its reset orientation.
        up = d.xmat[b.bodies[i]][2]
        half = obj.extents_xyz / 2
        support = jnp.array(
            [
                half[0],
                jnp.abs(up) @ half,
                half[0] * jnp.hypot(up[0], up[1]) + half[2] * abs(up[2]),
                half[0] + (half[2] - half[0]) * abs(up[2]),
            ]
        )[i]
        nudge = trigger & (ball[2] < support + 0.005) & clear & ~state.nudged & ~drop
        drop = drop & clear
        now = nudge | drop
        qa, va = b.qadr[i], b.vadr[i]
        xyz, quat, vel = qa + jnp.arange(3), qa + 3 + jnp.arange(4), va + jnp.arange(6)
        qpos = d.qpos.at[xyz].set(jnp.where(now, moved, d.qpos[xyz]))
        qpos = qpos.at[quat].set(jnp.where(drop, jnp.array([1.0, 0.0, 0.0, 0.0]), qpos[quat]))
        data = b.data0.replace(
            qpos=qpos,
            qvel=d.qvel.at[vel].set(jnp.where(now, 0.0, d.qvel[vel])),
            qacc_warmstart=d.qacc_warmstart.at[vel].set(jnp.where(now, 0.0, d.qacc_warmstart[vel])),
            qfrc_constraint=d.qfrc_constraint.at[vel].set(jnp.where(now, 0.0, d.qfrc_constraint[vel])),
            time=d.time,
        )
        kin = mjx.kinematics(b.mx, data)
        distance = jnp.minimum(b.geometry(kin, obj)[2], E.PROGRESS_CLIP_M)
        e = s.episode._replace(ball_xy=jnp.where(now, moved[:2], s.episode.ball_xy))
        return s._replace(data=data, episode=e, seat_distance=jnp.where(now, distance, s.seat_distance)), nudge, drop

    def step(self, state, action, key):
        """One 30 Hz step. action: 6 goal deltas (clipped to [-1, 1] here). Returns (state, reward, done, info)."""
        b = self.base
        k_nudge, k_obs = jax.random.split(key)
        action = jnp.clip(action, -1.0, 1.0)
        s, nudged_now, dropped = self._displace(state, k_nudge)
        obj = state.object
        e = s.episode
        proposed = jnp.clip(s.goal_counts + action * b.max_delta, b.low, b.high)
        refused = b.goal_unsafe(proposed)
        grip_only = s.goal_counts.at[5].set(proposed[5])
        grip_refused = b.goal_unsafe(grip_only)
        goal = jnp.where(refused, jnp.where(grip_refused, s.goal_counts, grip_only), proposed)
        command = b.counts_to_q(jnp.round(goal), e.lift_offset)
        model = b.episode_model(e, obj)
        servo_config = b.servo_config._replace(acceleration=b.servo_config.acceleration * e.acceleration)
        tau_max = b.torque_max * e.torque_scale
        body = b.bodies[obj.shape_id]

        def tick(carry, k):
            d, servos, saturation = carry
            v = d.qvel[b.vadr[obj.shape_id] + jnp.arange(3)]
            # Use the current free-joint quaternion (xmat lags integration by one tick).
            rotation = mjx_math.quat_to_mat(d.qpos[b.qadr[obj.shape_id] + 3 + jnp.arange(4)])
            # The free joint has no limits or dry friction. Its translational
            # constraint force from the previous 1 ms tick detects support/grip
            # on both backends, including Warp's batch-global contact storage.
            contact_load = d.qfrc_constraint[b.vadr[obj.shape_id] + jnp.arange(3)]
            free = jnp.max(jnp.abs(contact_load)) < 1e-8
            force = jnp.where(free, drag_force(obj, v, rotation), 0.0)
            d = d.replace(xfrc_applied=d.xfrc_applied.at[body, :3].set(force))
            result, _ = b.tick((d, servos, saturation), k, model, e, servo_config, s.command, command, tau_max)
            overflow = result[0]._impl.overflow if b.impl == "warp" else jnp.int32(0)
            return result, overflow

        (data, servo_state, saturated), overflow = jax.lax.scan(
            tick, (s.data, s.servo, jnp.zeros(())), jnp.arange(E.PHYSICS_PER_CONTROL)
        )
        saturated = saturated / E.PHYSICS_PER_CONTROL
        in_cup, near, seat_distance, tilt, height, _ = b.geometry(data, obj)
        ball = data.xpos[body]
        held = (
            in_cup
            & (height >= E.SUCCESS_HEIGHT_M)
            & (tilt <= math.radians(E.SUCCESS_TILT_DEG))
            & (goal[5] >= E.SUCCESS_GRIPPER_MIN)
        )
        held_steps = jnp.where(held, s.held_steps + 1, 0)
        step_count = s.step_count + 1
        distance = jnp.minimum(seat_distance, E.PROGRESS_CLIP_M)
        carried = in_cup | near
        milestone = carried & (height > E.MILESTONE_HEIGHT_M) & ~s.milestone_paid
        level = in_cup & (tilt <= math.radians(E.SUCCESS_TILT_DEG))
        opening = jnp.clip((goal[5] - E.JAW_RAMP_FROM) / (E.SUCCESS_GRIPPER_MIN - E.JAW_RAMP_FROM), 0.0, 1.0)
        level_rate = E.LEVEL_SHARE + (1.0 - E.LEVEL_SHARE) * opening
        lift_rate = jnp.where(level, level_rate, jnp.where(carried, E.NEAR_SHARE, 0.0))
        reward = (
            E.PROGRESS_GAIN * (s.seat_distance - distance)
            + E.MAX_STEP_REWARD * lift_rate * jnp.clip(height / 0.08, 0.0, 1.0)
            + E.MILESTONE_BONUS * milestone
            - E.STALL_PENALTY * saturated
            - E.ACTION_RATE_PENALTY * jnp.mean((action - s.prev_action) ** 2)
            - E.REFUSED_PENALTY * refused
        )
        success = held_steps >= E.SUCCESS_STEPS + self.post_seat_hold_steps
        cm = self._cm(ball[:2])
        angle = jnp.degrees(jnp.arctan2(cm[1], cm[0] + (self.base.edge_x - self.base.axis[0]) * 100))
        lost = ~carried & ((cm[0] > R.LOST_X_CM) | (jnp.abs(angle) > R.LOST_ANGLE_DEG) | (ball[2] < 0.0))
        outcome = jnp.where(success, R.CODE["success"], jnp.where(lost, R.CODE["lost"], 0))
        timeout = (outcome == 0) & (step_count >= self.steps)
        outcome = jnp.where(timeout, R.CODE["timeout"], outcome).astype(jnp.int32)
        remaining = (self.steps - step_count).astype(jnp.float32)
        reward = reward + jnp.where(
            outcome == R.CODE["success"],
            E.SUCCESS_BONUS + remaining * E.MAX_STEP_REWARD,
            jnp.where((outcome == R.CODE["lost"]) | (self.timeout_penalty & timeout), E.FAILURE_REWARD, 0.0),
        )
        reward = reward * E.REWARD_SCALE
        env = E.State(
            data=Frame.from_data(data),
            servo=servo_state,
            episode=e,
            goal_counts=goal,
            prev_action=action,
            command=command,
            step_count=step_count,
            held_steps=held_steps,
            outcome=outcome,
            seat_distance=distance,
            milestone_paid=s.milestone_paid | milestone,
        )
        state = self.observe(
            state._replace(env=env, dropped=state.dropped | dropped, nudged=state.nudged | nudged_now), k_obs
        )
        info = {
            "outcome": outcome,
            "refused": refused,
            "in_cup": in_cup,
            "carried": carried,
            "nudged_now": nudged_now,
            "overflow": jnp.any((overflow & _WARP_BUFFER_OVERFLOW_MASK) != 0),
            "overflow_bits": jnp.bitwise_or.reduce(overflow),
            "terminated": success | lost,
            "truncated": timeout,
            "dropped_now": dropped,
            "saturated": saturated,
            "height": height,
        }
        return state, reward, outcome != 0, info
