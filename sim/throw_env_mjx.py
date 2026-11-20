"""GPU port, stage B1/B2: the throw env (sim/throw_env.py v4, seat "cup") on MJX, one env per call,
batched with jax.vmap (notes/gpu_port.md, "Stage B1"). v4 (stage B2): launch-state reset on
resettling + LEFT_SEAT_MAX_MS, flight 0.8 s, v4 rewards, 18-value observation, targets 27-39 cm.

Same observation (18), action (4, the 4th ignored), reward, outcomes, rules and randomization as
ThrowEnv(seat="cup", randomize=True, cup_collision="coarse"). The CPU env stays the reference, and
final policies are always evaluated in the CPU env with the FINE cup.
Read sim/throw_env.py's docstring for the task; only the differences are listed here:

- Solver: Newton (MJX has no PGS); the model's iterations (10) and line search (20) are kept.
- Seated states: produced on the CPU by ThrowEnv (ThrowSim.seat_cup, same jitter, same survivors)
  and loaded into MJX (cpu_constants). MJX never seats a ball itself.
- Contacts in the physics: the ball against the jaws and the cup (the bodies that may hold it), and
  the shoulder against lower arm / wrist / gripper / mount / moving jaw (the only arm self-contacts a
  CPU census of throw episodes found; stage A found the same class for reach). Every other ball
  contact ends the episode in the CPU env on its first tick (another arm part = touched_arm, the
  table = landed / dropped_on_table), so its force never matters: those are detected geometrically.
- Contact bookkeeping is geometric for every backend: the ball "touches" a geom when the exact
  sphere-to-geom distance is < 0 (boxes, spheres, capsules, cylinders in closed form; meshes as
  their convex hull, as MuJoCo collides them: inside = max plane distance, outside = nearest hull
  triangle). Evaluated at the same pose as the CPU's contacts (data.xpos after mjx.step = the start
  of the tick). Warp keeps one contact list for all worlds, so reading contacts inside vmap is
  awkward; the geometry is the same for both backends and is tested against the CPU contacts.
- Camera-mount distance: the same exact sphere-to-geom distance for the mount's five geoms (incl.
  the non-colliding bracket mesh, as its convex hull), instead of mj_geomDistance.
- Gripper clearance (table and tray): the vertices of sim/clearance.py; the table minimum uses only
  each geom's hull vertices (the lowest point is always one), the over-tray minimum uses all.
- After an outcome the physics keeps running until the end of the control step (vmap cannot stop
  one env); the outcome, landing and launch are frozen at the outcome tick, as in the CPU env. The
  final observation is therefore from the end of the step, not the outcome tick (it is a terminal
  observation; PPO does not bootstrap from it).
- Random numbers: JAX keys, so a seed gives other draws than the CPU env. reset_from() takes an
  explicit draw (Episode) for the equivalence tests.
- Backend: impl="jax" (MJX-JAX, Mac CPU, tests) or impl="warp" (MuJoCo Warp, NVIDIA GPU, float32).
- Env v5 (opt-in through cpu_constants(start=..., ball_noise=...)): start pose and ThrowEnv's ball
  noise. The draw (bias, push table) is part of Episode (default None = v4, the same computation as
  before); in_cup (ball touched the cup on the previous tick) is in Book.
- Env v6 (opt-in, cpu_constants(mount_rule="zone"), ball_noise "clean_share"): ThrowEnv's v6 options.
- Noise curriculum (v7b): reset(key, level) multiplies the episode's ball-noise draw by level (0..1);
  the training loop sets it from constants["schedule"] (experiments/gpu/ppo_throw.py). Default 1.0.

Usage (one env; vmap for a batch):
    env = ThrowMJX(impl="jax")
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
from scipy.spatial import ConvexHull

import config
from sim import servo_v2_jax as servo
from sim.arm import COUNTS_TO_RAD
from sim.servo_v2 import ArmServos
from sim.throw_model import AIR_DENSITY, BALL_RADIUS, DRAG_CD, gripper_count_to_rad, throw_spec

# --- the CPU env's constants (sim/throw_env.py v3; copied so this module needs no gymnasium /
# so101 import; tests/test_throw_mjx.py checks they are equal) ---
CONTROL_HZ = 30
PHYSICS_PER_CONTROL = 33
CONTROL_STEPS = 36                 # round(CONTROL_S * CONTROL_HZ)
FLIGHT_STEPS = 25                  # ceil(0.8 s * 1000 / 33) (env v4: FLIGHT_S 0.8)
MAX_DELTA_COUNTS = 114
TARGET_X = config.THROW_RL_TARGET_X
RAND_JAW_FRICTION = (0.6, 1.5)
RAND_ACCELERATION = (0.95, 1.05)
RAND_JOINT_FRICTION = config.REACH_RAND_FRICTION
RAND_BOUNCE_P = 0.5
BOUNCE_DAMPRATIO = 0.2
OBS_NOISE_COUNTS = config.REACH_RAND_OBS_NOISE_COUNTS
ACTION_RATE_PENALTY = 0.005
RELEASE_MS = 20
MIN_RELEASE_ANGLE_DEG = 10
MIN_FLIGHT_M = 0.10
DROP_REWARD = -0.35
FAILURE_REWARD = -0.5
HIT_TRAY_REWARD = -0.5
TARGET_CENTRE, TARGET_HALF = (TARGET_X[0] + TARGET_X[1]) / 2, (TARGET_X[1] - TARGET_X[0]) / 2
LEFT_SEAT_MAX_MS = 100
MOUNT_MARGIN_M = 0.02
MOUNT_MARGIN_IN_CUP_M = 0.01
SEATED_RADIUS_M = 0.015
CHECK_EVERY = 5
P_GAIN = 32
OPEN_GOAL_COUNT = 3200
GRAVITY_Z = -9.81

# Outcomes (0 = none). The names are the CPU env's info["outcome"].
OUTCOMES = ("", "touched_arm", "clearance", "tray_clearance", "near_mount", "recaught", "hit_tray",
            "landed", "dropped_on_table", "no_landing", "no_release", "backward", "drop")
CODE = {name: i for i, name in enumerate(OUTCOMES)}

CONTACT_CAP = 12                   # MJX: deepest contacts per condim passed to the solver (CPU max 8)
SELF_CONTACT_A = ("shoulder",)
SELF_CONTACT_B = ("lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")
BALL_BIT, SELF_BIT = 4, 2


def push_rows(push_ms):
    """sim/throw_env.push_rows (copied; tests check they agree)."""
    return math.ceil((CONTROL_STEPS + FLIGHT_STEPS) * PHYSICS_PER_CONTROL / push_ms) + 1


# ---------------------------------------------------------------------------------------------
# Host side: constants from the CPU env, and the plant.

def cpu_constants(cup_collision="coarse", start=None, ball_noise=None, mount_rule="contact", schedule=None):
    """Everything this env takes from the CPU env (sim/throw_env.py), as plain arrays: the seated
    states, rests, goal limits, start pose, count mapping and ruler frame. Needs the CPU env (and so
    the repo's data/ and so101/ modules); on Modal, compute it locally and pass the dict."""
    from sim.throw_env import ARM, ThrowEnv
    from sim.throw_frame import ruler_heading
    from sim.throw_model import _mapping
    import sim.throw_model as throw_model

    env = ThrowEnv(seat="cup", randomize=True, cup_collision=cup_collision, start=start)
    mapping = _mapping()
    axis, heading = ruler_heading()
    return {
        "cup_collision": cup_collision,
        "seat_qpos": np.array([s.qpos for s in env.seated]),
        "seat_qvel": np.array([s.qvel for s in env.seated]),
        "seat_warmstart": np.array([s.qacc_warmstart for s in env.seated]),
        "rests": np.array(env.rests),
        "low": env.low.copy(), "high": env.high.copy(),
        "start": np.array([env.start[m] for m in range(1, 7)], float),
        "arm_motors": np.array(ARM),
        "center_counts": np.array(mapping["center_counts"], float),
        "sign": np.array(mapping["sign"], float),
        "offset_rad": np.radians(np.array(mapping["offset_deg"], float)
                                 + np.array(throw_model.CALIBRATION_DELTA_DEG)),
        "gripper_rad": gripper_count_to_rad(OPEN_GOAL_COUNT),
        "ruler_axis": np.asarray(axis, float), "ruler_heading": float(heading),
        "ball_noise": ball_noise, "mount_rule": mount_rule, "schedule": schedule,
    }


def build_plant(cup_collision="coarse"):
    """The CPU env's model and ArmServos setup, with Newton and only the contacts that need force
    (module docstring). Geom friction, condim, priority and solver parameters are unchanged."""
    spec = throw_spec(0.001, cup=True, cup_collision=cup_collision)
    spec.add_numeric(name="max_contact_points", data=[CONTACT_CAP])
    model = spec.compile()
    cpu = spec.compile()               # original collision masks, to know which pairs exist
    ArmServos(model, range(6), P_GAIN)  # actuators, armature, friction rows (as ThrowEnv.reset)
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    ball = model.geom("ball").id
    support = set(_ball_partners(cpu, _bodies(cpu, ("gripper", "moving_jaw_so101_v1", "throw_cup"))))
    shoulder = {g for g in range(cpu.ngeom) if cpu.geom_bodyid[g] in _bodies(cpu, SELF_CONTACT_A)
                and (cpu.geom_contype[g] or cpu.geom_conaffinity[g])}
    b_bodies = _bodies(cpu, SELF_CONTACT_B)
    self_b = {g for g in range(cpu.ngeom) if cpu.geom_bodyid[g] in b_bodies
              and any(_pairs(cpu, g, s) for s in shoulder)}
    for g in range(model.ngeom):
        contype, conaffinity = 0, 0
        if g == ball:
            contype = BALL_BIT
        if g in support:
            conaffinity |= BALL_BIT
        if g in shoulder:
            contype |= SELF_BIT
        if g in self_b:
            conaffinity |= SELF_BIT
        model.geom_contype[g], model.geom_conaffinity[g] = contype, conaffinity
    return model


def _bodies(model, names):
    return {model.body(n).id for n in names}


def _pairs(model, g1, g2):
    """MuJoCo's contype/conaffinity rule (parent-child filtering does not apply here)."""
    return bool((model.geom_contype[g1] & model.geom_conaffinity[g2])
                or (model.geom_contype[g2] & model.geom_conaffinity[g1]))


def _ball_partners(model, bodies):
    ball = model.geom("ball").id
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies and _pairs(model, g, ball)]


SMALL_MESH_TRIANGLES = 256        # meshes up to this size are stacked into one padded array


class _GeomDistance:
    """Exact signed distance from a point to a set of geoms, minus a radius (the ball): closed form
    for box, sphere, capsule, cylinder; convex hull for meshes. Host-built tables, JAX evaluation.

    Layout for the GPU (stage B1b): no scatters or segment reductions. Each kind is computed on its
    own constant arrays and concatenated; small meshes are stacked and padded with copies of their
    own first triangle / plane (a min / max over duplicates is unchanged), big meshes stay alone."""

    def __init__(self, model, geoms):
        self.geoms = np.asarray(geoms, int)
        self.n = len(self.geoms)
        t = model.geom_type[self.geoms]
        self.kind = {}
        order = []
        for name, code in (("box", mujoco.mjtGeom.mjGEOM_BOX), ("sphere", mujoco.mjtGeom.mjGEOM_SPHERE),
                           ("capsule", mujoco.mjtGeom.mjGEOM_CAPSULE),
                           ("cylinder", mujoco.mjtGeom.mjGEOM_CYLINDER)):
            idx = np.flatnonzero(t == code)
            self.kind[name] = (idx, jnp.asarray(model.geom_size[self.geoms[idx]]))
            order.extend(idx)
        mesh_idx = np.flatnonzero(t == mujoco.mjtGeom.mjGEOM_MESH)
        assert len(mesh_idx) + len(order) == self.n, "unsupported geom type"
        hulls = {}
        for i in mesh_idx:
            mesh = model.geom_dataid[self.geoms[i]]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            hulls[i] = ConvexHull(model.mesh_vert[start:start + count].astype(float))
        small = [i for i in mesh_idx if len(hulls[i].simplices) <= SMALL_MESH_TRIANGLES]
        big = [i for i in mesh_idx if len(hulls[i].simplices) > SMALL_MESH_TRIANGLES]
        self.mesh_groups = []      # (geom positions, triangle tables (G, T, ...), planes (G, P, 4))
        for group in [small] + [[i] for i in big]:
            if not group:
                continue
            n_tri = max(len(hulls[i].simplices) for i in group)
            n_plane = max(len(hulls[i].equations) for i in group)
            tri = np.stack([_pad(hulls[i].points[hulls[i].simplices], n_tri) for i in group])
            planes = np.stack([_pad(hulls[i].equations, n_plane) for i in group])
            a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            # Scalar columns (G, T) per component, so that the evaluation fuses into one kernel.
            columns = {"n": [normal[..., k] for k in range(3)],
                       "plane": [planes[..., k] for k in range(4)], "edges": []}
            for start, end in ((a, b), (b, c), (c, a)):
                edge = end - start
                columns["edges"].append(([start[..., k] for k in range(3)], [edge[..., k] for k in range(3)],
                                         1.0 / np.maximum(np.sum(edge ** 2, axis=-1), 1e-30)))
            self.mesh_groups.append((np.array(group), jax.tree.map(jnp.asarray, columns)))
            order.extend(group)
        self.mesh_idx = mesh_idx
        self.unpermute = jnp.asarray(np.argsort(np.array(order)))    # concatenated order -> geoms

    def __call__(self, kin, point, radius):
        """(n,) signed distances from a sphere (point, radius) to each geom; kin = MJX data with
        geom_xpos/geom_xmat at the pose of interest."""
        pos, mat = kin.geom_xpos[self.geoms], kin.geom_xmat[self.geoms]
        local = jnp.einsum("gji,gj->gi", mat, point[None, :] - pos)       # R^T (p - x)
        parts = []
        idx, size = self.kind["box"]
        if len(idx):
            q = jnp.abs(local[idx]) - size
            outside = jnp.linalg.norm(jnp.maximum(q, 0.0), axis=1)
            parts.append(outside + jnp.minimum(jnp.max(q, axis=1), 0.0))
        idx, size = self.kind["sphere"]
        if len(idx):
            parts.append(jnp.linalg.norm(local[idx], axis=1) - size[:, 0])
        idx, size = self.kind["capsule"]
        if len(idx):
            p = local[idx]
            z = jnp.clip(p[:, 2], -size[:, 1], size[:, 1])
            d = jnp.linalg.norm(p - jnp.stack([jnp.zeros_like(z), jnp.zeros_like(z), z], axis=1), axis=1)
            parts.append(d - size[:, 0])
        idx, size = self.kind["cylinder"]
        if len(idx):
            p = local[idx]
            dr = jnp.hypot(p[:, 0], p[:, 1]) - size[:, 0]
            dz = jnp.abs(p[:, 2]) - size[:, 1]
            outside = jnp.hypot(jnp.maximum(dr, 0.0), jnp.maximum(dz, 0.0))
            parts.append(outside + jnp.minimum(jnp.maximum(dr, dz), 0.0))
        for group, tables in self.mesh_groups:
            parts.append(_hull_distance(local[group], tables))
        return jnp.concatenate(parts)[self.unpermute] - radius


def _pad(rows, n):
    """Pad an array to n rows with copies of its first row (min / max unchanged)."""
    return np.concatenate([rows, np.repeat(rows[:1], n - len(rows), axis=0)])


def _hull_distance(local, t):
    """Signed distance from points (G, 3), one per mesh in the group, to each mesh's convex hull.
    Written on scalar (G, T) columns (stage B1b): the same formula as before, fused on the GPU."""
    px, py, pz = (local[:, k:k + 1] for k in range(3))                  # (G, 1)
    # Inside (all planes <= 0): the distance to the boundary is -max plane distance.
    n0, n1, n2, off = t["plane"]
    depth = jnp.max(n0 * px + n1 * py + n2 * pz + off, axis=1)
    # Outside: nearest triangle. Inside the triangle's prism = plane distance, else nearest edge.
    nx, ny, nz = t["n"]
    edge_d2, inside, face = None, None, None
    for k, ((sx, sy, sz), (ex, ey, ez), inv) in enumerate(t["edges"]):
        rx, ry, rz = px - sx, py - sy, pz - sz
        u = jnp.clip((rx * ex + ry * ey + rz * ez) * inv, 0.0, 1.0)
        dx, dy, dz = rx - u * ex, ry - u * ey, rz - u * ez
        d2 = dx * dx + dy * dy + dz * dz
        side = (ey * rz - ez * ry) * nx + (ez * rx - ex * rz) * ny + (ex * ry - ey * rx) * nz
        if k == 0:
            edge_d2, inside = d2, side >= 0
            face = rx * nx + ry * ny + rz * nz                          # relative to the first vertex
        else:
            edge_d2, inside = jnp.minimum(edge_d2, d2), inside & (side >= 0)
    d2 = jnp.where(inside, face * face, edge_d2)
    nearest = jnp.sqrt(jnp.min(d2, axis=1))
    return jnp.where(depth <= 0, depth, nearest)


class Episode(NamedTuple):
    """One episode's random draw: everything ThrowEnv.reset samples (cup mode)."""
    seat: jax.Array             # () int, index into the seated states
    target_x: jax.Array         # () m, ruler frame
    jaw_friction: jax.Array     # () x friction of every gripper geom (jaws, mount, cup)
    joint_friction: jax.Array   # (6,) x servo friction
    bounce: jax.Array           # () bool: damping ratio BOUNCE_DAMPRATIO on gripper + ball geoms
    acceleration: jax.Array     # () x servo acceleration
    ball_bias: jax.Array = None     # env v5: () N along the cup's x axis (None = no ball noise)
    ball_pushes: jax.Array = None   # env v5: (rows, 3) N, cup frame, one row per push_ms ticks


class Book(NamedTuple):
    """The CPU env's per-episode bookkeeping in _physics (plus the outcome and where it happened)."""
    outcome: jax.Array          # () int code (CODE), 0 = running
    outcome_tick: jax.Array     # () int, physics tick of the outcome in the episode (-1 = before physics)
    supported_once: jax.Array
    released: jax.Array
    off_support_ms: jax.Array
    release_pos: jax.Array      # (3,)
    release_vel: jax.Array      # (3,)
    left_seat: jax.Array        # () bool
    left_pos: jax.Array         # (3,)
    left_vel: jax.Array         # (3,)
    left_tick: jax.Array        # () int, tick the ball left its seat (env v4)
    support_tick: jax.Array     # () int, last tick on support before the release (env v4)
    end_pos: jax.Array          # (3,) ball position at the outcome tick (landing for "landed")
    min_mount: jax.Array        # () diagnostics: closest ball-mount distance so far
    in_cup: jax.Array           # () bool: the ball touched the cup on the last tick (env v5 noise)


class State(NamedTuple):
    data: mjx.Data
    servo: servo.ServoState
    episode: Episode
    book: Book
    goal_counts: jax.Array      # (3,) float counts of lift, elbow, wrist
    command: jax.Array          # (6,) rad
    prev_action: jax.Array      # (4,)
    step_count: jax.Array       # () int


class ThrowMJX:
    def __init__(self, impl="jax", constants=None, naconmax=None, njmax=None, cup_collision="coarse",
                 naccdmax=None):
        c = constants if constants is not None else cpu_constants(cup_collision)
        assert c["cup_collision"] == cup_collision
        self.impl = impl
        model = build_plant(cup_collision)
        self.model = model
        self.mx = mjx.put_model(model, impl=impl)
        if impl == "warp":   # overflow flags are still set in data; only Warp's per-tick printf goes
            self.mx = self.mx.replace(opt=self.mx.opt.replace(
                _impl=self.mx.opt._impl.replace(warn_overflow=0)))
            self.data0 = mjx.make_data(model, impl="warp", naconmax=naconmax, njmax=njmax, naccdmax=naccdmax)
        else:
            self.data0 = mjx.make_data(self.mx)
        self.servo_config = servo.make_config(model.opt.timestep)
        self.dt = model.opt.timestep

        # Seats, start, limits.
        self.seat_qpos = jnp.asarray(c["seat_qpos"])
        self.seat_qvel = jnp.asarray(c["seat_qvel"])
        self.seat_warmstart = jnp.asarray(c["seat_warmstart"])
        self.rests = jnp.asarray(c["rests"])
        self.n_seats = len(c["seat_qpos"])
        self.low, self.high = jnp.asarray(c["low"]), jnp.asarray(c["high"])
        self.start_arm = jnp.asarray(c["start"][1:4])
        self.center = jnp.asarray(c["center_counts"])
        self.sign = jnp.asarray(c["sign"])
        self.offset = jnp.asarray(c["offset_rad"])
        held = self._angles_np(c, c["start"])
        self.held = jnp.asarray(held)
        heading = c["ruler_heading"]
        self.ruler_axis = jnp.asarray(c["ruler_axis"])
        self.ruler_axis_np = tuple(float(v) for v in c["ruler_axis"])
        self.ruler_cs = (math.cos(-heading), math.sin(-heading))
        self.ruler_rot = jnp.asarray([[math.cos(-heading), -math.sin(-heading)],
                                      [math.sin(-heading), math.cos(-heading)]])
        self.jnt_low = jnp.asarray(model.jnt_range[:6, 0])
        self.jnt_high = jnp.asarray(model.jnt_range[:6, 1])

        # Ball and bodies.
        self.ball_body = model.body("ball").id
        ball_joint = model.joint("ball").id
        self.ball_q = int(model.jnt_qposadr[ball_joint])
        self.ball_v = int(model.jnt_dofadr[ball_joint])
        self.ball_geom = model.geom("ball").id
        self.gripper_body = model.body("gripper").id
        cpu = throw_spec(0.001, cup=True, cup_collision=cup_collision).compile()  # original masks
        jaw_bodies = _bodies(cpu, ("gripper", "moving_jaw_so101_v1", "throw_cup"))
        gripper_bodies = jaw_bodies | _bodies(cpu, ("camera_mount",))
        not_jaws = {b for b in range(1, cpu.nbody) if b != self.ball_body} - jaw_bodies
        support = _ball_partners(cpu, jaw_bodies)
        arm = _ball_partners(cpu, not_jaws)
        mount_body = cpu.body("camera_mount").id
        mount = [g for g in range(cpu.ngeom) if cpu.geom_bodyid[g] == mount_body]
        geoms = sorted(set(support) | set(arm) | set(mount))
        self.distance = _GeomDistance(model, geoms)
        position = {g: i for i, g in enumerate(geoms)}
        self.support_idx = np.array([position[g] for g in support])
        cup_body = cpu.body("throw_cup").id
        self.cup_idx = np.array([position[g] for g in support if cpu.geom_bodyid[g] == cup_body])
        self.arm_idx = np.array([position[g] for g in arm])
        self.mount_idx = np.array([position[g] for g in mount])
        # The table: any ball-table candidate in the CPU model is the plane at z = 0.
        assert _pairs(cpu, cpu.geom("table").id, self.ball_geom)

        # Randomized geoms (as ThrowEnv.reset): gripper geoms' sliding friction, and their + the
        # ball's damping ratio when bouncy.
        gripper_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in gripper_bodies]
        self.jaw_mask = jnp.zeros(model.ngeom).at[jnp.asarray(gripper_geoms)].set(1.0)
        self.bounce_mask = self.jaw_mask.at[self.ball_geom].set(1.0)
        self.base_friction = jnp.asarray(model.geom_friction)
        self.base_solref = jnp.asarray(model.geom_solref)

        # Gripper clearance points (sim/clearance.py, cup collision pieces excluded, as ThrowSim).
        from sim.clearance import GripperClearance
        cup_geoms = [g for g in range(cpu.ngeom) if cpu.geom_bodyid[g] == cup_body
                     and cpu.geom_contype[g] == 8]
        clearance = GripperClearance(model, exclude_geoms=cup_geoms)
        self.clear_geoms = list(clearance.geoms)
        self.clear_columns = [tuple(jnp.asarray(np.asarray(p)[:, k]) for k in range(3)) for p in clearance.points]
        self.clear_hull_columns = [tuple(jnp.asarray(_hull_points(np.asarray(p))[:, k]) for k in range(3))
                                   for p in clearance.points]
        near = min(config.THROW_F3_TRAY_X[0], getattr(config, "THROW_F3_TRAY_HANDLE_X", config.THROW_F3_TRAY_X[0]))
        self.footprint = (near, config.THROW_F3_TRAY_X[1], config.THROW_F3_TRAY_HALF_WIDTH)

        # Gravity load per arm joint: bodies below each of the six hinges (the ball is not).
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
        self.drag_k = 0.5 * AIR_DENSITY * DRAG_CD * math.pi * BALL_RADIUS ** 2
        self.steps = CONTROL_STEPS
        self.ball_noise = c.get("ball_noise")
        self.mount_rule = c.get("mount_rule", "contact")
        self.schedule = c.get("schedule")   # training-loop schedule (noise level, entropy), or None
        assert self.mount_rule in ("contact", "zone")
        self.ball_mass = float(model.body_mass[self.ball_body])
        self.cup_body = model.body("throw_cup").id

    # ---- counts, frames, geometry ----

    @staticmethod
    def _angles_np(c, counts):
        q = (np.asarray(counts, float) - c["center_counts"]) * COUNTS_TO_RAD * c["sign"] + c["offset_rad"]
        q = (q + np.pi) % (2 * np.pi) - np.pi
        q[5] = c["gripper_rad"]
        return q

    def arm_command(self, goal_counts):
        """(6,) command: start pose with lift/elbow/wrist at the rounded goal counts (ThrowEnv.step)."""
        counts = jnp.round(goal_counts)
        q = (counts - self.center[1:4]) * COUNTS_TO_RAD * self.sign[1:4] + self.offset[1:4]
        q = (q + jnp.pi) % (2 * jnp.pi) - jnp.pi
        return self.held.at[1:4].set(q)

    def to_ruler(self, xy):
        return (xy - self.ruler_axis) @ self.ruler_rot.T + self.ruler_axis

    def gravity_bias(self, kin):
        """qfrc_bias of the six arm dofs at zero velocity (gravity only)."""
        r = kin.xipos[None, :, :] - kin.xanchor[:6, None, :]
        moment = jnp.cross(r, self.gravity)
        torque = jnp.einsum("jbk,jk->jb", moment, kin.xaxis[:6])
        return -jnp.sum(self.weight * torque, axis=1)

    def arm_clear(self, kin):
        """sim/throw_tray.arm_clear: (code or 0, lowest above table, lowest over the tray footprint).
        Written as explicit multiply-adds per geom (stage B1b) so that the transform, the footprint
        test and the minimum fuse into one GPU kernel; the points and the rule are unchanged."""
        near, far, half = self.footprint
        (c, s_), (ax, ay) = self.ruler_cs, self.ruler_axis_np
        lowest, over = jnp.inf, jnp.inf
        for g, (px, py, pz), (hx, hy, hz) in zip(self.clear_geoms, self.clear_columns, self.clear_hull_columns):
            m, t = kin.geom_xmat[g], kin.geom_xpos[g]
            lowest = jnp.minimum(lowest, jnp.min(hx * m[2, 0] + hy * m[2, 1] + hz * m[2, 2] + t[2]))
            x = px * m[0, 0] + py * m[0, 1] + pz * m[0, 2] + t[0] - ax
            y = px * m[1, 0] + py * m[1, 1] + pz * m[1, 2] + t[1] - ay
            z = px * m[2, 0] + py * m[2, 1] + pz * m[2, 2] + t[2]
            rx = c * x - s_ * y + ax
            ry = s_ * x + c * y + ay
            inside = (near < rx) & (rx < far) & (jnp.abs(ry) < half)
            over = jnp.minimum(over, jnp.min(jnp.where(inside, z, jnp.inf)))
        code = jnp.where(lowest < config.MIN_CLEARANCE_M, CODE["clearance"],
                         jnp.where(over < config.THROW_F3_TRAY_RIM_M + config.MIN_CLEARANCE_M,
                                   CODE["tray_clearance"], 0))
        return code, lowest, over

    def rim_clearance(self, ball):
        """sim/throw_tray.rim_clearance for one ball centre (world frame)."""
        x, y = self.to_ruler(ball[:2])
        z = ball[2]
        near, far = config.THROW_F3_TRAY_X
        half, rim = config.THROW_F3_TRAY_HALF_WIDTH, config.THROW_F3_TRAY_RIM_M
        distance_x = jnp.minimum(jnp.abs(x - near), jnp.abs(x - far))
        distance_y = jnp.abs(jnp.abs(y) - half)
        outside_x = jnp.maximum(jnp.maximum(near - x, x - far), 0.0)
        outside_y = jnp.maximum(jnp.abs(y) - half, 0.0)
        horizontal = jnp.minimum(jnp.hypot(distance_x, outside_y), jnp.hypot(distance_y, outside_x))
        walls = jnp.hypot(horizontal, jnp.maximum(z - rim, 0.0)) - BALL_RADIUS
        handle = getattr(config, "THROW_F3_TRAY_HANDLE_X", near)
        if handle >= near:
            return walls
        dx = jnp.maximum(jnp.maximum(handle - x, x - near), 0.0)
        dy = jnp.maximum(jnp.abs(y) - half, 0.0)
        dz = jnp.maximum(z - rim, 0.0)
        return jnp.minimum(walls, jnp.sqrt(dx ** 2 + dy ** 2 + dz ** 2) - BALL_RADIUS)

    def ball_contacts(self, kin, ball):
        """(touch support, touch cup, touch other arm part, touch table, mount distance)."""
        d = self.distance(kin, ball, BALL_RADIUS)
        return (jnp.any(d[self.support_idx] < 0), jnp.any(d[self.cup_idx] < 0),
                jnp.any(d[self.arm_idx] < 0), ball[2] - BALL_RADIUS < 0, jnp.min(d[self.mount_idx]))

    def ball_in_gripper(self, kin):
        g = self.gripper_body
        return kin.xmat[g].T @ (kin.xpos[self.ball_body] - kin.xpos[g])

    # ---- physics ----

    def episode_model(self, episode):
        friction = self.base_friction.at[:, 0].multiply(1.0 + self.jaw_mask * (episode.jaw_friction - 1.0))
        dampratio = jnp.where(episode.bounce & (self.bounce_mask > 0), BOUNCE_DAMPRATIO, self.base_solref[:, 1])
        return self.mx.replace(geom_friction=friction, geom_solref=self.base_solref.at[:, 1].set(dampratio))

    def tick(self, carry, k, first_tick, model, episode, servo_config, command, rest):
        """One physics tick (ThrowSim._step + the checks). k = tick within the control step."""
        data, servo_state, book = carry
        kin = mjx.kinematics(self.mx, data)
        friction = servo.update_pose(servo_config, self.gravity_bias(kin), episode.joint_friction)
        servo_state, torque = servo.torque(servo_config, servo_state, command,
                                           data.qpos[:6], data.qvel[:6], P_GAIN)
        v = data.qvel[self.ball_v:self.ball_v + 3]
        drag = -self.drag_k * jnp.linalg.norm(v) * v
        if episode.ball_pushes is not None:   # env v5 (ThrowEnv._noise_force)
            push = episode.ball_pushes[(first_tick + k) // self.ball_noise["push_ms"]]
            local = jnp.stack([episode.ball_bias, 0.0, 0.0]).astype(push.dtype) + push
            drag = drag + jnp.where(book.in_cup, data.xmat[self.cup_body] @ local, 0.0)
        xfrc = jnp.zeros_like(data.xfrc_applied).at[self.ball_body, :3].set(drag)
        frictionloss = jnp.zeros(self.model.nv, dtype=friction.dtype).at[:6].set(friction)
        data = mjx.step(model.replace(dof_frictionloss=frictionloss),
                        data.replace(ctrl=torque, xfrc_applied=xfrc))
        book = self._bookkeep(book, data, k, first_tick + k, rest)
        return (data, servo_state, book), None

    def _bookkeep(self, book, data, k, tick, rest):
        """ThrowEnv._physics's checks after one step, in its order; frozen once an outcome is set."""
        ball = data.xpos[self.ball_body]
        v = data.qvel[self.ball_v:self.ball_v + 3]
        support, cup, arm, table, mount = self.ball_contacts(data, ball)
        running = book.outcome == 0
        new = jnp.where(arm, CODE["touched_arm"], 0)
        clear = jax.lax.cond(k % CHECK_EVERY == 0, lambda: self.arm_clear(data)[0].astype(jnp.int32),
                             lambda: jnp.zeros((), jnp.int32))
        new = jnp.where(new == 0, clear, new)
        dev = jnp.linalg.norm(self.ball_in_gripper(data) - rest)
        seated = cup & (dev <= SEATED_RADIUS_M)
        in_zone = (~book.released & (dev <= SEATED_RADIUS_M)) if self.mount_rule == "zone" else seated
        margin = jnp.where(in_zone, MOUNT_MARGIN_IN_CUP_M, MOUNT_MARGIN_M)
        new = jnp.where((new == 0) & (mount < margin), CODE["near_mount"], new)
        go = running & (new == 0)          # the CPU returned before the rest of the tick otherwise

        # env v4: back in the seat (before the release) resets the launch state; else the first
        # tick more than SEATED_RADIUS_M from rest sets it.
        active = go & ~book.released
        resettle = active & seated
        leave = active & ~seated & ~book.left_seat & (dev > SEATED_RADIUS_M)
        left_pos = jnp.where(leave, ball, book.left_pos)
        left_vel = jnp.where(leave, v, book.left_vel)
        left_tick = jnp.where(leave, tick, book.left_tick)
        left_seat = (book.left_seat & ~resettle) | leave

        recaught = go & support & book.released
        new = jnp.where(recaught, CODE["recaught"], new)
        hold = go & support & ~book.released
        supported_once = book.supported_once | hold
        off = jnp.where(hold, 0, jnp.where(go & ~support & book.supported_once,
                                           book.off_support_ms + 1, book.off_support_ms))
        release_pos = jnp.where(hold, ball, book.release_pos)
        support_tick = jnp.where(hold, tick, book.support_tick)
        confirm = go & ~support & book.supported_once & ~book.released & (off >= RELEASE_MS)
        g = jnp.array([0.0, 0.0, GRAVITY_Z], dtype=v.dtype)
        release_vel = jnp.where(confirm, v - g * (off * 1e-3), book.release_vel)
        released = book.released | confirm

        go = go & ~recaught
        hit = go & released & (self.rim_clearance(ball) < 0)
        new = jnp.where(hit, CODE["hit_tray"], new)
        land = go & ~hit & table
        new = jnp.where(land, jnp.where(released, CODE["landed"], CODE["dropped_on_table"]), new)

        ended = running & (new != 0)
        book = Book(
            outcome=jnp.where(running, new, book.outcome).astype(jnp.int32),
            outcome_tick=jnp.where(ended, tick, book.outcome_tick).astype(jnp.int32),
            supported_once=jnp.where(running, supported_once, book.supported_once),
            released=jnp.where(running, released, book.released),
            off_support_ms=jnp.where(running, off, book.off_support_ms).astype(jnp.int32),
            release_pos=release_pos, release_vel=release_vel,
            left_seat=left_seat, left_pos=left_pos, left_vel=left_vel,
            left_tick=left_tick.astype(jnp.int32), support_tick=support_tick.astype(jnp.int32),
            end_pos=jnp.where(ended, ball, book.end_pos),
            min_mount=jnp.where(running, jnp.minimum(book.min_mount, mount), book.min_mount),
            in_cup=cup)
        return book

    # ---- reset ----

    def sample_episode(self, key, level=1.0):
        """ThrowEnv.reset's draws (cup, randomize=True): target, seat, acceleration, jaw friction,
        joint friction, bounce."""
        k = jax.random.split(key, 6)
        noise = {}
        if self.ball_noise is not None:   # own keys: the v4 draws above stay the same
            n = jax.random.split(jax.random.fold_in(key, 1000), 3)
            mg = self.ball_mass * 9.81
            tilt = jax.random.uniform(n[0], (), minval=-1.0, maxval=1.0) * self.ball_noise["tilt_deg"]
            push_g = self.ball_noise["push_g"]
            if not np.isscalar(push_g):
                push_g = jax.random.uniform(n[1], (), minval=push_g[0], maxval=push_g[1])
            noise = {"ball_bias": mg * jnp.sin(jnp.radians(tilt)),
                     "ball_pushes": jax.random.normal(n[2], (push_rows(self.ball_noise["push_ms"]), 3)) * (push_g * mg)}
            if self.ball_noise.get("clean_share", 0) > 0:   # v6: own key, the v5 draws stay the same
                noisy = jax.random.uniform(jax.random.fold_in(key, 1001), ()) >= self.ball_noise["clean_share"]
                noise = {k: v * noisy for k, v in noise.items()}
            noise = {k: v * level for k, v in noise.items()}   # curriculum level (1.0 = as drawn)
        return Episode(**noise,
            seat=jax.random.randint(k[0], (), 0, self.n_seats),
            target_x=jax.random.uniform(k[1], (), minval=TARGET_X[0], maxval=TARGET_X[1]),
            jaw_friction=jax.random.uniform(k[2], (), minval=RAND_JAW_FRICTION[0], maxval=RAND_JAW_FRICTION[1]),
            joint_friction=jax.random.uniform(k[3], (6,), minval=RAND_JOINT_FRICTION[0],
                                              maxval=RAND_JOINT_FRICTION[1]),
            bounce=jax.random.uniform(k[4], ()) < RAND_BOUNCE_P,
            acceleration=jax.random.uniform(k[5], (), minval=RAND_ACCELERATION[0], maxval=RAND_ACCELERATION[1]))

    def reset_from(self, episode, noise):
        """ThrowEnv.reset for a given draw and observation noise (rad, 6 values)."""
        data = self.data0.replace(qpos=self.seat_qpos[episode.seat], qvel=self.seat_qvel[episode.seat],
                                  qacc_warmstart=self.seat_warmstart[episode.seat])
        data = mjx.forward(self.episode_model(episode), data)
        z3 = jnp.zeros(3, dtype=self.seat_qpos.dtype)
        book = Book(outcome=jnp.array(0, jnp.int32), outcome_tick=jnp.array(-1, jnp.int32),
                    supported_once=jnp.array(False), released=jnp.array(False),
                    off_support_ms=jnp.array(0, jnp.int32), release_pos=z3, release_vel=z3,
                    left_seat=jnp.array(False), left_pos=z3, left_vel=z3,
                    left_tick=jnp.array(-1, jnp.int32), support_tick=jnp.array(-1, jnp.int32), end_pos=z3,
                    min_mount=jnp.array(jnp.inf, dtype=z3.dtype), in_cup=jnp.array(True))
        state = State(data=data, servo=servo.reset(self.held), episode=episode, book=book,
                      goal_counts=self.start_arm.astype(z3.dtype), command=self.held,
                      prev_action=jnp.zeros(4, dtype=z3.dtype), step_count=jnp.array(0, jnp.int32))
        return state, self.observation(state, noise)

    def reset(self, key, level=1.0):
        k_episode, k_noise = jax.random.split(key)
        return self.reset_from(self.sample_episode(k_episode, level), self.noise(k_noise))

    # ---- step ----

    def noise(self, key):
        return jax.random.normal(key, (6,)) * (OBS_NOISE_COUNTS * COUNTS_TO_RAD)

    def observation(self, state, noise):
        d = state.data
        return jnp.concatenate([
            d.qpos[:6] + noise, d.qvel[1:4] * 0.1, (state.goal_counts - 2048) / 1000,
            jnp.array([1.0, state.step_count / self.steps, (state.episode.target_x - TARGET_CENTRE) / TARGET_HALF]),
            state.prev_action[:3],       # env v4: the last arm action (0 before the first step)
        ]).astype(jnp.float32)

    def step(self, state, action, key):
        return self.step_with_noise(state, action, self.noise(key))

    def step_with_noise(self, state, action, noise):
        """ThrowEnv.step (cup). Returns (state, obs, reward, terminated, truncated, info)."""
        action = jnp.clip(action, -1.0, 1.0)
        control = state.step_count < self.steps
        goal_counts = jnp.where(control, jnp.clip(state.goal_counts + action[:3] * MAX_DELTA_COUNTS,
                                                  self.low, self.high), state.goal_counts)
        command = jnp.where(control, self.arm_command(goal_counts), state.command)
        reward = jnp.where(control, -ACTION_RATE_PENALTY * jnp.mean((action[:3] - state.prev_action[:3]) ** 2), 0.0)
        prev_action = jnp.where(control, action, state.prev_action)
        # The commanded goal pose must clear the table and the tray (before any physics).
        goal_q = jnp.clip(command, self.jnt_low, self.jnt_high)
        goal_kin = mjx.kinematics(self.mx, self.data0.replace(qpos=self.data0.qpos.at[:6].set(goal_q)))
        goal_code = jnp.where(control, self.arm_clear(goal_kin)[0], 0)
        book = state.book
        first_tick = state.step_count * PHYSICS_PER_CONTROL
        goal_fail = (book.outcome == 0) & (goal_code != 0)   # outcome_tick = first_tick - 1: no physics
        book = book._replace(outcome=jnp.where(goal_fail, goal_code, book.outcome).astype(jnp.int32),
                             outcome_tick=jnp.where(goal_fail, first_tick - 1, book.outcome_tick).astype(jnp.int32))
        step_count = state.step_count + 1

        episode = state.episode
        model = self.episode_model(episode)
        servo_config = self.servo_config._replace(
            acceleration=self.servo_config.acceleration * episode.acceleration)
        rest = self.rests[episode.seat]
        (data, servo_state, book), _ = jax.lax.scan(
            lambda carry, k: self.tick(carry, k, first_tick, model, episode, servo_config, command, rest),
            (state.data, state.servo, book), jnp.arange(PHYSICS_PER_CONTROL))
        timeout = (book.outcome == 0) & (step_count >= self.steps + FLIGHT_STEPS)
        book = book._replace(outcome=jnp.where(timeout, CODE["no_landing"], book.outcome).astype(jnp.int32))

        reward, outcome, extra = self.terminal(book, episode, reward)
        terminated = outcome != 0
        state = State(data=data, servo=servo_state, episode=episode, book=book,
                      goal_counts=goal_counts, command=command, prev_action=prev_action,
                      step_count=step_count)
        info = {"outcome": outcome, **extra}
        return state, self.observation(state, noise), reward, terminated, jnp.array(False), info

    def terminal(self, book, episode, reward):
        """The end-of-episode scoring of ThrowEnv.step: (reward, final outcome code, numbers)."""
        landed = book.outcome == CODE["landed"]
        # env v4: the seat-leaving state counts only if the ball separated within LEFT_SEAT_MAX_MS.
        launch_ok = book.left_seat & book.supported_once & (book.support_tick - book.left_tick <= LEFT_SEAT_MAX_MS)
        launch_pos = jnp.where(launch_ok, book.left_pos, book.release_pos)
        v = jnp.where(launch_ok, book.left_vel, book.release_vel)
        landing = self.to_ruler(book.end_pos[:2])
        release = self.to_ruler(launch_pos[:2])
        distance = jnp.linalg.norm(landing - jnp.array([episode.target_x, 0.0]))
        v_forward = (self.ruler_rot @ v[:2])[0]
        angle = jnp.degrees(jnp.arctan2(v[2], jnp.hypot(v[0], v[1])))
        flight = jnp.linalg.norm(landing - release)
        no_release = landed & ~book.released
        backward = landed & ~no_release & ((v_forward <= 0) | (landing[0] <= release[0]))
        drop = landed & ~no_release & ~backward & ((angle < MIN_RELEASE_ANGLE_DEG) | (flight < MIN_FLIGHT_M))
        throw = landed & ~no_release & ~backward & ~drop
        outcome = jnp.where(no_release, CODE["no_release"], jnp.where(backward, CODE["backward"],
                            jnp.where(drop, CODE["drop"], book.outcome)))
        shaping = 0.15 * jnp.clip(angle / MIN_RELEASE_ANGLE_DEG, 0.0, 1.0) * (1 + jnp.minimum(flight / MIN_FLIGHT_M, 1.0))
        hit = 2.0 * jnp.exp(-distance / 0.03) + 0.5 * jnp.maximum(0.0, 1.0 - distance / 0.15)
        # hit_tray: launch shaping from the seat-leaving state if set, else the release (v4).
        tv = jnp.where(book.left_seat, book.left_vel, book.release_vel)
        t_angle = jnp.degrees(jnp.arctan2(tv[2], jnp.hypot(tv[0], tv[1])))
        launch_shaping = jnp.where((self.ruler_rot @ tv[:2])[0] > 0,
                                   0.1 * jnp.clip(t_angle / MIN_RELEASE_ANGLE_DEG, 0.0, 1.0), 0.0)
        tray = book.outcome == CODE["hit_tray"]
        terminal_reward = jnp.where(throw, hit, jnp.where(drop, DROP_REWARD + shaping,
                                    jnp.where(tray, HIT_TRAY_REWARD + launch_shaping, FAILURE_REWARD)))
        reward = jnp.where(book.outcome != 0, reward + terminal_reward, reward)
        return reward, outcome, {"landing": landing, "distance": distance, "release_angle_deg": angle,
                                 "flight_m": flight, "release_velocity": v, "outcome_tick": book.outcome_tick,
                                 "min_mount_m": book.min_mount}


def _hull_points(points):
    if len(points) <= 8:
        return points
    return points[ConvexHull(points).vertices]
