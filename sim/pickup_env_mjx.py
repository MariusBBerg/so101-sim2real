"""Step 5b: the pickup teacher env on MJX / MuJoCo Warp (plans/step5_pickup.md). One env per call; vmap for a batch.

Task: the arm starts at a safe pose above the table (the real torque-held probe pose P2, + jitter), a loose 40 mm ball
lies on the table somewhere in the pickup zone. Scoop it into the cup and lift it: SUCCESS = the ball sits in the cup,
>= SUCCESS_HEIGHT_M above the table, the cup tilted < SUCCESS_TILT_DEG, for SUCCESS_STEPS control steps in a row.
The move from there to the throw's start (v7_start) is NOT part of this env (scripted later, after the real handoff
check, 5a.5).

Plant: sim/pickup_model.py (coarse cup + table proxies + jaw/lip pairs, the real wrist camera), servo v2 on all six
joints (sim/servo_v2_jax.py, P 32) with a torque clip (the real torque-limit register; servo v2 itself never
saturates), 1 ms physics, 30 Hz control (33 ticks), Newton solver.

Observation (47 since run 4; see observation()), first 32 (float32): encoder angles (6, with noise; the hidden lift offset is NOT in them), joint speeds x 0.1
(6), goal counts (count - 2048) / 1000 (6), the ball's position as a table camera would report it (3: ruler frame x, y
relative to the pan axis, z; with a per-episode bias and per-step noise), the ball's velocity (ruler frame, noisy)
x 0.5 (3), the last action (6), [1, t / T].
Action (6): goal deltas in [-1, 1] x config.PICKUP_MAX_DELTA_COUNTS, clipped to sim/pickup_safety.count_ranges()
(the gripper never below config.PICKUP_GRIPPER_FLOOR).

Safety rule in the loop: every commanded goal pose must pass the real screen's pickup rule (sim/pickup_safety.py:
forbidden parts >= PICKUP_FORBIDDEN_MIN_M above the table, or above the lowest jaw / cup point when that is below it,
at nominal and with the lift PICKUP_SAG_LIFT_DEG lower; jaws / cup at most PICKUP_CONTACT_MIN_M into the table at
nominal). A goal that fails is REFUSED: the arm keeps its previous goal (the start is safe, so every goal held is
safe) and the step costs REFUSED_PENALTY. The real script does the same (hold the last safe goal). Ending the episode
instead made random exploration end within ~16 steps (CPU smoke, 2026-11-21): the scoop lives near that boundary.

Randomized per episode (DOMAIN): ball start (zone), start pose jitter, ball-table sliding and rolling friction, jaw
friction (all gripper / cup / mount geoms), joint friction, servo acceleration, the torque clip, a hidden lift offset
(the plant's lift sits LIFT_OFFSET_DEG lower than the encoder says: 5a.1's z sag), the ball observation's bias.

Reward per control step (all x REWARD_SCALE): progress PROGRESS_GAIN x (previous - current d) (d = ball to the cup
seat point, clipped at 0.25 m; potential-based, so hovering pays 0), lift 1.0 x carried x clip(height / 0.08) (carried =
in_cup or near: within NEAR_SEAT_M of the seat and off the table, the real pinch phase; the rate is a ladder since
run 5: carried 0.3, in the cup and level 0.6 rising to 1.0 as the jaw opens 2600 -> 2900 (run 6)), a one-time
MILESTONE_BONUS
the first time the ball is carried > 3 cm (not on seated starts), stall -STALL_PENALTY x the share of saturated torque ticks,
action rate -0.005, a refused goal -REFUSED_PENALTY. in_cup needs the cup's opening not facing down (tilt < 105 deg).
Second revision (after run pickup_20261121_162531 hovered for 4.3M steps, never in the cup): potential-based progress
instead of a per-step approach reward, no flat in_cup reward, and a start-state curriculum (start_pools()).
Success also needs the jaw goal open (>= 2900, the handoff). A new command takes effect DELAY_TICKS into the step.
Revised after Neon's review 2026-11-21 (upside-down cup counted as in_cup; refusal and knock-away penalties drove a
"keep away" optimum in the first GPU benchmark; value-target scale; ball velocity frame; latency). Terminal: success +SUCCESS_BONUS + the remaining steps x
MAX_STEP_REWARD (so finishing early never loses reward); failure FAILURE_REWARD.

Usage:
    env = PickupMJX(impl="jax")
    state, obs = env.reset(key)
    state, obs, reward, terminated, truncated, info = env.step(state, action, key)
"""

import functools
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
from sim.pickup_model import FORBIDDEN_ON_TABLE, ball_rest_in_cup, pickup_spec, set_pickup_contacts, widen_to_calibration
from sim.pickup_safety import ALLOWED_ON_TABLE, count_ranges, torque_limit_nm
from sim.servo_v2 import ArmServos
from sim.throw_cup import CUP_BODY, CUP_VISUAL
from sim.throw_frame import ruler_heading
from sim.throw_model import BALL_RADIUS, CALIBRATION_DELTA_DEG, _mapping, counts_to_angles, gripper_count_to_rad

CONTROL_HZ = 30
PHYSICS_PER_CONTROL = 33
CONTROL_STEPS = 150                      # 5 s (6 s before Neon's review: hovering episodes burn rollout)
P_GAIN = 32
CONTACT_CAP = 12
START_POSE = (1381, 1994, 2982, 1261, 2048, 3200)   # the real torque-held probe pose P2 (screened, 5a.1)
START_JITTER = (100, 60, 60, 60, 150, 0)            # +- counts, uniform
ZONE_X_CM = (10.0, 25.0)                 # ball centre, cm from the base edge along its line through the pan axis
                                         # (claw balls lie 6.7-26.8 cm, p10-p90; clear of the 30-37 cm throw band)
ZONE_ANGLE_DEG = 35.0                    # +- about the pan axis
BALL_SLIDE = (0.3, 1.0)                  # ball-table sliding friction
BALL_ROLL = (2e-5, 3e-4)                 # ball-table rolling friction (m)
JAW_FRICTION = (0.6, 1.5)                # x friction of every gripper / cup / mount geom
JOINT_FRICTION = config.REACH_RAND_FRICTION
ACCELERATION = (0.95, 1.05)
TORQUE_SCALE = (0.7, 1.3)                # x the torque clip (the stall torque is a datasheet value)
LIFT_OFFSET_DEG = (-1.0, 4.5)            # hidden: + = the plant's lift lower than the encoder (5a.1: +1..+3.7)
OBS_NOISE_COUNTS = config.REACH_RAND_OBS_NOISE_COUNTS
BALL_BIAS_M = 0.004                      # per-episode ball observation bias (sd, x and y)
BALL_NOISE_M = 0.002                     # per-step ball observation noise (sd, x y z)
BALL_VEL_NOISE = 0.05                    # per-step ball velocity observation noise (sd, m/s)
DELAY_TICKS = (5, 25)                    # a new command takes effect this many 1 ms ticks into the step (real: ~17 ms)
SUCCESS_HEIGHT_M = 0.06
SUCCESS_TILT_DEG = 20.0
SUCCESS_STEPS = 10
SUCCESS_GRIPPER_MIN = config.THROW_RL_GRIPPER_MIN   # success needs the jaw goal open (the handoff), not a pinch
IN_CUP_RADIAL_M = 0.012                  # ball centre within this of the seat point's axis line ...
IN_CUP_BELOW_M, IN_CUP_ABOVE_M = 0.008, 0.006   # ... and this far below / above the seat point (cup frame)
IN_CUP_MAX_TILT_DEG = 105.0              # ... with the cup's opening not facing down (an upside-down cup over the ball is
                                         # not in; 60 before the curriculum: a sideways pinch may roll upright later)
KNOCKED_AWAY_M = 0.15                    # the ball moved this far from its start, neither in nor near the cup: failure
NEAR_SEAT_M = 0.04                       # "near": the ball within this of the seat point and off the table (pinched
NEAR_MIN_HEIGHT_M = 0.005                # against the rim while lifted / curled, before the jaw opens): lift shaping
                                         # and knock-away protection apply; success still needs in_cup
MILESTONE_HEIGHT_M = 0.03                # once per episode (not seated starts): the ball carried this high, near / in
MILESTONE_BONUS = 2.0
LEVEL_SHARE = 0.6                        # run 5: in the cup and level, jaw still closed
JAW_RAMP_FROM = 2600                     # run 6: the level rate rises linearly from here to the open jaw (2900)
NEAR_SHARE = 0.3                         # the lift reward while only "near" (pinched), x the in-cup rate: holding the
                                         # pinch forever must not pay like the seat (fresh-eyes audit)
SUCCESS_BONUS = 10.0
MAX_STEP_REWARD = 1.0                    # the lift reward's maximum (the success bonus pays the remaining steps at this)
PROGRESS_GAIN = 5.0                      # x (previous - current) distance to the seat point, m (potential-based: hovering pays 0)
PROGRESS_CLIP_M = 0.25                   # distances beyond this count as this
FAILURE_REWARD = -0.5                    # knocked away (was -2 with a displacement penalty: the policy learned to keep away)
ACTION_RATE_PENALTY = 0.005
REFUSED_PENALTY = 0.05                   # was 0.5 > the approach reward: exploration near the table was punished
STALL_PENALTY = 0.5
REWARD_SCALE = 0.1                       # all rewards x this (the success bonus reaches ~280 unscaled)
OUTCOMES = ("", "success", "knocked_away", "timeout")
CODE = {name: i for i, name in enumerate(OUTCOMES)}


# Start-state curriculum. Easy starts from host-built pools:
# "scoop" = the CLAW pre-grasp of the real teleop pickups (2026-11-21, data/throw_teleop/20261121_17*.json; replayed in
#   experiments/pickup/teleop_replay.py): cup tilted CLAW_TILT_DEG (opening facing outward), cup 2.8-4 cm above the
#   table, jaw half-open (CLAW_GRIPPER), passes the real pickup screen; the ball 1.5-2.6 cm in front of the opening
#   along the cup's axis with the moving-jaw tip low and just beyond it (overlap-free). Matched to teleop sample 2's
#   pre-grasp (ball 1.9 cm ahead, jaw tip 5.4 cm out at 2.3 cm height); a first pool with the ball 2.5-4.5 cm ahead
#   gave 0 / 40 scripted pickups. The real pickup: close the jaw (pinches the ball against the rim), lift and curl
#   upright, open the jaw (the ball drops into the seat).
#   (Run 2's pool, lip <= 3 cm with the cup <= 45 deg and the ball in any direction, had the fixed-jaw tip at 1.9-2.6 cm,
#   above the ball's centre: 0 / 88 scripted scoops worked.)
# "seated" = cup tilt <= 20 deg, lip <= 6 cm, the ball at the seat point.
# The easy share falls linearly from EASY_SHARE[0] to EASY_SHARE[1] over curriculum_steps (reset's level 0 -> 1).
EASY_SHARE = (1.0, 1.0)                  # run 8: no full starts (the teacher always hands over after the IK
                                         # approach); run 7: 0.7 -> 0.15; runs 2-6: 0.6 -> 0.2
# Run 4: of the easy starts, claw / pinched / seated. "pinched" = states from experiments/pickup/pinched_pool.py (the
# ball pinched against the rim and carried > 1.5 cm by a scripted claw): a reverse-curriculum step between the claw
# pre-grasp and the seated start. Run 3 (claw / seated 0.7 / 0.3, no pinched) solved seated starts (~100 %) but never a
# claw start in 13.6M steps; seated was all of its positive reward, so its share is now small.
# "approach" (kind 4, prepared during run 6, off until enabled): the arm a fraction APPROACH_FRAC of the straight
# joint path from the full start toward a claw pre-grasp, the ball where that claw pose expects it. Bridges the full start
# (run 6: no first lift from it) to the claw starts (run 6: success 0.15 at 25.6M steps).
# Run 8: "approached" (kind 5) = real post-approach states (experiments/pickup/approached_pool.py: the teacher's scripted
# approach in the randomized sim, stored at the handoff with its sag, ball bias and ball start); claw / pinched starts
# no longer cancel the hidden lift offset (CANCEL_SAG): the policy had never trained on a sagged pre-grasp, and the
# teacher eval lost most far / sagged episodes (38 % overall, 10-20 % at 15-25 cm, 20 % at 3-4.6 deg sag).
APPROACHED_OF_EASY = 0.7
CANCEL_SAG = False
APPROACH_OF_EASY = 0.0                   # run 7: approach 0.7 / claw 0.2 / pinched 0.1 (run 6 solved claw 0.8, pinched
APPROACH_FRAC = (0.05, 0.95)             # 0.96: small retention shares); the fraction spans the full start to the claw
CLAW_OF_EASY, PINCHED_OF_EASY, SEATED_OF_EASY = 0.15, 0.15, 0.0   # run 8 (run 7: 0.2, 0.1, 0)   # run 4: seated dropped (fresh-eyes audit: its
                                                                 # short +15 episodes dominated advantage scale)
POOL_GRID_STEP = 32
POOL_ROLLS = (1948, 2048, 2148)
POOL_PAN_COUNTS = 350                    # easy starts: pan = straight +- this (~31 deg)
POOL_LIFT_EDGE = 55                      # pool lifts this far inside the range: the encoder shift for the hidden lift
                                         # offset (<= 4.5 deg = 51 counts) is never clipped (fresh-eyes audit)
CLAW_TILT_DEG = (70.0, 95.0)
CLAW_CUP_Z_M = (0.028, 0.040)            # cup body origin height (teleop sample 2: 3.3-3.5 cm)
CLAW_GRIPPER = 2600                      # pre-grasp jaw (teleop: 2586-2957, closing to ~2320-2390)
CLAW_BALL_M = (0.015, 0.026)             # ball centre ahead of the cup opening along the cup axis (teleop sample 2: 1.9)
CLAW_TIP_Z_M = 0.028                     # the moving-jaw tip at most this high (teleop sample 2: 2.3 cm) ...
CLAW_TIP_BEYOND_M = (0.003, 0.025)       # ... and this far beyond the ball's far side (closing pulls the ball in)
CLAW_BALL_SIDE_M = 0.005                 # +- sideways


@functools.cache
def start_pools():
    """Host-built easy-start pools: {"scoop": (poses (n, 6), ball offsets (n, 2) in the radial frame),
    "seated": poses (m, 6)}. Radial frame: x from the pan axis through the cup opening centre, y to its left."""
    from sim.pickup_safety import _screen, screen_pose
    model, data, *_ , ranges = _screen()
    cup = model.body(CUP_BODY).id
    g = model.geom(CUP_VISUAL).id
    mesh = model.geom_dataid[g]
    verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    in_body = verts @ _quat_rot(model.geom_quat[g]).T + model.geom_pos[g]
    opening_m = float(in_body[:, 2].max())                  # cup body frame, m: the lip's top
    lip = in_body[in_body[:, 2] >= opening_m - 0.001]
    axis_xy = np.asarray(ruler_heading()[0], float)
    ball_q = model.jnt_qposadr[model.joint("ball").id]
    ball_geom, table = model.geom("ball").id, model.geom("table").id
    scoop, offsets, seated = [], [], []
    rng = np.random.default_rng(0)
    for roll in POOL_ROLLS:
        for c2 in range(ranges[2][0] + POOL_LIFT_EDGE, ranges[2][1] - POOL_LIFT_EDGE, POOL_GRID_STEP):
            for c3 in range(ranges[3][0], ranges[3][1], POOL_GRID_STEP):
                for c4 in range(ranges[4][0], ranges[4][1], POOL_GRID_STEP):
                    pose = {1: config.THROW_STRAIGHT_PAN_COUNT, 2: c2, 3: c3, 4: c4, 5: roll, 6: CLAW_GRIPPER}
                    data.qpos[:6] = counts_to_angles(pose, calibrated=True)
                    data.qpos[ball_q:ball_q + 3] = [0, 0, -1]
                    mujoco.mj_kinematics(model, data)
                    r, o = data.xmat[cup].reshape(3, 3), data.xpos[cup]
                    if o[2] > 0.1:
                        continue
                    tilt = math.degrees(math.acos(min(1.0, max(-1.0, r[2, 2]))))
                    opening = o + r @ np.array([0, 0, opening_m])
                    radial = opening[:2] - axis_xy
                    heading = math.atan2(radial[1], radial[0])
                    axis_h = r[:2, 2]
                    outward = np.dot(axis_h, radial / np.linalg.norm(radial)) / max(np.linalg.norm(axis_h), 1e-9)
                    claw = (CLAW_TILT_DEG[0] <= tilt <= CLAW_TILT_DEG[1] and CLAW_CUP_Z_M[0] <= o[2] <= CLAW_CUP_Z_M[1]
                            and outward > 0.9)
                    lip_z = (lip @ r.T + o)[:, 2].min()
                    level = lip_z <= 0.06 and tilt <= 20
                    if not (claw or level):
                        continue
                    pose[6] = CLAW_GRIPPER if claw else config.PICKUP_GRIPPER_MAX
                    problems, low = screen_pose(pose, "pickup")
                    if problems or low["allowed_m"] < 0.002:
                        continue
                    row = [pose[m] for m in range(1, 7)]
                    if level:
                        seated.append(row)
                        continue
                    data.qpos[:6] = counts_to_angles(pose, calibrated=True)
                    mujoco.mj_kinematics(model, data)
                    c, s = math.cos(heading), math.sin(heading)
                    unit = axis_h / np.linalg.norm(axis_h)
                    side = np.array([-unit[1], unit[0]])
                    ahead = rng.uniform(*CLAW_BALL_M)
                    tip = data.geom_xpos[model.geom("moving_jaw_sph_tip1").id]
                    beyond = np.dot(tip[:2] - opening[:2], unit) - ahead - BALL_RADIUS
                    if tip[2] > CLAW_TIP_Z_M or not CLAW_TIP_BEYOND_M[0] <= beyond <= CLAW_TIP_BEYOND_M[1]:
                        continue
                    world = opening[:2] + unit * ahead + side * rng.uniform(-CLAW_BALL_SIDE_M, CLAW_BALL_SIDE_M)
                    data.qpos[ball_q:ball_q + 3] = [*world, BALL_RADIUS + 5e-4]
                    data.qpos[ball_q + 3:ball_q + 7] = [1, 0, 0, 0]
                    mujoco.mj_forward(model, data)
                    hit = any(ball_geom in (con.geom1, con.geom2) and table not in (con.geom1, con.geom2)
                              and con.dist < 0.002 for con in data.contact[:data.ncon])
                    if hit:
                        continue
                    rel = world - opening[:2]
                    scoop.append(row)
                    offsets.append([c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1]])   # world -> radial frame
    return {"scoop": (np.array(scoop, float), np.array(offsets, float)), "seated": np.array(seated, float)}


class Episode(NamedTuple):
    ball_xy: jax.Array          # (2,) world
    start: jax.Array            # (6,) counts
    ball_slide: jax.Array
    ball_roll: jax.Array
    jaw_friction: jax.Array
    joint_friction: jax.Array   # (6,)
    acceleration: jax.Array
    torque_scale: jax.Array
    lift_offset: jax.Array      # rad
    ball_bias: jax.Array        # (2,) m
    delay_ticks: jax.Array      # () int
    kind: jax.Array             # () int: 0 full start, 1 claw pool, 2 seated pool, 3 pinched pool, 4 approach, 5 approached
    target: jax.Array           # (6,) counts: the claw pose the ball is placed for (kinds 1 and 4)
    pool_index: jax.Array       # () int


class State(NamedTuple):
    data: mjx.Data
    servo: servo.ServoState
    episode: Episode
    goal_counts: jax.Array      # (6,) float
    prev_action: jax.Array      # (6,)
    command: jax.Array          # (6,) rad, the command in force before this step's arrives
    step_count: jax.Array
    held_steps: jax.Array       # consecutive steps meeting the success condition
    outcome: jax.Array
    seat_distance: jax.Array    # () m, last step's ball-to-seat distance (progress reward)
    milestone_paid: jax.Array   # () bool


def _quat_rot(quat):
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, float))
    return rot.reshape(3, 3)


def _hull(points):
    return points if len(points) <= 8 else points[ConvexHull(points).vertices]


class PickupMJX:
    def __init__(self, impl="jax", naconmax=None, njmax=None, naccdmax=None):
        spec = pickup_spec(0.001)
        spec.add_numeric(name="max_contact_points", data=[CONTACT_CAP])
        model = widen_to_calibration(set_pickup_contacts(spec.compile()))
        ArmServos(model, range(6), P_GAIN)     # torque actuators, armature, friction rows (as the throw env)
        model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        table = model.geom("table").id
        model.geom_friction[table] = [0.05, 0.0001, 1e-6]   # MuJoCo takes the max: the ball's randomized row wins
        self.model = model
        self.impl = impl
        self.mx = mjx.put_model(model, impl=impl)
        if impl == "warp":
            self.mx = self.mx.replace(opt=self.mx.opt.replace(_impl=self.mx.opt._impl.replace(warn_overflow=0)))
            self.data0 = mjx.make_data(model, impl="warp", naconmax=naconmax, njmax=njmax, naccdmax=naccdmax)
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
        self.grip_a, self.grip_b = float(g0), float(g1 - g0)          # q6 = a + b * count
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
        self.to_ruler_rot = jnp.asarray([[c, -s], [s, c]])            # world -> ruler: (xy - axis) @ rot.T + axis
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
                if model.geom_bodyid[g] not in bodies or not geom_ok(g):
                    continue
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[g]
                    p = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                else:
                    centre, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
                    p = centre + half * np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
                out.append((g, jnp.asarray(_hull(np.asarray(p, float)))))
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
        self.steps = CONTROL_STEPS
        pools = start_pools()
        self.scoop_poses = jnp.asarray(pools["scoop"][0], dtype=jnp.float32)
        self.scoop_offsets = jnp.asarray(pools["scoop"][1], dtype=jnp.float32)
        self.seated_poses = jnp.asarray(pools["seated"], dtype=jnp.float32)
        self.load_pinched()
        self.load_approached()
        self.opening = float(np.max(model.mesh_vert[model.mesh_vertadr[model.geom_dataid[cup_visual]]:
                                                    model.mesh_vertadr[model.geom_dataid[cup_visual]]
                                                    + model.mesh_vertnum[model.geom_dataid[cup_visual]]] @ _quat_rot(
                                                        model.geom_quat[cup_visual]).T[:, 2]
                                     + model.geom_pos[cup_visual][2]))

    def load_approached(self):
        """The approached pool (config.PICKUP_APPROACHED_POOL); without the file, approached draws fall back to claw."""
        path = config.PICKUP_APPROACHED_POOL
        nq, nv = self.model.nq, self.model.nv
        if path.exists():
            pool = np.load(path)
            arrays = [pool[k] for k in ("qpos", "qvel", "goal", "lift_offset", "ball_bias", "ball_start")]
        else:
            arrays = [np.zeros((0, nq)), np.zeros((0, nv)), np.zeros((0, 6)), np.zeros(0), np.zeros((0, 2)), np.zeros((0, 2))]
        self.has_approached = len(arrays[0]) > 0
        pad = lambda a: a if len(a) else np.zeros((1,) + a.shape[1:])
        qpos, qvel, goal, lift, bias, ball0 = (pad(a) for a in arrays)
        self.approached_qpos, self.approached_qvel = jnp.asarray(qpos), jnp.asarray(qvel)
        self.approached_goal = jnp.asarray(goal, dtype=jnp.float32)
        self.approached_lift, self.approached_bias = jnp.asarray(lift), jnp.asarray(bias)
        self.approached_ball0 = jnp.asarray(ball0)

    def load_pinched(self):
        """The pinched pool (config.PICKUP_PINCHED_POOL); without the file, pinched draws fall back to claw starts."""
        path = config.PICKUP_PINCHED_POOL
        if path.exists():
            pool = np.load(path)
            qpos, qvel, goal = pool["qpos"], pool["qvel"], pool["goal"]
        else:
            qpos, qvel, goal = np.zeros((0, self.model.nq)), np.zeros((0, self.model.nv)), np.zeros((0, 6))
        self.has_pinched = len(qpos) > 0
        pad = lambda a, width: a if len(a) else np.zeros((1, width))
        self.pinched_qpos = jnp.asarray(pad(qpos, self.model.nq))
        self.pinched_qvel = jnp.asarray(pad(qvel, self.model.nv))
        self.pinched_goal = jnp.asarray(pad(goal, 6), dtype=jnp.float32)

    # ---- mapping and geometry ----

    def counts_to_q(self, counts, lift_offset):
        """(6,) counts -> plant angles: calibrated mapping (1-5), gripper mapping, + the hidden lift offset."""
        q = (counts[:5] - self.center[:5]) * COUNTS_TO_RAD * self.sign[:5] + self.offset[:5]
        q = (q + jnp.pi) % (2 * jnp.pi) - jnp.pi
        q = jnp.concatenate([q, (self.grip_a + self.grip_b * counts[5])[None]])
        return q.at[1].add(lift_offset)

    def to_ruler(self, xy):
        return (xy - self.axis) @ self.to_ruler_rot.T + self.axis

    def from_ruler(self, xy):
        return (xy - self.axis) @ self.to_ruler_rot + self.axis

    @staticmethod
    def _lowest(kin, pts):
        return jnp.min(jnp.stack([jnp.min(p @ kin.geom_xmat[g][2] + kin.geom_xpos[g][2]) for g, p in pts]))

    def goal_unsafe(self, goal_counts):
        """The real screen's pickup rule on a commanded goal (nominal and with PICKUP_SAG_LIFT_DEG)."""
        q = self.counts_to_q(goal_counts, 0.0)
        bad = jnp.array(False)
        for sag, check_press in ((0.0, True), (math.radians(config.PICKUP_SAG_LIFT_DEG), False)):
            qs = jnp.clip(q.at[1].add(sag), self.jnt_low, self.jnt_high)       # sag first, then clip (as the screen)
            kin = mjx.kinematics(self.mx, self.data0.replace(qpos=self.data0.qpos.at[:6].set(qs)))
            forbidden, allowed = self._lowest(kin, self.forbidden_pts), self._lowest(kin, self.allowed_pts)
            bad = bad | (forbidden - jnp.minimum(allowed, 0.0) < config.PICKUP_FORBIDDEN_MIN_M)
            if check_press:
                bad = bad | (allowed < config.PICKUP_CONTACT_MIN_M)
        return bad

    def gravity_bias(self, kin):
        r = kin.xipos[None, :, :] - kin.xanchor[:6, None, :]
        moment = jnp.cross(r, self.gravity)
        torque = jnp.einsum("jbk,jk->jb", moment, kin.xaxis[:6])
        return -jnp.sum(self.weight * torque, axis=1)

    def ball_in_cup(self, data):
        """(in_cup, distance to the seat point, cup tilt rad) at the current state."""
        rot = data.xmat[self.cup_body].reshape(3, 3) if data.xmat.ndim == 2 else data.xmat[self.cup_body]
        local = rot.T @ (data.xpos[self.ball_body] - data.xpos[self.cup_body])
        rel = local - self.rest
        radial = jnp.hypot(rel[0], rel[1])
        tilt = jnp.arccos(jnp.clip(rot[2, 2], -1.0, 1.0))
        in_cup = ((radial < IN_CUP_RADIAL_M) & (rel[2] > -IN_CUP_BELOW_M) & (rel[2] < IN_CUP_ABOVE_M)
                  & (tilt < math.radians(IN_CUP_MAX_TILT_DEG)))
        return in_cup, jnp.linalg.norm(rel), tilt

    # ---- reset ----

    def sample_episode(self, key, level=1.0):
        """level 0..1: curriculum progress (the easy-start share falls from EASY_SHARE[0] to EASY_SHARE[1])."""
        k = jax.random.split(key, 18)
        x_edge = jax.random.uniform(k[0], (), minval=ZONE_X_CM[0], maxval=ZONE_X_CM[1]) / 100
        angle = jnp.radians(jax.random.uniform(k[1], (), minval=-ZONE_ANGLE_DEG, maxval=ZONE_ANGLE_DEG))
        r = x_edge + self.edge_x - self.axis[0]
        ruler_xy = self.axis + r * jnp.stack([jnp.cos(angle), jnp.sin(angle)])
        jitter = jax.random.uniform(k[2], (6,), minval=-1.0, maxval=1.0) * jnp.asarray(START_JITTER, float)
        u = lambda key, lo_hi, shape=(): jax.random.uniform(key, shape, minval=lo_hi[0], maxval=lo_hi[1])
        lift_offset = jnp.radians(u(k[9], LIFT_OFFSET_DEG))

        easy_share = EASY_SHARE[0] + (EASY_SHARE[1] - EASY_SHARE[0]) * jnp.clip(level, 0.0, 1.0)
        draw = jax.random.uniform(k[12], ())
        pinched = PINCHED_OF_EASY if self.has_pinched else 0.0
        approached = APPROACHED_OF_EASY if self.has_approached else 0.0
        b1 = SEATED_OF_EASY
        b2 = b1 + pinched
        b3 = b2 + APPROACH_OF_EASY
        b4 = b3 + approached
        kind = jnp.where(draw < easy_share * b1, 2, jnp.where(draw < easy_share * b2, 3, jnp.where(
            draw < easy_share * b3, 4, jnp.where(draw < easy_share * b4, 5, jnp.where(draw < easy_share, 1, 0)))))
        approached_i = jax.random.randint(k[16], (), 0, self.approached_goal.shape[0])
        scoop_i = jax.random.randint(k[13], (), 0, self.scoop_poses.shape[0])
        seated_i = jax.random.randint(k[13], (), 0, self.seated_poses.shape[0])
        pinched_i = jax.random.randint(k[13], (), 0, self.pinched_goal.shape[0])
        pool_pose = jnp.where((kind == 1) | (kind == 4), self.scoop_poses[scoop_i], self.seated_poses[seated_i])
        pool_pose = jnp.where(kind == 3, self.pinched_goal[pinched_i], pool_pose)
        pan = jax.random.uniform(k[14], (), minval=-POOL_PAN_COUNTS, maxval=POOL_PAN_COUNTS)
        # The physical pose = the screened pool pose: the encoder's lift count is shifted by the hidden offset.
        lift_shift = -lift_offset / (COUNTS_TO_RAD * self.sign[1]) if CANCEL_SAG else 0.0
        pool_pose = pool_pose.at[0].add(pan).at[1].add(lift_shift)
        full_start = jnp.clip(jnp.asarray(START_POSE, float) + jitter, self.low, self.high)
        target = jnp.clip(pool_pose, self.low, self.high)
        frac = jax.random.uniform(k[15], (), minval=APPROACH_FRAC[0], maxval=APPROACH_FRAC[1])
        between = jnp.round(full_start + frac * (target - full_start))
        between = jnp.where(self.goal_unsafe(between), target, between)        # an unsafe midpoint: start at the claw
        start = jnp.where(kind == 0, full_start, jnp.where(kind == 4, between, target))
        # Approached starts carry their own goal, hidden lift offset and ball-observation bias (the stored episode's).
        start = jnp.where(kind == 5, self.approached_goal[approached_i], start)
        lift_offset = jnp.where(kind == 5, self.approached_lift[approached_i], lift_offset)
        ball_bias = jnp.where(kind == 5, self.approached_bias[approached_i], jax.random.normal(k[10], (2,)) * BALL_BIAS_M)
        return Episode(
            ball_xy=self.from_ruler(ruler_xy), start=start,
            ball_slide=u(k[3], BALL_SLIDE), ball_roll=u(k[4], BALL_ROLL), jaw_friction=u(k[5], JAW_FRICTION),
            joint_friction=u(k[6], JOINT_FRICTION, (6,)), acceleration=u(k[7], ACCELERATION),
            torque_scale=u(k[8], TORQUE_SCALE), lift_offset=lift_offset,
            ball_bias=ball_bias,
            delay_ticks=jax.random.randint(k[11], (), DELAY_TICKS[0], DELAY_TICKS[1] + 1),
            kind=kind, pool_index=jnp.where((kind == 1) | (kind == 4), scoop_i, jnp.where(
                kind == 3, pinched_i, jnp.where(kind == 5, approached_i, seated_i))),
            target=target)

    def episode_model(self, episode):
        friction = self.base_friction.at[:, 0].multiply(1.0 + self.jaw_mask * (episode.jaw_friction - 1.0))
        friction = friction.at[self.ball_geom, 0].set(episode.ball_slide).at[self.ball_geom, 2].set(episode.ball_roll)
        return self.mx.replace(geom_friction=friction)

    def reset(self, key, level=1.0):
        k_episode, k_noise = jax.random.split(key)
        return self.reset_from(self.sample_episode(k_episode, level), k_noise)

    def reset_from(self, episode, k_noise):
        """The reset for a given draw (scripted checks and tests set the draw themselves)."""
        q = self.counts_to_q(episode.start, episode.lift_offset)
        # The ball is placed for the INTENDED cup pose (no sag) unless the sag is cancelled (runs 2-7): a sagging arm
        # then sits lower than planned, as after the real approach.
        q_target = self.counts_to_q(episode.target, episode.lift_offset if CANCEL_SAG else 0.0)
        kin = mjx.kinematics(self.mx, self.data0.replace(qpos=self.data0.qpos.at[:6].set(q_target)))   # the claw pose
        cup_pos, cup_rot = kin.xpos[self.cup_body], kin.xmat[self.cup_body]
        # Easy starts place the ball relative to the cup: seated (kind 2) or 3-6 cm from the opening (kind 1, the
        # pool's overlap-free offset in the radial frame: x from the pan axis through the opening centre).
        opening = cup_pos + cup_rot @ jnp.array([0.0, 0.0, self.opening])
        radial = opening[:2] - self.axis
        heading = jnp.arctan2(radial[1], radial[0])
        c, s = jnp.cos(heading), jnp.sin(heading)
        offset = self.scoop_offsets[jnp.minimum(episode.pool_index, self.scoop_offsets.shape[0] - 1)]
        scoop_xy = opening[:2] + jnp.stack([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
        table_ball = jnp.concatenate([jnp.where((episode.kind == 1) | (episode.kind == 4), scoop_xy, episode.ball_xy),
                                      jnp.array([BALL_RADIUS + 5e-4])])
        seated_ball = cup_pos + cup_rot @ (self.rest + jnp.array([0.0, 0.0, 0.002]))
        ball = jnp.where(episode.kind == 2, seated_ball, table_ball)
        qpos = self.data0.qpos.at[:6].set(q)
        qpos = qpos.at[self.ball_q:self.ball_q + 3].set(ball)
        qpos = qpos.at[self.ball_q + 3:self.ball_q + 7].set(jnp.array([1.0, 0, 0, 0]))
        qvel = jnp.zeros_like(self.data0.qvel)
        # Pinched starts: the stored physics state (generated with no lift offset: it is the plant pose).
        pinched = episode.kind == 3
        index = jnp.minimum(episode.pool_index, self.pinched_qpos.shape[0] - 1)
        stored_q = self.pinched_qpos[index].astype(qpos.dtype)
        stored_v = self.pinched_qvel[index].astype(qvel.dtype)
        # Rotate the stored state about the pan axis by the episode's pan draw: the arm's pan angle, and the ball's
        # position and velocities by the same world angle (measured from the cup's heading, no sign assumptions).
        pan_q = (episode.start[0] - self.pinched_goal[index][0]) * COUNTS_TO_RAD * self.sign[0]
        turned_q = stored_q.at[0].add(pan_q)
        cup_before = mjx.kinematics(self.mx, self.data0.replace(qpos=stored_q)).xpos[self.cup_body][:2] - self.axis
        cup_after = mjx.kinematics(self.mx, self.data0.replace(qpos=turned_q)).xpos[self.cup_body][:2] - self.axis
        phi = jnp.arctan2(cup_after[1], cup_after[0]) - jnp.arctan2(cup_before[1], cup_before[0])
        turn = jnp.array([[jnp.cos(phi), -jnp.sin(phi)], [jnp.sin(phi), jnp.cos(phi)]])
        b = self.ball_q
        turned_q = turned_q.at[b:b + 2].set(turn @ (stored_q[b:b + 2] - self.axis) + self.axis)
        v = self.ball_v
        stored_v = stored_v.at[v:v + 2].set(turn @ stored_v[v:v + 2]).at[v + 3:v + 5].set(turn @ stored_v[v + 3:v + 5])
        qpos = jnp.where(pinched, turned_q, qpos)
        qvel = jnp.where(pinched, stored_v, qvel)
        # Approached starts: the stored post-approach state (the plant pose with its sag) and the ball's original start.
        approached = episode.kind == 5
        a_index = jnp.minimum(episode.pool_index, self.approached_qpos.shape[0] - 1)
        qpos = jnp.where(approached, self.approached_qpos[a_index].astype(qpos.dtype), qpos)
        qvel = jnp.where(approached, self.approached_qvel[a_index].astype(qvel.dtype), qvel)
        episode = episode._replace(ball_xy=jnp.where(approached, self.approached_ball0[a_index].astype(qpos.dtype),
                                                     qpos[self.ball_q:self.ball_q + 2]))
        q = qpos[:6]
        data = mjx.forward(self.episode_model(episode), self.data0.replace(qpos=qpos, qvel=qvel))
        _, seat_distance, _ = self.ball_in_cup(data)
        state = State(data=data, servo=servo.reset(q), episode=episode, goal_counts=episode.start,
                      prev_action=jnp.zeros(6), command=q, step_count=jnp.array(0, jnp.int32),
                      held_steps=jnp.array(0, jnp.int32), outcome=jnp.array(0, jnp.int32),
                      seat_distance=jnp.minimum(seat_distance, PROGRESS_CLIP_M),
                      milestone_paid=(episode.kind == 2) | (episode.kind == 3))   # begin carried: no milestone
        return state, self.observation(state, k_noise)

    # ---- step ----

    def observation(self, state, key):
        """Observation (47): the 32 of run 1-3 plus, from forward kinematics of the NOISY ENCODER (what the real
        robot computes; the hidden lift offset is unknown to it): the seen ball relative to the cup's seat point and
        to the moving-jaw tip, in the cup frame (x 10), the cup's axis (3), and goal - encoder angles (6, rad: a
        pinch shows as a gripper goal held below the gripper's angle). Fresh-eyes audit: the MLP otherwise had to
        learn the arm's 3D kinematics to ~5 mm from the reward alone."""
        d, e = state.data, state.episode
        k1, k2, k3 = jax.random.split(key, 3)
        encoder = d.qpos[:6].at[1].add(-e.lift_offset) + jax.random.normal(k1, (6,)) * (OBS_NOISE_COUNTS * COUNTS_TO_RAD)
        ball = d.xpos[self.ball_body]
        seen = (jnp.concatenate([self.to_ruler(ball[:2]) - self.axis + e.ball_bias, ball[2:3]])
                + jax.random.normal(k2, (3,)) * BALL_NOISE_M)
        v = d.qvel[self.ball_v:self.ball_v + 3]
        v_seen = jnp.concatenate([v[:2] @ self.to_ruler_rot.T, v[2:3]]) + jax.random.normal(k3, (3,)) * BALL_VEL_NOISE
        kin = mjx.kinematics(self.mx, self.data0.replace(qpos=self.data0.qpos.at[:6].set(encoder)))
        cup_pos, cup_rot = kin.xpos[self.cup_body], kin.xmat[self.cup_body]
        ball_world = jnp.concatenate([self.from_ruler(seen[:2] + self.axis), seen[2:3]])
        seat = cup_pos + cup_rot @ self.rest
        tip = kin.geom_xpos[self.tip_geom]
        goal_q = self.counts_to_q(state.goal_counts, 0.0)
        return jnp.concatenate([
            encoder, d.qvel[:6] * 0.1, (state.goal_counts - 2048) / 1000,
            seen, v_seen * 0.5,
            state.prev_action, jnp.array([1.0, state.step_count / self.steps]),
            cup_rot.T @ (ball_world - seat) * 10, cup_rot.T @ (ball_world - tip) * 10, cup_rot[:, 2],
            goal_q - encoder,
        ]).astype(jnp.float32)

    def tick(self, carry, k, model, episode, servo_config, previous, new, tau_max):
        data, servo_state, saturated = carry
        command = jnp.where(k < episode.delay_ticks, previous, new)     # control latency
        kin = mjx.kinematics(self.mx, data)
        friction = servo.update_pose(servo_config, self.gravity_bias(kin), episode.joint_friction)
        servo_state, torque = servo.torque(servo_config, servo_state, command, data.qpos[:6], data.qvel[:6], P_GAIN)
        clipped = jnp.clip(torque, -tau_max, tau_max)
        saturated = saturated + jnp.mean((jnp.abs(torque[:5]) >= tau_max).astype(jnp.float32))   # arm only
        frictionloss = jnp.zeros(self.model.nv, dtype=friction.dtype).at[:6].set(friction)
        data = mjx.step(model.replace(dof_frictionloss=frictionloss), data.replace(ctrl=clipped))
        return (data, servo_state, saturated), None

    def step(self, state, action, key):
        action = jnp.clip(action, -1.0, 1.0)
        e = state.episode
        proposed = jnp.clip(state.goal_counts + action * self.max_delta, self.low, self.high)
        refused = self.goal_unsafe(proposed)
        grip_only = state.goal_counts.at[5].set(proposed[5])          # the arm held, the gripper moves
        grip_refused = self.goal_unsafe(grip_only)
        goal = jnp.where(refused, jnp.where(grip_refused, state.goal_counts, grip_only), proposed)
        command = self.counts_to_q(jnp.round(goal), e.lift_offset)
        model = self.episode_model(e)
        servo_config = self.servo_config._replace(acceleration=self.servo_config.acceleration * e.acceleration)
        tau_max = self.torque_max * e.torque_scale
        (data, servo_state, saturated), _ = jax.lax.scan(
            lambda carry, k: self.tick(carry, k, model, e, servo_config, state.command, command, tau_max),
            (state.data, state.servo, jnp.zeros(())), jnp.arange(PHYSICS_PER_CONTROL))
        saturated = saturated / PHYSICS_PER_CONTROL

        in_cup, seat_distance, tilt = self.ball_in_cup(data)
        ball = data.xpos[self.ball_body]
        height = ball[2] - BALL_RADIUS
        displacement = jnp.linalg.norm(ball[:2] - e.ball_xy)
        held = (in_cup & (height >= SUCCESS_HEIGHT_M) & (tilt <= math.radians(SUCCESS_TILT_DEG))
                & (goal[5] >= SUCCESS_GRIPPER_MIN))
        held_steps = jnp.where(held, state.held_steps + 1, 0)
        step_count = state.step_count + 1

        distance = jnp.minimum(seat_distance, PROGRESS_CLIP_M)
        near = (seat_distance < NEAR_SEAT_M) & (height > NEAR_MIN_HEIGHT_M)
        carried = in_cup | near
        milestone = carried & (height > MILESTONE_HEIGHT_M) & ~state.milestone_paid
        # Reward ladder (run 5): only the success pose pays the full lift rate. Run 4 (5.2M steps) held the ball in the
        # cup at 44-63 deg with the jaw clamped (~2570) for the whole episode: that paid the same as the success pose.
        level = in_cup & (tilt <= math.radians(SUCCESS_TILT_DEG))
        released = level & (goal[5] >= SUCCESS_GRIPPER_MIN)
        # Run 6: while level, the rate ramps with the jaw opening (JAW_RAMP_FROM -> SUCCESS_GRIPPER_MIN). Run 5 (18.4M
        # steps) held the cup level for ~125 of 150 steps but never opened past ~2700: a step at 2900 with nothing below.
        opening = jnp.clip((goal[5] - JAW_RAMP_FROM) / (SUCCESS_GRIPPER_MIN - JAW_RAMP_FROM), 0.0, 1.0)
        level_rate = LEVEL_SHARE + (1.0 - LEVEL_SHARE) * opening
        lift_rate = jnp.where(level, level_rate, jnp.where(carried, NEAR_SHARE, 0.0))
        reward = (PROGRESS_GAIN * (state.seat_distance - distance)
                  + MAX_STEP_REWARD * lift_rate * jnp.clip(height / 0.08, 0.0, 1.0)
                  + MILESTONE_BONUS * milestone
                  - STALL_PENALTY * saturated - ACTION_RATE_PENALTY * jnp.mean((action - state.prev_action) ** 2)
                  - REFUSED_PENALTY * refused)
        success = held_steps >= SUCCESS_STEPS
        knocked = ~carried & (displacement > KNOCKED_AWAY_M)
        outcome = jnp.where(success, CODE["success"], jnp.where(knocked, CODE["knocked_away"], 0))
        timeout = (outcome == 0) & (step_count >= self.steps)
        outcome = jnp.where(timeout, CODE["timeout"], outcome).astype(jnp.int32)
        remaining = (self.steps - step_count).astype(jnp.float32)
        reward = reward + jnp.where(outcome == CODE["success"], SUCCESS_BONUS + remaining * MAX_STEP_REWARD,
                                    jnp.where(outcome == CODE["knocked_away"], FAILURE_REWARD, 0.0))
        reward = reward * REWARD_SCALE
        state = State(data=data, servo=servo_state, episode=e, goal_counts=goal, prev_action=action, command=command,
                      step_count=step_count, held_steps=held_steps, outcome=outcome, seat_distance=distance,
                      milestone_paid=state.milestone_paid | milestone)
        info = {"outcome": outcome, "kind": e.kind, "refused": refused, "in_cup": in_cup, "carried": carried,
                "milestone_paid": state.milestone_paid, "height": height, "tilt_deg": jnp.degrees(tilt),
                "saturated": saturated, "displacement": displacement}
        return state, self.observation(state, key), reward, outcome != 0, jnp.array(False), info
