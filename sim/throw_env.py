"""Gym env for the throw: land the ball at a target distance along the ruler's centre line.

Version 3 (2026-11-19, after Astra's audit, notes/throw_env_audit.md). Version 2 (commit b6eb923)
was used by RL run 2; version 1 (451991d) by RL run 1.
From real-arm findings (LAB_NOTES Throw F3, F3b, F3c), as in v2:
- Calibrated mapping (ThrowSim(calibrated=True)); default start = throw C's pose, aimed along
  the ruler (pan config.THROW_STRAIGHT_PAN_COUNT).
- Only the jaws (and the cup) may touch the ball; any other arm part, or coming within
  MOUNT_MARGIN_M of the camera mount (MOUNT_MARGIN_IN_CUP_M while seated in the cup), fails.
- Landing and target in the ruler frame (sim/throw_frame.py).
- A throw = leaves >= 10 deg upward and flies >= 10 cm.
- Seat modes: "grip" (ball squeezed in the closed jaws, policy opens the gripper) and "cup"
  (Astra's cup, gripper open throughout, the 4th action is ignored).
New in v3 (audit finding in brackets):
- The tray exists [3]: the ball must clear its walls (sim/throw_tray.py), and the gripper must stay
  rim + MIN_CLEARANCE_M above it, in the actual pose AND in the commanded goal pose (the goal is
  where the arm keeps going after the ball lands; the real script screens goals).
- Throws must go forward [5]: forward release velocity and landing beyond the release point, in
  the ruler frame. Backward = failure.
- Release is latched [bias]: RELEASE_MS without support confirms it; touching the jaws/cup again
  after that = failure ("recaught"). The throw test (angle, flight, forward) uses the launch
  state: in cup mode the moment the ball leaves its seat in the bowl (more than SEATED_RADIUS_M
  from rest), in grip mode the free-flight velocity at confirmation extrapolated back to the
  separation tick. (The last contact tick flipped the 10-degree test between fine and coarse [4].)
- Mount margin checked every tick [bias]; the relaxed in-cup margin only while the ball sits
  within SEATED_RADIUS_M of its seated position.
- Goals limited to the calibrated range AND the model's joint stops [bias].
- Cup mode: the ignored 4th action does not enter the action-rate penalty [bias].
- Per-joint friction randomization [bias]; the target is drawn first, so the same seed gives the
  same target with and without randomization [eval]; reset(options={"target_x": x}) sets it.
- Gymnasium seeding (self.np_random) [bias].
Opt-in ball noise (env v5, 2026-11-20, after real session 1: the ball rolled out of the cup early in
4 of 8 throws while the arm matched the sim; LAB_NOTES): ball_noise={"tilt_deg", "push_g", "push_ms"}.
While the ball touched the cup on the previous tick: a constant force m g sin(theta) along the cup's
tip-ward axis, theta ~ U(-tilt_deg, tilt_deg) per episode (= the cup pitched by theta, no mesh
change), plus a random force in the cup frame, N(0, push_g m g) per axis, piecewise constant over
push_ms ticks. push_g is a number or a (low, high) range drawn per episode. The whole push table is
drawn at reset (self.noise_draw), so the GPU env can be fed the same draw. Off by default.
Env v6 options (2026-11-20, after real session 2): ball_noise may hold "clean_share": that share of
episodes gets no noise at all (no tilt, no pushes). mount_rule="zone": the relaxed in-cup mount margin
applies while the ball is not released and within SEATED_RADIUS_M of its rest, contact or not.
"contact" (default, v4/v5) also needs cup contact on that tick, so a one-tick bounce inside the bowl
switched to the 20 mm free-flight margin: false near_mount (LAB_NOTES, gate episode 70004).

Action (CONTROL_HZ): 3 goal deltas for lift, elbow, wrist (x MAX_DELTA_COUNTS); grip mode adds
an open signal (> 0 opens the gripper to OPEN_GOAL_COUNT; latched). Pan and roll are held.
Episode: CONTROL_S of control, then the last goals are held (actions ignored) until the ball
lands or FLIGHT_STEPS pass. Reward at the end: exp(-d / 3 cm) + 0.5 exp(-d / 10 cm) for a throw;
a drop gets DROP_REWARD plus a capped slope toward real throws; failures -1. Small penalty on
action changes.
"""

import dataclasses
import json
import math

import gymnasium as gym
import mujoco
import numpy as np

import config
from sim.arm import COUNTS_TO_RAD, load_limits
from sim.servo_model_v2 import FITTED
from sim.servo_v2 import ArmServos
from sim.throw_frame import ruler_heading, to_ruler
from sim.throw_model import _mapping, counts_to_angles
from sim.throw_sim import BOUNCE_DAMPRATIO, OPEN_GOAL_COUNT, SQUEEZE_COUNT, ThrowSim
from sim.throw_tray import arm_clear, rim_clearance
from so101.session import LIMIT_MARGIN

CONTROL_HZ = 30
PHYSICS_PER_CONTROL = 33           # 1 ms steps: 30.3 Hz
CONTROL_S = 1.2
FLIGHT_S = 0.8                     # v4 (Neon): real flights < 0.5 s; v3 1.5 s added no-op steps
FLIGHT_STEPS = math.ceil(FLIGHT_S * 1000 / 33)  # flight phase in ordinary control steps (see step())
MAX_DELTA_COUNTS = 114             # 10 deg per step = ~300 deg/s, above the measured ~230
TARGET_X = config.THROW_RL_TARGET_X  # ruler frame, sim origin (from experiments/throw/rl_reach_sweep.py)
RAND_JAW_FRICTION = (0.6, 1.5)
RAND_ACCELERATION = (0.95, 1.05)
RAND_JOINT_FRICTION = config.REACH_RAND_FRICTION
RAND_BOUNCE_P = 0.5                # share of episodes with bouncy ball-gripper contact
SEATS = 8                          # pre-seated states with placement jitter (randomize=True)
SEAT_JITTER_M = 0.004              # placement jitter, each axis (world frame)
OBS_NOISE_COUNTS = config.REACH_RAND_OBS_NOISE_COUNTS
ACTION_RATE_PENALTY = 0.005        # v4 (Neon): 0.02 cost a random policy ~0.75/episode, pushing to freeze
ARM = (2, 3, 4)                    # motors the policy moves
RELEASE_MS = 20                    # no support contact this long (1 ms steps) = released (latched)
MIN_RELEASE_ANGLE_DEG = 10         # a throw, not a drop ...
MIN_FLIGHT_M = 0.10                # ... leaves upward and flies >= 10 cm
DROP_REWARD = -0.35                # v4: drops in [-0.35, -0.05], always below any throw (>= 0)
FAILURE_REWARD = -0.5              # v4 (Neon): was -1; with -1 one safe target-blind throw beat
                                   # risking failures to reach the edges of the target range
HIT_TRAY_REWARD = -0.5             # hit_tray after a forward, upward launch: up to +0.1 (shaping)
LEFT_SEAT_MAX_MS = 100             # v4 (Neon): the seat-leaving launch state counts only if the ball
                                   # separates within this time; else the confirmed release state
MOUNT_MARGIN_M = 0.02              # ball not seated in the cup (free, or on the bare jaws)
MOUNT_MARGIN_IN_CUP_M = 0.01       # ball seated in the cup: its position is set by the printed shape
SEATED_RADIUS_M = 0.015            # "seated" = within this of its rest position (gripper frame)
CHECK_EVERY = 5                    # physics steps between gripper clearance checks (~6 mm of motion)
GRAVITY = np.array([0.0, 0.0, -9.81])


def push_rows(push_ms):
    """Rows of the push table: one per push_ms ticks of the longest episode."""
    return math.ceil((round(CONTROL_S * CONTROL_HZ) + FLIGHT_STEPS) * PHYSICS_PER_CONTROL / push_ms) + 1


def draw_ball_noise(rng, noise, ball_mass):
    """One episode's ball noise: tilt (deg), its force along the cup's x axis (N), the push strength
    (g) and the push table (rows x 3, N, cup frame)."""
    mg = ball_mass * 9.81
    clean = noise.get("clean_share", 0) > 0 and rng.random() < noise["clean_share"]   # v6
    tilt = rng.uniform(-1, 1) * noise["tilt_deg"]
    push_g = noise["push_g"]
    if not np.isscalar(push_g):
        push_g = rng.uniform(*push_g)
    pushes = rng.normal(0, 1, (push_rows(noise["push_ms"]), 3)) * (push_g * mg)
    if clean:
        tilt, push_g, pushes = 0.0, 0.0, pushes * 0.0
    return {"tilt_deg": float(tilt), "bias": mg * math.sin(math.radians(tilt)), "push_g": float(push_g),
            "pushes": pushes}


def v5_start():
    """Env v5's start: throw C's pose with the wrist near level (config.THROW_RL_START_WRIST), so
    the cup tilts ~3 deg at rest instead of 33 (LAB_NOTES 2026-11-20)."""
    return {**default_start(), 4: config.THROW_RL_START_WRIST}


def v7_start():
    """Env v7's start: throw C's pose with the wrist at config.THROW_RL_START_WRIST_V7 (cup ~20 deg at
    rest: 30 deg margin to the lip, less rotation before release than the level start)."""
    return {**default_start(), 4: config.THROW_RL_START_WRIST_V7}


def default_start():
    forecast = json.loads((config.DATA_DIR / "throw_f3c" / "forecast.json").read_text())
    return {int(k): v for k, v in forecast["throw"]["start"].items()}


def model_stop_counts(model, motor):
    """The model's joint stop range of motor (2-4) in counts, via the calibrated mapping."""
    mapping = _mapping()
    i = motor - 1
    lo, hi = model.jnt_range[i]
    to_count = lambda q: mapping["center_counts"][i] + (q - math.radians(mapping["offset_deg"][i])) / COUNTS_TO_RAD
    return math.ceil(to_count(lo)) + 1, math.floor(to_count(hi)) - 1


class ThrowEnv(gym.Env):
    def __init__(self, start=None, randomize=True, seat="grip", *,
                 cup_collision=config.THROW_RL_CUP_COLLISION, ball_noise=None, mount_rule="contact"):
        if seat not in ("grip", "cup"):
            raise ValueError(f"unknown seat {seat!r}")
        if ball_noise is not None and seat != "cup":
            raise ValueError("ball_noise needs the cup")
        if mount_rule not in ("contact", "zone"):
            raise ValueError(f"unknown mount_rule {mount_rule!r}")
        self.mount_rule = mount_rule
        self.ball_noise = ball_noise
        self.seat = seat
        self.start = dict(start or default_start())
        self.randomize = randomize
        self.sim = ThrowSim(calibrated=True, cup=(seat == "cup"), cup_collision=cup_collision)
        m = self.model = self.sim.model
        self.data = self.sim.data
        self.scratch = mujoco.MjData(m)  # kinematics of the commanded goal pose
        # Seated states: the ball placed (with jitter) and settled.
        rng = np.random.default_rng(0)
        shifts = [None] + [rng.uniform(-SEAT_JITTER_M, SEAT_JITTER_M, 3) for _ in range(SEATS - 1)]
        self.seated, self.rests = [], []
        for shift in shifts if randomize else shifts[:1]:
            if seat == "cup":
                r = self.sim.seat_cup(self.start, place_shift=shift)
                ok = r["ok"]
            else:
                r = self.sim.run(self.start, {k: self.start[k] for k in (1, 2, 3, 4)}, 10.0,
                                 duration=0.001, place_shift=shift)
                ok = r["ok"] and set(r["touched"]) <= {m.body(b).name for b in self.sim.jaw_bodies}
            if ok:
                state = mujoco.MjData(m)
                mujoco.mj_copyData(state, m, self.data)
                self.seated.append(state)
                self.rests.append(self._ball_in_gripper())
        if not self.seated:
            raise RuntimeError("ball not held at the start pose")
        self.base_friction = m.geom_friction[:, 0].copy()
        self.base_solref = m.geom_solref.copy()
        self.gripper_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.sim.gripper_bodies]
        self.not_jaws = self.sim.arm_bodies - self.sim.jaw_bodies   # camera mount included
        limits = load_limits()
        stops = [model_stop_counts(m, k) for k in ARM]
        self.low = np.array([max(limits[k][0] + LIMIT_MARGIN, s[0]) for k, s in zip(ARM, stops)], float)
        self.high = np.array([min(limits[k][1] - LIMIT_MARGIN, s[1]) for k, s in zip(ARM, stops)], float)
        self.axis, heading = ruler_heading()
        self.to_ruler_rot = np.array([[math.cos(-heading), -math.sin(-heading)],
                                      [math.sin(-heading), math.cos(-heading)]])
        self.steps = round(CONTROL_S * CONTROL_HZ)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)

    def _ball_in_gripper(self):
        d, g = self.data, self.model.body("gripper").id
        return d.xmat[g].reshape(3, 3).T @ (d.xpos[self.sim.ball_body] - d.xpos[g])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = self.np_random
        # The target first: the same seed gives the same target with and without randomization.
        target_x = self.rng.uniform(*TARGET_X)
        if options and "target_x" in options:
            target_x = float(options["target_x"])
        self.target = np.array([target_x, 0.0])
        m, d = self.model, self.data
        seat = int(self.rng.integers(len(self.seated))) if self.randomize else 0
        mujoco.mj_copyData(d, m, self.seated[seat])
        self.rest = self.rests[seat]
        params, jaw, joint, bounce = FITTED, 1.0, np.ones(6), False
        if self.randomize:
            params = dataclasses.replace(FITTED, acceleration=FITTED.acceleration * self.rng.uniform(*RAND_ACCELERATION))
            jaw = self.rng.uniform(*RAND_JAW_FRICTION)
            joint = self.rng.uniform(*RAND_JOINT_FRICTION, size=6)
            bounce = self.rng.random() < RAND_BOUNCE_P
        m.geom_friction[:, 0] = self.base_friction
        m.geom_friction[self.gripper_geoms, 0] *= jaw
        m.geom_solref[:] = self.base_solref
        if bounce:
            m.geom_solref[self.gripper_geoms + [self.sim.ball_geom], 1] = BOUNCE_DAMPRATIO
        self.servos = ArmServos(m, range(6), 32, params)
        self.servos.friction_scale[:] = joint
        self.gripper_count = OPEN_GOAL_COUNT if self.seat == "cup" else SQUEEZE_COUNT
        held = counts_to_angles({**self.start, 6: self.gripper_count}, calibrated=True)
        self.servos.reset(held)
        self.goal_counts = np.array([self.start[k] for k in ARM], float)
        self.command = held.copy()
        self.opened = self.seat == "cup"  # cup: open from the start, never closes
        self.supported_once = False
        self.released = False
        self.off_support_ms = 0
        self.release_pos = self.release_vel = None
        self.left_seat = None              # cup: (position, velocity) when the ball left its seat
        self.step_count = 0
        self.prev_action = np.zeros(4)
        self.tick = 0                      # physics ticks since reset
        self.last_action = np.zeros(3)
        self.left_seat_tick = self.support_tick = None
        self.in_cup = True                 # seated at reset
        self.noise_draw = None
        if self.ball_noise is not None:    # drawn last: the other randomization stays as without noise
            self.noise_draw = draw_ball_noise(self.rng, self.ball_noise, self.model.body_mass[self.sim.ball_body])
        return self._observation(), {"target": self.target.copy()}

    def _noise_force(self):
        """World-frame ball force this tick (None without noise or off the cup)."""
        if self.noise_draw is None or not self.in_cup:
            return None
        push = self.noise_draw["pushes"][self.tick // self.ball_noise["push_ms"]]
        rotation = self.data.xmat[self.sim.cup_body].reshape(3, 3)
        return rotation @ (np.array([self.noise_draw["bias"], 0.0, 0.0]) + push)

    def _seated(self, touching):
        if self.sim.cup_body is None or self.sim.cup_body not in touching:
            return False
        return float(np.linalg.norm(self._ball_in_gripper() - self.rest)) <= SEATED_RADIUS_M

    def _physics(self, n):
        """n physics steps with the current command. Returns a terminal outcome or None."""
        sim, d = self.sim, self.data
        for k in range(n):
            sim._step(self.servos, self.command, self._noise_force())
            touching = sim._ball_contacts()
            self.in_cup = sim.cup_body is not None and sim.cup_body in touching
            if touching & self.not_jaws:
                return "touched_arm"
            if k % CHECK_EVERY == 0:
                failure = arm_clear(sim.clearance, d)
                if failure:
                    return failure
            if self.mount_rule == "zone":   # v6: in the cup zone, contact or not
                in_zone = not self.released and \
                    float(np.linalg.norm(self._ball_in_gripper() - self.rest)) <= SEATED_RADIUS_M
            else:
                in_zone = self._seated(touching)
            margin = MOUNT_MARGIN_IN_CUP_M if in_zone else MOUNT_MARGIN_M
            if sim.mount_distance() < margin:
                return "near_mount"
            self.tick += 1
            if self.seat == "cup" and not self.released:
                if self._seated(touching):
                    self.left_seat = self.left_seat_tick = None  # back in the seat: no launch yet (v4)
                elif self.left_seat is None and \
                        np.linalg.norm(self._ball_in_gripper() - self.rest) > SEATED_RADIUS_M:
                    self.left_seat = (d.xpos[sim.ball_body].copy(), d.qvel[sim.ball_v:sim.ball_v + 3].copy())
                    self.left_seat_tick = self.tick
            on_support = not sim.jaw_bodies.isdisjoint(touching)
            if on_support:
                if self.released:
                    return "recaught"
                self.supported_once = True
                self.off_support_ms = 0
                self.support_tick = self.tick
                self.release_pos = d.xpos[sim.ball_body].copy()
            elif self.supported_once:
                self.off_support_ms += 1
                if not self.released and self.off_support_ms >= RELEASE_MS:
                    # Free flight since separation: back-extrapolate the velocity (drag ~1 %).
                    v = d.qvel[sim.ball_v:sim.ball_v + 3]
                    self.release_vel = v - GRAVITY * (self.off_support_ms * 1e-3)
                    self.released = True
            if self.released:
                ball = d.xpos[sim.ball_body]
                x, y = to_ruler(ball[:2])
                if rim_clearance(x, y, ball[2]) < 0:
                    return "hit_tray"
            if sim._touches_table():
                return "landed" if self.released else "dropped_on_table"
        return None

    def _goal_clear(self):
        """The commanded goal pose (where the arm ends up) clears the table and the tray."""
        m, s = self.model, self.scratch
        s.qpos[:6] = np.clip(self.command, m.jnt_range[:6, 0], m.jnt_range[:6, 1])
        mujoco.mj_kinematics(m, s)
        return arm_clear(self.sim.clearance, s)

    def step(self, action):
        """Control phase (step_count < steps): the action moves the goals. Flight phase: the last
        goals are held and the action is ignored, in ordinary-sized steps until the ball lands or
        FLIGHT_STEPS pass."""
        action = np.clip(np.asarray(action, float), -1, 1)
        reward = 0.0
        outcome = None
        if self.step_count < self.steps:
            self.goal_counts = np.clip(self.goal_counts + action[:3] * MAX_DELTA_COUNTS, self.low, self.high)
            if action[3] > 0 and self.seat == "grip":
                self.opened = True
            pose = {**self.start, **{k: int(round(c)) for k, c in zip(ARM, self.goal_counts)}}
            pose[6] = OPEN_GOAL_COUNT if self.opened else self.gripper_count
            self.command = counts_to_angles(pose, calibrated=True)
            effective = action if self.seat == "grip" else action[:3]
            previous = self.prev_action if self.seat == "grip" else self.prev_action[:3]
            reward = -ACTION_RATE_PENALTY * float(np.mean((effective - previous) ** 2))
            self.last_action = np.clip(action[:3], -1, 1)
            self.prev_action = action
            outcome = self._goal_clear()
        self.step_count += 1
        if outcome is None:
            outcome = self._physics(PHYSICS_PER_CONTROL)
        if outcome is None and self.step_count >= self.steps + FLIGHT_STEPS:
            outcome = "no_landing"
        info = {"outcome": outcome}
        if outcome is None:
            return self._observation(), reward, False, False, info
        if outcome == "landed":
            if self.release_vel is None or self.release_pos is None:
                info["outcome"] = "no_release"
                return self._observation(), reward + FAILURE_REWARD, True, False, info
            launch_ok = (self.left_seat is not None and self.support_tick is not None
                         and self.support_tick - self.left_seat_tick <= LEFT_SEAT_MAX_MS)
            if self.seat == "cup" and launch_ok:
                # Cup: the launch = the ball leaving its seat in the bowl. The last rim graze
                # (release_pos/vel) flickers with the collision model: the same arc gave 15.9 deg
                # with the fine cup and 8.0 deg with the coarse one (audit "threshold" witness).
                release_pos, v = self.left_seat
            else:
                release_pos, v = self.release_pos, self.release_vel
            landing = to_ruler(self.data.xpos[self.sim.ball_body][:2])
            release = to_ruler(release_pos[:2])
            distance = float(np.linalg.norm(landing - self.target))
            v_ruler = self.to_ruler_rot @ v[:2]
            angle = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
            flight = float(np.linalg.norm(landing - release))
            info.update(landing=landing, distance=distance, release_angle_deg=angle, flight_m=flight,
                        release_velocity=v.copy())
            if v_ruler[0] <= 0 or landing[0] <= release[0]:
                info["outcome"] = "backward"
                return self._observation(), reward + FAILURE_REWARD, True, False, info
            if angle < MIN_RELEASE_ANGLE_DEG or flight < MIN_FLIGHT_M:
                info["outcome"] = "drop"
                # v4 (Neon): smooth in the angle too (v3 had a cliff at 0 deg); max -0.05 < any throw
                shaping = 0.15 * min(max(angle / MIN_RELEASE_ANGLE_DEG, 0.0), 1.0) * (1 + min(flight / MIN_FLIGHT_M, 1.0))
                return self._observation(), reward + DROP_REWARD + shaping, True, False, info
            # v4 (Neon): accuracy weighted up, a linear term with a slope over the whole 12 cm range
            reward += 2.0 * math.exp(-distance / 0.03) + 0.5 * max(0.0, 1.0 - distance / 0.15)
        elif outcome == "hit_tray":
            reward += HIT_TRAY_REWARD + self._launch_shaping()
        else:
            reward += FAILURE_REWARD
        return self._observation(), reward, True, False, info

    def _launch_shaping(self):
        """hit_tray after a forward, upward launch earns up to +0.1 (v4, Neon: v3 made every rim hit
        -1, worse than dropping short, a moat between drops and throws)."""
        launch = self.left_seat if self.left_seat is not None else (self.release_pos, self.release_vel)
        if launch[1] is None:
            return 0.0
        v = launch[1]
        if (self.to_ruler_rot @ v[:2])[0] <= 0:
            return 0.0
        angle = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
        return 0.1 * min(max(angle / MIN_RELEASE_ANGLE_DEG, 0.0), 1.0)

    def _observation(self):
        """18 values (v4): q (6, noisy), lift/elbow/wrist speed x 0.1, goals (3), opened, time,
        target centred and scaled to [-1, 1] over TARGET_X (v3: (x - 0.3) x 10), last arm action (3)."""
        d = self.data
        noise = self.rng.normal(0, OBS_NOISE_COUNTS * COUNTS_TO_RAD, 6) if self.randomize else 0
        q = d.qpos[:6] + noise
        centre, half = (TARGET_X[0] + TARGET_X[1]) / 2, (TARGET_X[1] - TARGET_X[0]) / 2
        return np.concatenate([
            q, d.qvel[1:4] * 0.1,
            (self.goal_counts - 2048) / 1000,
            [float(self.opened), self.step_count / self.steps, (self.target[0] - centre) / half],
            self.last_action,
        ]).astype(np.float32)
