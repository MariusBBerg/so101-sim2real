"""Gym env for the throw: land the ball at a target distance along the ruler's centre line.

Version 2 (2026-11-19). RL run 1 used version 1 (commit 451991d); its policies exploited the
sim's camera-mount catch and could not reach most targets (LAB_NOTES "Throw RL run 1").
Changes, each from a real-arm finding (LAB_NOTES Throw F3, F3b, F3c):
- Calibrated mapping (ThrowSim(calibrated=True)); default start = throw C's pose, aimed along
  the ruler (pan config.THROW_STRAIGHT_PAN_COUNT).
- Only the two jaws may touch the ball. Touching any other arm part (camera mount included), at
  any time, or coming within MOUNT_MARGIN_M of the mount, ends the episode as a failure.
- Landing and target in the ruler frame (sim/throw_frame.py): what the user measures.
- A throw = leaves >= 10 deg upward and flies >= 10 cm (was 15: the limit only excludes drops).
- Release randomization: SEATS slightly different ball seatings (placement jitter), jaw friction,
  bouncy contact (on/off), servo acceleration, joint friction, observation noise.
- Seat modes: "grip" (ball squeezed in the closed jaws, policy opens the gripper) and "cup"
  (ball resting in the printed cup on the fixed jaw, ThrowSim(cup=True) by Astra, commit
  166e88a; the gripper stays fully open, the policy moves only the arm; open signal ignored).
Grip mode inherits the known flaw: the sim's ball-on-jaw release was wrong in F3c. Use it
for development, not for policies meant for the real arm.

Action (CONTROL_HZ): 3 goal deltas for lift, elbow, wrist (x MAX_DELTA_COUNTS); grip mode adds
an open signal (> 0 opens the gripper to OPEN_GOAL_COUNT; latched). Pan and roll are held.
Episode: CONTROL_S of control, then the last goals are held until the ball lands (or FLIGHT_S).
Reward at the end: exp(-d / 3 cm) + 0.5 exp(-d / 10 cm) for a throw; a drop gets DROP_REWARD
plus a capped slope toward real throws; failures -1. Small penalty on action changes.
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
from sim.throw_frame import to_ruler
from sim.throw_model import counts_to_angles
from sim.throw_sim import BOUNCE_DAMPRATIO, OPEN_GOAL_COUNT, SQUEEZE_COUNT, ThrowSim
from so101.session import LIMIT_MARGIN

CONTROL_HZ = 30
PHYSICS_PER_CONTROL = 33           # 1 ms steps: 30.3 Hz
CONTROL_S = 1.2
FLIGHT_S = 1.5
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
ACTION_RATE_PENALTY = 0.02
ARM = (2, 3, 4)                    # motors the policy moves
RELEASE_MS = 20                    # no jaw contact this long (1 ms steps) = released
MIN_RELEASE_ANGLE_DEG = 10         # a throw, not a drop ...
MIN_FLIGHT_M = 0.10                # ... leaves upward and flies >= 10 cm
DROP_REWARD = -0.5
MOUNT_MARGIN_M = 0.02              # ball not in the cup (free, or on the bare jaws)
MOUNT_MARGIN_IN_CUP_M = 0.01       # ball in the cup: its position is set by the printed shape
CHECK_EVERY = 5                    # physics steps between clearance / mount checks


def default_start():
    forecast = json.loads((config.DATA_DIR / "throw_f3c" / "forecast.json").read_text())
    return {int(k): v for k, v in forecast["throw"]["start"].items()}


class ThrowEnv(gym.Env):
    def __init__(self, start=None, randomize=True, seat="grip", *,
                 cup_collision=config.THROW_RL_CUP_COLLISION):
        if seat not in ("grip", "cup"):
            raise ValueError(f"unknown seat {seat!r}")
        self.seat = seat
        self.start = dict(start or default_start())
        self.randomize = randomize
        self.sim = ThrowSim(calibrated=True, cup=(seat == "cup"), cup_collision=cup_collision)
        m = self.model = self.sim.model
        self.data = self.sim.data
        # Seated states: the ball placed (with jitter), the jaws closed, 2.5 s of settling.
        rng = np.random.default_rng(0)
        shifts = [None] + [rng.uniform(-SEAT_JITTER_M, SEAT_JITTER_M, 3) for _ in range(SEATS - 1)]
        self.seated = []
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
        if not self.seated:
            raise RuntimeError("ball not held at the start pose")
        self.base_friction = m.geom_friction[:, 0].copy()
        self.base_solref = m.geom_solref.copy()
        self.gripper_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.sim.gripper_bodies]
        self.not_jaws = self.sim.arm_bodies - self.sim.jaw_bodies   # camera mount included
        limits = load_limits()
        self.low = np.array([limits[k][0] + LIMIT_MARGIN for k in ARM], float)
        self.high = np.array([limits[k][1] - LIMIT_MARGIN for k in ARM], float)
        self.steps = round(CONTROL_S * CONTROL_HZ)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (15,), np.float32)
        self.rng = np.random.default_rng()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        seated = self.seated[self.rng.integers(len(self.seated))] if self.randomize else self.seated[0]
        mujoco.mj_copyData(d, m, seated)
        params, jaw, joint, bounce = FITTED, 1.0, 1.0, False
        if self.randomize:
            params = dataclasses.replace(FITTED, acceleration=FITTED.acceleration * self.rng.uniform(*RAND_ACCELERATION))
            jaw = self.rng.uniform(*RAND_JAW_FRICTION)
            joint = self.rng.uniform(*RAND_JOINT_FRICTION)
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
        self.off_jaws_ms = 0
        self.release_pos = self.release_vel = None
        self.step_count = 0
        self.prev_action = np.zeros(4)
        self.target = np.array([self.rng.uniform(*TARGET_X), 0.0])
        return self._observation(), {"target": self.target.copy()}

    def _physics(self, n):
        """n physics steps with the current command. Returns a terminal outcome or None."""
        sim, d = self.sim, self.data
        for k in range(n):
            sim._step(self.servos, self.command)
            if k % CHECK_EVERY == 0:
                if sim.clearance.lowest(d) < config.MIN_CLEARANCE_M:
                    return "clearance"
                in_cup = sim.cup_body is not None and sim.cup_body in sim._ball_contacts()
                if sim.mount_distance() < (MOUNT_MARGIN_IN_CUP_M if in_cup else MOUNT_MARGIN_M):
                    return "near_mount"
            touching = sim._ball_contacts()
            if touching & self.not_jaws:
                return "touched_arm"
            on_jaws = not sim.jaw_bodies.isdisjoint(touching)
            self.off_jaws_ms = 0 if on_jaws else self.off_jaws_ms + 1
            if on_jaws:  # the state at the last jaw contact = the release state
                self.release_pos = d.xpos[sim.ball_body].copy()
                self.release_vel = d.qvel[sim.ball_v:sim.ball_v + 3].copy()
            if sim._touches_table():
                return "landed" if self.off_jaws_ms >= RELEASE_MS else "dropped_on_table"
        return None

    def step(self, action):
        """Control phase (step_count < steps): the action moves the goals. Flight phase: the last
        goals are held and the action is ignored, in ordinary-sized steps until the ball lands or
        FLIGHT_STEPS pass. (Until 2026-11-19 the flight ran inside ONE step: with many envs in
        lockstep every env waited for that long step; 30 envs ran at ~6x one env.)"""
        action = np.clip(np.asarray(action, float), -1, 1)
        reward = 0.0
        if self.step_count < self.steps:
            self.goal_counts = np.clip(self.goal_counts + action[:3] * MAX_DELTA_COUNTS, self.low, self.high)
            if action[3] > 0 and self.seat == "grip":
                self.opened = True
            pose = {**self.start, **{k: int(round(c)) for k, c in zip(ARM, self.goal_counts)}}
            pose[6] = OPEN_GOAL_COUNT if self.opened else self.gripper_count
            self.command = counts_to_angles(pose, calibrated=True)
            reward = -ACTION_RATE_PENALTY * float(np.mean((action - self.prev_action) ** 2))
            self.prev_action = action
        self.step_count += 1
        outcome = self._physics(PHYSICS_PER_CONTROL)
        if outcome is None and self.step_count >= self.steps + FLIGHT_STEPS:
            outcome = "no_landing"
        info = {"outcome": outcome}
        if outcome is None:
            return self._observation(), reward, False, False, info
        if outcome == "landed":
            landing = to_ruler(self.data.xpos[self.sim.ball_body][:2])
            distance = float(np.linalg.norm(landing - self.target))
            v = self.release_vel
            angle = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
            flight = float(np.linalg.norm(landing - to_ruler(self.release_pos[:2])))
            info.update(landing=landing, distance=distance, release_angle_deg=angle, flight_m=flight)
            if angle < MIN_RELEASE_ANGLE_DEG or flight < MIN_FLIGHT_M:
                info["outcome"] = "drop"
                shaping = 0.3 * min(flight / MIN_FLIGHT_M, 1.0) * (angle > 0)
                return self._observation(), reward + DROP_REWARD + shaping, True, False, info
            reward += math.exp(-distance / 0.03) + 0.5 * math.exp(-distance / 0.10)
        else:
            reward -= 1.0
        return self._observation(), reward, True, False, info

    def _observation(self):
        d = self.data
        noise = self.rng.normal(0, OBS_NOISE_COUNTS * COUNTS_TO_RAD, 6) if self.randomize else 0
        q = d.qpos[:6] + noise
        return np.concatenate([
            q, d.qvel[1:4] * 0.1,
            (self.goal_counts - 2048) / 1000,
            [float(self.opened), self.step_count / self.steps, (self.target[0] - 0.3) * 10],
        ]).astype(np.float32)
