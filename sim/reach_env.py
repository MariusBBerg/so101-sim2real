"""Stage 3: fast reaching as a Gymnasium env (plans/stage3_reach.md).

Gymnasium is only the interface (reset/step) that RL libraries expect; MuJoCo does the physics.

Task: move the gripper tip (site "gripperframe") to a target point within 1 s, then stay
within 1 cm until 2 s. The policy sends absolute joint goals at 30 Hz, like teleop.

Two actuator variants, everything else identical:
  "stock":  Menagerie's position actuators, goals act immediately (no delay).
  "fitted": servo model v2 (sim/servo_v2.py) on every joint: profiled reference, load-dependent
            friction, NO pure delay (exp 11: v2 wins streamed goals 12/12, best lag 0-4 ms).
            Was v1 (sim/fitted_servo.py) + 74 ms delay until exp 9 change 8.

Observation (float32, 26 values):
  q of the 4 actuated joints (rad), their speeds (rad/s, divided by 3),
  the last 3 goals sent (rad, 12 values: with v2 the servo's internal reference lags the goal,
  so the policy needs to know what it commanded), target xyz (m), target minus tip xyz (m, tip from forward
  kinematics of q, which the real arm can compute the same way).
Action: 4 values in [-1, 1]. "absolute": mapped linearly to config.REACH_GOAL_BOX (original exp 9;
the trained policy chattered, exp 11). "delta": goal += action * REACH_DELTA_MAX_DEG, clipped to
the box (exp 9 change 5). The reward's action-rate term then penalizes changes in goal speed.

Reward per step (all positive, so ending an episode early never pays):
  1 - tanh(d / 0.15)          coarse: pulls from far away
  + 0.5 * (1 - tanh(d / 0.015)) fine: gradient inside the last few cm
  - 0.1 * mean((a - a_prev)^2)  discourages jerky goal changes (real-arm safety)
Safety stop, ends the episode with -20: the table (z = 0) is touched, or the gripper's lowest
point (sim/clearance.py, the real-arm rule) drops below config.MIN_CLEARANCE_M, either in the
actual pose or in the commanded goal pose (the real check screens goals; sag puts the actual
pose below the goal). Same constraint as the real eval (exp 9 change 7).
"""

import math

import gymnasium as gym
import mujoco
import numpy as np

import config
from sim.clearance import clearance_for
from sim.fitted_servo import MODEL_PATH
from sim.servo_v2 import ArmServos as ArmServosV2

ACTUATED = 4                   # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex
HISTORY = 3                    # past goals in the observation (3 x 33 ms > 110 ms max delay)
COUNTS_TO_RAD = 2 * math.pi / 4096
TABLE_PENALTY = 20.0


def build_model():
    """Menagerie arm + a table plane at z = 0 (the bottom of the base, as in sim/clearance.py)."""
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01])
    spec.option.timestep = 1.0 / (config.REACH_CONTROL_HZ * config.REACH_PHYSICS_STEPS)
    return spec.compile()


def tip_position(model, data, q_arm):
    """Forward kinematics: tip xyz for 4 arm angles (rad). Overwrites data.qpos."""
    data.qpos[:ACTUATED] = q_arm
    data.qpos[ACTUATED:6] = np.radians(config.REACH_HOLD_ROLL_GRIPPER)
    mujoco.mj_kinematics(model, data)
    return data.site("gripperframe").xpos.copy()


def lowest_point(model, data, q_arm):
    """Gripper's lowest point (m) for 4 arm angles, roll/gripper held. Overwrites data.qpos."""
    tip_position(model, data, q_arm)  # runs the kinematics
    return clearance_for(model).lowest(data)


def sample_target(model, data, rng, start_tip):
    """Random joint config in REACH_TARGET_BOX whose tip is in the target region and whose
    gripper passes the real-arm clearance rule (exp 9 change 6, not tip height: the jaw and
    wrist can hang below the tip). Sampled in joint space, so the targets are reachable by
    construction (not uniform in xyz)."""
    box = np.radians(config.REACH_TARGET_BOX)
    while True:
        q = rng.uniform(box[:, 0], box[:, 1])
        tip = tip_position(model, data, q)
        radius = math.hypot(tip[0], tip[1])
        if tip[2] > config.REACH_TARGET_MAX_Z:
            continue
        if not (config.REACH_TARGET_RADIUS[0] <= radius <= config.REACH_TARGET_RADIUS[1]):
            continue
        if np.linalg.norm(tip - start_tip) < config.REACH_TARGET_MIN_MOVE:
            continue
        if lowest_point(model, data, q) < config.MIN_CLEARANCE_M:
            continue
        return tip, q


def touches_table(model, data):
    table = model.geom("table").id
    for i in range(data.ncon):
        if table in (data.contact[i].geom1, data.contact[i].geom2):
            return True
    return False


def eval_targets(n=20, seed=config.REACH_EVAL_SEED):
    """The fixed target set for real-arm trials. Same seed -> same targets for both variants."""
    env = ReachEnv(actuator="stock", randomize=False)
    rng = np.random.default_rng(seed)
    ready = tip_position(env.model, env.data, np.radians(config.REACH_READY_POSE))
    return [sample_target(env.model, env.data, rng, ready)[0] for _ in range(n)]


class ReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, actuator, randomize, action="absolute"):
        # action defaults to "absolute" only so the original exp 9 policy (seed 0) still loads.
        if actuator not in ("stock", "fitted"):
            raise ValueError(f"Unknown actuator: {actuator}")
        if action not in ("absolute", "delta"):
            raise ValueError(f"Unknown action mode: {action}")
        self.action_mode = action
        self.delta_max = np.radians(config.REACH_DELTA_MAX_DEG)
        self.actuator = actuator
        self.randomize = randomize
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.delay_ticks = 0
        if actuator == "fitted":
            # Sets the solver, armature and friction constraint for v2 (see sim/servo_v2.py).
            self.servos = ArmServosV2(self.model, range(6), config.REACH_P_GAIN)
        else:
            self.servos = None
            # Menagerie's gains were derived for P = 16 (see so101.xml); scale like exp 1.
            for j in range(6):
                kp = self.model.actuator_gainprm[j, 0] * config.REACH_P_GAIN / 16
                self.model.actuator_gainprm[j, 0] = kp
                self.model.actuator_biasprm[j, 1] = -kp

        box = np.radians(config.REACH_GOAL_BOX)
        self.goal_low, self.goal_high = box[:, 0], box[:, 1]
        self.hold = np.radians(config.REACH_HOLD_ROLL_GRIPPER)
        self.steps_per_episode = round(config.REACH_EPISODE_S * config.REACH_CONTROL_HZ)
        self.success_from_step = round(config.REACH_SUCCESS_FROM_S * config.REACH_CONTROL_HZ)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACTUATED,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (26,), np.float32)
        self.scratch = mujoco.MjData(self.model)  # for forward kinematics without touching data

    # ---- actuation ----

    def _run(self, goal6, physics_steps):
        """Send goal6 and simulate physics_steps ticks. Fitted: the previous goal stays active
        for the first delay_ticks ticks (timing randomization, exp 9 change 8; 0 without it).
        v2 needs update_pose and torque exactly once per tick (its reference advances per call)."""
        for tick in range(physics_steps):
            if self.servos is None:
                self.data.ctrl[:] = goal6
            else:
                active = self.active_goal if tick < self.delay_ticks else goal6
                self.servos.update_pose(self.model, self.data)  # load-dependent friction
                self.data.ctrl[self.servos.actuators] = self.servos.torque(
                    active, self.data.qpos[:6], self.data.qvel[:6])
            mujoco.mj_step(self.model, self.data)
        self.active_goal = goal6.copy()

    # ---- gym API ----

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)

        if self.servos is not None:
            if self.randomize:  # ranges and their justification: config.REACH_RAND_*, exp 9 change 8
                delay_s = rng.uniform(*config.REACH_RAND_DELAY_S)
                self.servos.friction_scale = rng.uniform(*config.REACH_RAND_FRICTION, size=6)
                self.servos.p_gain = config.REACH_P_GAIN * rng.uniform(*config.REACH_RAND_STIFFNESS, size=6)
            else:
                delay_s = 0.0
                self.servos.friction_scale = np.ones(6)
                self.servos.p_gain = np.full(6, float(config.REACH_P_GAIN))
            self.delay_ticks = round(delay_s / self.model.opt.timestep)

        if options and "start" in options:  # explicit start (rad), e.g. a real reading
            start = np.asarray(options["start"], dtype=float)
        else:
            start = np.radians(config.REACH_READY_POSE) + rng.uniform(
                -1, 1, ACTUATED) * np.radians(config.REACH_START_NOISE)
        if lowest_point(self.model, self.scratch, start) < config.MIN_CLEARANCE_M:
            raise RuntimeError("Start pose breaks the clearance rule: raise REACH_READY_POSE")
        start_tip = tip_position(self.model, self.scratch, start)
        if options and "target" in options:
            self.target = np.asarray(options["target"], dtype=float)
            self.target_q = None
        else:
            self.target, self.target_q = sample_target(self.model, self.scratch, rng, start_tip)

        # Start at the ready pose and hold it for 0.5 s, so gravity sag has settled
        # (the real arm is moved to the ready pose and held before a trial starts).
        self.data.qpos[:ACTUATED] = start
        self.data.qpos[ACTUATED:6] = self.hold
        goal6 = np.concatenate([start, self.hold])
        self.active_goal = goal6.copy()
        mujoco.mj_forward(self.model, self.data)
        if self.servos is not None:
            self.servos.reset(goal6)  # v2 reference at rest at the start goal
        for _ in range(round(0.5 * config.REACH_CONTROL_HZ)):
            self._run(goal6, config.REACH_PHYSICS_STEPS)
        self.data.time = 0.0

        self.goal_history = [start.copy() for _ in range(HISTORY)]
        self.goal = start.copy()
        self.prev_action = self.action_for_goal(start)
        self.step_count = 0
        self.in_window = True  # stays True while every step since success_from_step is <= 1 cm
        return self._observation(), {"target": self.target.copy()}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.action_mode == "absolute":
            goal = self.goal_low + (action + 1.0) / 2.0 * (self.goal_high - self.goal_low)
        else:  # delta: change relative to the last goal
            goal = np.clip(self.goal + action * self.delta_max, self.goal_low, self.goal_high)
        self.goal = goal
        self._run(np.concatenate([goal, self.hold]), config.REACH_PHYSICS_STEPS)
        self.goal_history = self.goal_history[1:] + [goal]
        self.step_count += 1

        distance = float(np.linalg.norm(self._tip() - self.target))
        reward = (1 - math.tanh(distance / 0.15)) + 0.5 * (1 - math.tanh(distance / 0.015))
        reward -= 0.1 * float(np.mean((action - self.prev_action) ** 2))
        self.prev_action = action

        touched = touches_table(self.model, self.data)
        mujoco.mj_kinematics(self.model, self.data)  # geometry exactly at the current qpos
        lowest_actual = clearance_for(self.model).lowest(self.data)
        lowest_goal = lowest_point(self.model, self.scratch, goal)
        too_low = min(lowest_actual, lowest_goal) < config.MIN_CLEARANCE_M
        terminated = touched or too_low
        if terminated:
            reward -= TABLE_PENALTY
        if self.step_count >= self.success_from_step and distance > config.REACH_SUCCESS_M:
            self.in_window = False
        truncated = self.step_count >= self.steps_per_episode
        info = {"distance": distance, "touched_table": touched, "too_low": too_low,
                "safety_stop": terminated}
        if terminated or truncated:
            info["is_success"] = (not terminated) and self.in_window
        return self._observation(), reward, terminated, truncated, info

    # ---- helpers ----

    def action_for_goal(self, goal):
        """The action that commands `goal` (delta mode: as close as one step allows)."""
        if self.action_mode == "absolute":
            return 2.0 * (goal - self.goal_low) / (self.goal_high - self.goal_low) - 1.0
        return np.clip((goal - self.goal) / self.delta_max, -1.0, 1.0)

    def _tip(self):
        return self.data.site("gripperframe").xpos.copy()

    def _observation(self):
        q = self.data.qpos[:ACTUATED].copy()
        if self.randomize:
            q += self.np_random.normal(0, config.REACH_RAND_OBS_NOISE_COUNTS * COUNTS_TO_RAD, ACTUATED)
        tip = tip_position(self.model, self.scratch, q)  # from (noisy) readings, like the real arm
        return np.concatenate([
            q,
            self.data.qvel[:ACTUATED] / 3.0,
            np.concatenate(self.goal_history),
            self.target,
            self.target - tip,
        ]).astype(np.float32)
