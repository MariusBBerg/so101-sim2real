"""Throw RL on the real arm: everything that does not touch the bus.

- Controller: the policy side of one throw, step for step as ThrowEnv(seat="cup"). It builds the
  18-value observation from real readings (counts, PRESENT_SPEED) and moves the goals with the
  env's rule. tests/test_throw_rl_real.py checks it against ThrowEnv._observation() on sim rollouts.
- StepCheck: the per-step safety check of the real loop, the env's own rule (sim/throw_tray.py
  arm_clear: gripper >= MIN_CLEARANCE_M over the table, rim + MIN_CLEARANCE_M over the tray).
- The frozen forecast: the policy in the nominal CPU sim (fine cup, no randomization) for each
  pre-registered target: landing, the step it lands at, and its goal sequence, screened with the
  F3 whole-arm screen (experiments/throw/f3_plan.py).

Sessions (config.THROW_RL_REAL_SESSIONS, active: config.THROW_RL_REAL_SESSION): 1 = v4 policy, pre-
registered GO test (FAIL); 2 = v5 seed 2 at the level start, a descriptive check of the ball-noise
model. Session 2's forecast also holds each target's predicted hit share under the calibrated noise
(THROW_RL_REAL_PREDICT_EPISODES randomized + noisy sim episodes) and sets the policy steps from them.

Write the active session's forecast (refuses to overwrite), from the repo root:
    .venv/bin/python -m experiments.throw.rl_real_plan
then put its sha256 in the session's "forecast_sha256".

Velocity (plans/throw.md TODO, notes/throw_sim_to_real_gaps.md 1.A.1): the sim observes
d.qvel[1:4] * 0.1 in rad/s. The real arm gives PRESENT_SPEED in counts/s, sign as the count
(checked on F1 data: slope ~0.85 against the finite difference, the register lags), and the
calibrated mapping has sign +1 on every motor, so qvel = PRESENT_SPEED * COUNTS_TO_RAD.
NOT reach_real.py's speed / 3.0 (another env's scaling).
"""

import hashlib
import json
import math

import mujoco
import numpy as np

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.f3_plan import screen_path
from sim.arm import COUNTS_TO_RAD
from sim.throw_env import ARM, MAX_DELTA_COUNTS, TARGET_X, ThrowEnv, v5_start, v7_start
from sim.throw_model import counts_to_angles
from sim.throw_sim import OPEN_GOAL_COUNT
from sim.throw_tray import arm_clear

SESSION = config.THROW_RL_REAL_SESSIONS[config.THROW_RL_REAL_SESSION]
FORECAST = SESSION["dir"] / "forecast.json"
POLICY = SESSION["policy"]


def ruler_x(cm_from_edge):
    """Target in cm from the base's front edge -> the env's ruler-frame x (m, sim origin)."""
    return cm_from_edge / 100 + config.THROW_F3_EDGE_X


def session_start():
    return {"v5": v5_start, "v7": v7_start}[SESSION["start"]]() if SESSION["start"] in ("v5", "v7") else None


def make_env(randomize=False, ball_noise=None):
    """The env the policy was gated in (the session's start pose); default without randomization:
    start pose, goal limits, kinematics."""
    return ThrowEnv(seat="cup", randomize=randomize, cup_collision="fine", start=session_start(),
                    ball_noise=ball_noise)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Controller:
    """One throw, step for step as ThrowEnv(seat="cup").step / _observation."""

    def __init__(self, env, policy):
        self.policy = policy
        self.start = dict(env.start)
        self.low, self.high, self.steps = env.low, env.high, env.steps

    def reset(self, target_x):
        self.target_x = target_x
        self.goal = np.array([self.start[m] for m in ARM], float)  # float, as env.goal_counts
        self.k = 0
        self.last_action = np.zeros(3)

    def observation(self, counts, speeds):
        """counts: {motor 1..6: count} read now. speeds: PRESENT_SPEED of motors 2, 3, 4 (counts/s)."""
        q = counts_to_angles(counts, calibrated=True)
        qvel = np.asarray(speeds, float) * COUNTS_TO_RAD
        centre, half = (TARGET_X[0] + TARGET_X[1]) / 2, (TARGET_X[1] - TARGET_X[0]) / 2
        return np.concatenate([
            q, qvel * 0.1,
            (self.goal - 2048) / 1000,
            [1.0, self.k / self.steps, (self.target_x - centre) / half],  # cup: "opened" from the start
            self.last_action,
        ]).astype(np.float32)

    def step(self, counts, speeds):
        """Returns (observation, action (3), new goal counts for motors 2-4 as written)."""
        obs = self.observation(counts, speeds)
        action, _ = self.policy.predict(obs, deterministic=True)
        action = np.clip(np.asarray(action, float)[:3], -1, 1)
        self.goal = np.clip(self.goal + action * MAX_DELTA_COUNTS, self.low, self.high)
        self.last_action = action
        self.k += 1
        return obs, action, [int(round(c)) for c in self.goal]  # the env rounds the same way


class StepCheck:
    """The env's clearance rule (arm_clear) for a pose in counts, ~3 ms per pose."""

    def __init__(self, env):
        self.model, self.data = env.model, mujoco.MjData(env.model)
        self.clearance = env.sim.clearance
        self.start = dict(env.start)

    def pose(self, counts):
        """None if the pose ({motor 1..6: counts}) clears table and tray, else the failure name."""
        m, d = self.model, self.data
        d.qpos[:6] = np.clip(counts_to_angles(counts, calibrated=True), m.jnt_range[:6, 0], m.jnt_range[:6, 1])
        mujoco.mj_kinematics(m, d)
        return arm_clear(self.clearance, d)

    def goal(self, previous, new):
        """The new goal (motors 2-4) and the midpoint from the previous one, with pan and roll at
        the start pose and the gripper open (the commanded pose, as the env's _goal_clear)."""
        for f in (0.5, 1.0):
            point = [round((1 - f) * a + f * b) for a, b in zip(previous, new)]
            pose = {**self.start, **dict(zip(ARM, point)), 6: OPEN_GOAL_COUNT}
            problem = self.pose(pose)
            if problem:
                return f"{problem} at {'midpoint' if f < 1 else 'goal'} {point}"
        return None


def nominal_throw(env, policy, target_x):
    """The policy in the nominal sim. Returns the outcome and the goal written at every step."""
    obs, _ = env.reset(options={"target_x": target_x})
    goals = []
    while True:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(np.r_[action, 0.0])
        goals.append([int(round(c)) for c in env.goal_counts])
        if done:
            break
    out = {"target_x": target_x, "outcome": info["outcome"], "steps": len(goals),
           "left_seat_ms": env.left_seat_tick, "goals": goals}
    if info["outcome"] == "landed":
        out.update(landing_ruler_m=info["landing"].tolist(), distance_m=info["distance"],
                   release_angle_deg=info["release_angle_deg"])
    return out


def screen_nominal(start, goals):
    """F3's whole-arm screen (table + tray, every 10 counts) along the nominal goal sequence."""
    pose = {**start, 6: OPEN_GOAL_COUNT}
    table, tray, problems = math.inf, math.inf, []
    previous = pose
    for k, goal in enumerate(goals):
        current = {**pose, **dict(zip(ARM, goal))}
        t, r, found = screen_path(previous, current, f"step {k}")
        table, tray, problems = min(table, t), min(tray, r), problems + found
        previous = current
    return {"table_m": table, "tray_m": tray, "problems": problems}


def load_forecast():
    """The frozen forecast. Refuses a missing sha256, another file, or another policy file."""
    expected = SESSION["forecast_sha256"]
    if expected is None:
        raise SystemExit("The session's forecast_sha256 is not set: freeze the forecast first.")
    if sha256(FORECAST) != expected:
        raise SystemExit(f"{FORECAST} is not the pre-registered file (sha256 differs).")
    forecast = json.loads(FORECAST.read_text())
    if sha256(POLICY) != forecast["policy_sha256"]:
        raise SystemExit(f"{POLICY} is not the policy the forecast was made with.")
    if forecast["targets_cm"] != list(SESSION["targets_cm"]):
        raise SystemExit("The session's targets differ from the forecast's targets.")
    return forecast


def _predict(args):
    """Randomized sim episodes under the calibrated ball noise for one target (session 2)."""
    cm, episodes = args
    env, policy = make_env(randomize=True, ball_noise=config.THROW_RL_BALL_NOISE), NumpyPolicy(POLICY)
    rows = []
    for i in range(episodes):
        obs, _ = env.reset(seed=95_000 + 100 * cm + i, options={"target_x": ruler_x(cm)})
        steps = 0
        while True:
            obs, _, done, _, info = env.step(np.r_[policy.predict(obs)[0], 0.0])
            steps += 1
            if done:
                break
        rows.append({"outcome": info["outcome"], "steps": steps,
                     "landing_cm": None if "landing" not in info else (info["landing"][0] - config.THROW_F3_EDGE_X) * 100,
                     "hit": info["outcome"] == "landed" and info["distance"] <= config.THROW_RL_REAL_HIT_CM / 100})
    landed = [r for r in rows if r["outcome"] == "landed"]
    return cm, {"episodes": episodes, "hit_share": float(np.mean([r["hit"] for r in rows])),
                "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})},
                "landing_median_cm": float(np.median([r["landing_cm"] for r in landed])) if landed else None,
                "landed_steps_p90": int(math.ceil(np.percentile([r["steps"] for r in landed], 90))) if landed else None}


def write_forecast():
    env, policy = make_env(), NumpyPolicy(POLICY)
    targets = sorted(set(SESSION["targets_cm"]))
    predictions = {}
    if config.THROW_RL_REAL_SESSION >= 2:
        from multiprocessing import Pool
        with Pool(len(targets)) as pool:
            predictions = dict(pool.map(_predict, [(cm, config.THROW_RL_REAL_PREDICT_EPISODES) for cm in targets]))
    throws = {}
    for cm in targets:
        throw = nominal_throw(env, policy, ruler_x(cm))
        throw["screen"] = screen_nominal(env.start, throw["goals"])
        if cm in predictions:
            # Session 2: act until 90 % of the noisy landed throws have landed (the nominal throw may
            # not land at all: without noise the ball can stay in the cup, LAB_NOTES v5 result).
            throw["nominal_steps"] = throw["steps"]
            throw["steps"] = min(env.steps, predictions[cm]["landed_steps_p90"] or env.steps)
            throw["prediction"] = predictions[cm]
            print(f"{cm} cm under 0.125 g: hits {predictions[cm]['hit_share']:.0%}, {predictions[cm]['outcomes']}, "
                  f"landing median {predictions[cm]['landing_median_cm']}, policy steps {throw['steps']}")
        throws[str(cm)] = throw
        landing = throw.get("landing_ruler_m")
        print(f"{cm} cm: {throw['outcome']}, "
              + (f"lands at {(landing[0] - config.THROW_F3_EDGE_X) * 100:.1f} cm, y {landing[1] * 100:+.1f} cm, "
                 if landing else "")
              + f"{throw['steps']} steps, gripper >= {throw['screen']['table_m'] * 100:.1f} cm over the "
              f"table, arm >= {throw['screen']['tray_m'] * 100:.1f} cm over the tray"
              + (f"\n   PROBLEMS: {throw['screen']['problems']}" if throw["screen"]["problems"] else ""))
    forecast = {
        "what": "Nominal CPU-sim throws (fine cup, no randomization) of the real-arm policy, per target. "
                "Spread under randomization: policies/gpu_throw/gate.json (300/300 within 3 cm).",
        "policy": str(POLICY.relative_to(config.ROOT)), "policy_sha256": sha256(POLICY),
        "session": config.THROW_RL_REAL_SESSION, "start": env.start, "open_goal_count": OPEN_GOAL_COUNT,
        "targets_cm": list(SESSION["targets_cm"]), "edge_x_m": config.THROW_F3_EDGE_X,
        "throws": throws,
    }
    if predictions:
        shares = [predictions[cm]["hit_share"] for cm in SESSION["targets_cm"]]
        forecast["predicted_hits_of_10"] = float(sum(shares))
        forecast["ball_noise"] = config.THROW_RL_BALL_NOISE
        print(f"Predicted hits over the {len(shares)} throws: {sum(shares):.1f}")
    FORECAST.parent.mkdir(parents=True, exist_ok=True)
    with open(FORECAST, "x") as f:  # never overwrite a frozen forecast
        json.dump(forecast, f, indent=1)
    print(f"Wrote {FORECAST}\nsha256 {sha256(FORECAST)}  -> the session's forecast_sha256 in config")


if __name__ == "__main__":
    write_forecast()
