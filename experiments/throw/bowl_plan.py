"""Throw Step 4a: everything that does not touch the bus (plans/throw.md, LAB_NOTES "Step 4a").

v7a seed 2, unchanged, throws into the rice bowl at pre-registered positions (config.THROW_BOWL_SESSION),
aimed by pan (sim/throw_bowl.py).
- PinnedController: rl_real_plan.Controller with the pan reading pinned to the start pose's pan. The
  policy was trained with the pan at THROW_STRAIGHT_PAN_COUNT; a turned pan would be an observation it
  never saw. Physically nothing changes with the pan (gravity is vertical). The real pan is still read,
  logged and screened.
- BowlStepCheck: the per-step check of the real loop (the env's rule, gripper geometry): gripper
  >= MIN_CLEARANCE_M over the table and >= rim + MIN_CLEARANCE_M over the bowl's footprint, with the
  pan at the aimed count.
- screen_bowl_path: the whole-arm screen (F3 style, all arm meshes, every 10 counts) with the bowl
  instead of the tray. Used for every slow move, pan moves included, before torque on.
- The frozen forecast: per throw, the aim, the nominal CPU-sim throw (screened at the aimed pan with
  the bowl), and the predicted in-bowl share (bowl_check.enters) under randomization without ball
  noise and under the calibrated 0.125 g noise, on seeds not used to choose the aim table.

Write the forecast (refuses to overwrite), from the repo root:
    .venv/bin/python -m experiments.throw.bowl_plan
then put its sha256 in config.THROW_BOWL_SESSION["forecast_sha256"].
"""

import hashlib
import json
import math
import multiprocessing as mp

import numpy as np

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.bowl_check import _run as bowl_episodes
from experiments.throw.bowl_check import enters
from experiments.throw.f3_plan import PATH_SPACING, _set_pose, table_clearance
from experiments.throw.rl_real_plan import Controller, nominal_throw, ruler_x
from sim.arm import load_limits
from sim.throw_bowl import aim, bowl_clear_m, lowest_over_bowl, policy_target_cm
from sim.throw_env import ARM, ThrowEnv, v7_start
from sim.throw_model import counts_to_angles
from sim.throw_sim import OPEN_GOAL_COUNT
from so101.session import LIMIT_MARGIN

SESSION = config.THROW_BOWL_SESSION
FORECAST = SESSION["dir"] / "forecast.json"
POLICY = SESSION["policy"]
PREDICT_EPISODES = 40          # per target and noise kind
PREDICT_SEED = 120_000         # disjoint from bowl_check.py's seeds (70_000+, 80_000+)


def make_env(randomize=False, ball_noise=None):
    """Session 3's env: v7 start (wrist 2800), fine cup, zone mount rule."""
    return ThrowEnv(seat="cup", randomize=randomize, cup_collision="fine", start=v7_start(),
                    ball_noise=ball_noise, mount_rule=config.THROW_RL_MOUNT_RULE_V6)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def session_throws():
    """The pre-registered throws: [{name, x_cm, y_cm, pan_count, angle_deg, line_cm, target_cm}]."""
    throws = []
    for k, (x, y) in enumerate(SESSION["bowls_cm"]):
        a = aim(x, y)
        throws.append({"name": f"throw{k:02d}", "x_cm": x, "y_cm": y, **a,
                       "target_cm": round(policy_target_cm(a["line_cm"]), 2)})
    return throws


class PinnedController(Controller):
    """The policy sees the pan at the start pose's count, whatever the real pan reads."""

    def observation(self, counts, speeds):
        return super().observation({**counts, 1: self.start[1]}, speeds)


class BowlStepCheck:
    """The env's per-step rule with the bowl instead of the tray, at the aimed pan (~3 ms per pose)."""

    def __init__(self, env, bowl_cm, pan_count):
        import mujoco
        self.mujoco = mujoco
        self.model, self.data = env.model, mujoco.MjData(env.model)
        self.clearance = env.sim.clearance
        self.start = {**env.start, 1: pan_count}
        self.bowl_cm = bowl_cm

    def pose(self, counts):
        """None if the pose ({motor 1..6: counts}) clears table and bowl, else the failure name."""
        m, d = self.model, self.data
        d.qpos[:6] = np.clip(counts_to_angles(counts, calibrated=True), m.jnt_range[:6, 0], m.jnt_range[:6, 1])
        self.mujoco.mj_kinematics(m, d)
        points = np.concatenate([local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                                 for g, local in zip(self.clearance.geoms, self.clearance.points)])
        if points[:, 2].min() < config.MIN_CLEARANCE_M:
            return "clearance"
        if lowest_over_bowl(points, self.bowl_cm) < bowl_clear_m():
            return "bowl_clearance"
        return None

    def goal(self, previous, new):
        """The new goal (motors 2-4) and the midpoint from the previous one, pan at the aim, roll at
        the start pose, gripper open (as rl_real_plan.StepCheck.goal)."""
        for f in (0.5, 1.0):
            point = [round((1 - f) * a + f * b) for a, b in zip(previous, new)]
            problem = self.pose({**self.start, **dict(zip(ARM, point)), 6: OPEN_GOAL_COUNT})
            if problem:
                return f"{problem} at {'midpoint' if f < 1 else 'goal'} {point}"
        return None


def bowl_clearance_whole_arm(pose, bowl_cm):
    """Lowest point (m) of ANY arm mesh above the bowl's footprint, or inf."""
    model, data, points = _set_pose(pose)
    lowest = math.inf
    for g, p in points.items():
        world = p @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        lowest = min(lowest, lowest_over_bowl(world, bowl_cm))
    return lowest


def screen_bowl_path(a, b, label, bowls_cm):
    """Straight path a -> b ({motor 1..6: counts}), every PATH_SPACING counts: calibrated ranges,
    gripper over the table, whole arm over each bowl in bowls_cm (all places the bowl may be during
    this move). Returns (lowest table m, lowest over a bowl m, problems)."""
    limits = load_limits()
    motors = range(1, 7)
    a_arr = np.array([a[m] for m in motors], float)
    b_arr = np.array([b[m] for m in motors], float)
    n = max(2, math.ceil(np.max(np.abs(b_arr - a_arr)) / PATH_SPACING) + 1)
    problems, table, bowl = [], math.inf, math.inf
    for f in np.linspace(0, 1, n):
        point = dict(zip(motors, np.round((1 - f) * a_arr + f * b_arr).astype(int).tolist()))
        for motor in range(1, 6):
            lo, hi = limits[motor]
            if not lo + LIMIT_MARGIN <= point[motor] <= hi - LIMIT_MARGIN:
                problems.append(f"{label}: motor {motor} = {point[motor]} outside calibrated range")
        if point[6] > config.THROW_GRIPPER_MAX_GOAL:
            problems.append(f"{label}: gripper = {point[6]} past the strip stop")
        table = min(table, table_clearance(point))
        for b_cm in bowls_cm:
            bowl = min(bowl, bowl_clearance_whole_arm(point, b_cm))
    if table < config.MIN_CLEARANCE_M:
        problems.append(f"{label}: gripper comes to {table * 100:.1f} cm of the table "
                        f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm)")
    if bowl < bowl_clear_m():
        problems.append(f"{label}: arm comes to {bowl * 100:.1f} cm above the table over the bowl "
                        f"(minimum {bowl_clear_m() * 100:.1f} cm: rim + clearance)")
    return table, bowl, sorted(set(problems))


def screen_throw(start, pan_count, goals, bowl_cm):
    """The nominal goal sequence at the aimed pan, whole arm, with the bowl in place."""
    pose = {**start, 1: pan_count, 6: OPEN_GOAL_COUNT}
    table, bowl, problems = math.inf, math.inf, []
    previous = pose
    for k, goal in enumerate(goals):
        current = {**pose, **dict(zip(ARM, goal))}
        t, b, found = screen_bowl_path(previous, current, f"step {k}", [bowl_cm])
        table, bowl, problems = min(table, t), min(bowl, b), problems + found
        previous = current
    return {"table_m": table, "bowl_m": bowl, "problems": problems}


def _predict(target_cm):
    """In-bowl rows for one target: PREDICT_EPISODES randomized without and with ball noise."""
    jobs = [(kind, PREDICT_SEED + base + 100 * int(round(target_cm * 10)) + i, target_cm)
            for kind, base in (("rand", 0), ("gate", 5_000_000)) for i in range(PREDICT_EPISODES)]
    return target_cm, bowl_episodes(jobs)


def write_forecast():
    throws = session_throws()
    env, policy = make_env(), NumpyPolicy(POLICY)
    targets = sorted({t["target_cm"] for t in throws})
    with mp.Pool(min(4, len(targets))) as pool:   # ~0.6 GB per process
        rows = dict(pool.map(_predict, targets))
    previous_pan = env.start[1]
    for t in throws:
        nominal = nominal_throw(env, policy, ruler_x(t["target_cm"]))
        t["nominal"] = {k: nominal.get(k) for k in ("outcome", "steps", "landing_ruler_m", "release_angle_deg")}
        t["goals"] = nominal["goals"]
        t["screen"] = screen_throw(env.start, t["pan_count"], nominal["goals"], (t["x_cm"], t["y_cm"]))
        _, _, pan_problems = screen_bowl_path({**env.start, 1: previous_pan, 6: OPEN_GOAL_COUNT},
                                              {**env.start, 1: t["pan_count"], 6: OPEN_GOAL_COUNT},
                                              "pan move", [(t["x_cm"], t["y_cm"])])
        t["screen"]["problems"] += pan_problems
        previous_pan = t["pan_count"]
        eps = rows[t["target_cm"]]
        pred = {}
        for kind in ("rand", "gate"):
            mine = [r for r in eps if r["kind"] == kind]
            pred[kind] = {"in_share": float(np.mean([enters(r, t["line_cm"]) for r in mine])),
                          "outcomes": {o: sum(r["outcome"] == o for r in mine) for o in sorted({r["outcome"] for r in mine})}}
        landed_steps = [r["steps"] for r in eps if r["outcome"] == "landed"]
        t["policy_steps"] = min(env.steps, int(math.ceil(np.percentile(landed_steps, 90))))
        t["prediction"] = pred
        print(f"{t['name']}: bowl ({t['x_cm']}, {t['y_cm']}) cm -> pan {t['pan_count']} ({t['angle_deg']:+.1f} deg), "
              f"line {t['line_cm']:.1f}, target {t['target_cm']}; in-bowl rand {pred['rand']['in_share']:.0%}, "
              f"0.125 g {pred['gate']['in_share']:.0%}; steps {t['policy_steps']}; table >= "
              f"{t['screen']['table_m'] * 100:.1f} cm, over bowl >= {t['screen']['bowl_m'] * 100:.1f} cm"
              + (f"\n   PROBLEMS: {t['screen']['problems']}" if t["screen"]["problems"] else ""))
    forecast = {
        "what": "Step 4a: v7a seed 2 aimed by pan at a rice bowl. Nominal CPU-sim throw per throw (fine cup, "
                "no randomization), screened at the aimed pan with the bowl; in-bowl shares from "
                f"{PREDICT_EPISODES} randomized episodes per target without and with the 0.125 g ball noise "
                "(rim-plane entry rule, experiments/throw/bowl_check.enters; rice bounce-out not modelled).",
        "policy": str(POLICY.relative_to(config.ROOT)), "policy_sha256": sha256(POLICY),
        "start": env.start, "bowl": {"inner_m": config.THROW_BOWL_INNER_M, "wall_m": config.THROW_BOWL_WALL_M,
                                     "rim_m": config.THROW_BOWL_RIM_M, "rice_m": config.THROW_BOWL_RICE_M},
        "aim_table": config.THROW_BOWL_AIM_TABLE, "throws": throws,
        "predicted_in_of_10": {k: float(sum(t["prediction"][k]["in_share"] for t in throws)) for k in ("rand", "gate")},
    }
    print("Predicted in-bowl over the throws:", forecast["predicted_in_of_10"])
    FORECAST.parent.mkdir(parents=True, exist_ok=True)
    with open(FORECAST, "x") as f:   # never overwrite a frozen forecast
        json.dump(forecast, f, indent=1)
    print(f"Wrote {FORECAST}\nsha256 {sha256(FORECAST)}  -> config.THROW_BOWL_SESSION['forecast_sha256']")


def load_forecast():
    """The frozen forecast. Refuses a missing sha256, another file, or another policy or session."""
    if SESSION["forecast_sha256"] is None:
        raise SystemExit("config.THROW_BOWL_SESSION['forecast_sha256'] is not set: freeze the forecast first.")
    if sha256(FORECAST) != SESSION["forecast_sha256"]:
        raise SystemExit(f"{FORECAST} is not the pre-registered file (sha256 differs).")
    forecast = json.loads(FORECAST.read_text())
    if sha256(POLICY) != forecast["policy_sha256"]:
        raise SystemExit(f"{POLICY} is not the policy the forecast was made with.")
    if [(t["x_cm"], t["y_cm"]) for t in forecast["throws"]] != [tuple(b) for b in SESSION["bowls_cm"]]:
        raise SystemExit("The session's bowl positions differ from the forecast's.")
    return forecast


if __name__ == "__main__":
    write_forecast()
