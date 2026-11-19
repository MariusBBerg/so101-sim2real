"""Throw F3c, design = f3b_design.py with the fixes F3b found (LAB_NOTES Throw F3b result):
the stage-3 CALIBRATED mapping in every simulation, pan at config.THROW_STRAIGHT_PAN_COUNT (the
ruler's centre line), landing / rim / tray limits in the ruler frame (f3_plan.to_ruler), and one
more perturbation: wrist calibration +-2 deg (the jaw's tilt decides where a resting ball rolls).

Original F3b notes:
Throw F3b, design: find ONE scripted throw in the sim to run on the real arm (sim validation).

F3b = f3_design.py (throw A, which FAILED F3) plus the rules F3 taught (LAB_NOTES Throw F3):
- the ball may touch ONLY the two jaws until it lands: throw A's sim ball fell onto the camera
  mount and rode it, the real one bounced off it;
- it stays >= MOUNT_MARGIN_M from every camera-mount geom (the bracket mesh has no collision in
  the model, so a contact check alone would miss it), in the nominal run and every perturbation;
- landing inside the real flour tray with margin, and the ball clears its near rim;
- a "bouncy contact" perturbation is added to the robustness check;
- the arm's session screen (table + tray, f3_plan.py) must pass.
Unchanged from F3 (docstring below): search space, F1 step limit, throw definition.

Original F3 notes:

Random search over wrist roll, start pose, step of motors 2-4 (<= 1200 counts each, the range F1
validated) and open time. Hard limits: lands 30-65 cm in front of the base axis, |y| <= 5 cm; a real throw (leaves
>= 10 deg upward, >= 20 cm of flight; without this the search found drops, own error);
gripper >= 5 cm above the table during the simulated motion; ball does not touch the arm after
release; start and goal inside the calibrated ranges. Then the robustness check of the best
candidates: landing shift for open time +-10 ms, jaw friction x0.6 / x1.5, servo acceleration
+-5 %, gripper mapping +-2 deg, squeeze +-10 counts. The winner = smallest worst-case shift. Prints it; f3_forecast.py freezes it.

Run from the repo root:  .venv/bin/python -m experiments.throw.f3c_design
"""

import dataclasses
import json
import multiprocessing as mp

import numpy as np

import config
from experiments.throw.f1_plan import LIMIT_MARGIN, nominal_pose
from sim.arm import load_limits
from sim.servo_model_v2 import FITTED
import sim.throw_model as throw_model
import sim.throw_sim as throw_sim
from sim.throw_sim import ThrowSim
from experiments.throw.f3_plan import screen_session, to_ruler

SAMPLES = 12000
SEED = 0
TOP = 20
MAX_STEP = 1200
X_RANGE = (0.24, 0.35)       # world x; the tray is 0.18-0.41 (config): >= 6 cm from both rims
TARGET_X = 0.295             # tray centre
Y_MAX = 0.04                 # tray half width 8.4 cm
MIN_RELEASE_ANGLE_DEG = 10   # a throw, not a drop: the ball leaves upward ...
MIN_FLIGHT_TRAVEL = 0.10     # F3b: 10 cm (F3: 15). Only there to exclude drops; an upward release is the test
SEED_FLIGHT_TRAVEL = 0.05     # F3b: any clean upward throw seeds the local search (F3: 0.12)
LOCAL_ROUNDS = 150            # F3b (F3: 60)
SEEDS = 44                    # F3c (F3b: 22, F3: 9)
ROLLS_DEG = (0, 90, -90)        # 180 = count 4096: outside the roll's 0..4095 range
OUT = config.ROOT / "outputs" / "throw_f3c_design.json"
MOUNT_MARGIN_M = 0.02
JAWS = {"gripper", "moving_jaw_so101_v1"}
RIM_CLEARANCE_M = 0.02        # ball bottom above the near rim when it crosses it


def sample(rng):
    roll = ROLLS_DEG[rng.integers(len(ROLLS_DEG))]
    start_deg = rng.uniform((-90, -80, -60), (20, 60, 90))
    start = nominal_pose(tuple(start_deg))
    start[5] = 2048 + round(roll * 4096 / 360)
    start[1] = config.THROW_STRAIGHT_PAN_COUNT
    step = rng.integers(-MAX_STEP, MAX_STEP + 1, size=3)
    goal = {1: start[1], 2: start[2] + int(step[0]), 3: start[3] + int(step[1]), 4: start[4] + int(step[2])}
    return {"start": start, "goal": goal, "t_open": round(float(rng.uniform(-0.3, 0.3)), 3), "roll": roll}


def in_range(pose):
    limits = load_limits()
    return all(limits[m][0] + LIMIT_MARGIN <= pose[m] <= limits[m][1] - LIMIT_MARGIN for m in (2, 3, 4))


def simulate(c, sim):
    """Run one candidate. Returns the result dict, or None if it is unsafe or not a throw."""
    if not (in_range(c["start"]) and in_range(c["goal"])):
        return None
    if any(abs(c["goal"][m] - c["start"][m]) > MAX_STEP for m in (2, 3, 4)):
        return None
    r = sim.run(c["start"], c["goal"], c["t_open"])
    if not r["ok"] or r["landing"] is None or r["release_velocity"] is None:
        return None
    if r["ball_hit_arm_after_release"] or r["lowest_gripper_m"] < config.MIN_CLEARANCE_M:
        return None
    v, p = r["release_velocity"], r["release_position"]
    r["release_angle_deg"] = float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))))
    r["flight_m"] = float(np.hypot(*(r["landing"] - p[:2])))
    if r["release_angle_deg"] < MIN_RELEASE_ANGLE_DEG:
        return None
    if not clean(r):
        return None
    return r


def clean(r):
    """Only the jaws touched the ball, and it stayed MOUNT_MARGIN_M from the camera mount."""
    return set(r["touched"]) <= JAWS and r["min_mount_distance_m"] >= MOUNT_MARGIN_M


def evaluate(c, sim=None):
    """The hard limits of the final throw. Returns the result or None."""
    r = simulate(c, sim or ThrowSim(calibrated=True))
    if r is None or r["flight_m"] < MIN_FLIGHT_TRAVEL:
        return None
    x, y = to_ruler(r["landing"])
    if not (X_RANGE[0] <= x <= X_RANGE[1] and abs(y) <= Y_MAX):
        return None
    if not clears_rim(c):
        return None
    return r


def clears_rim(c):
    """The ball's bottom is RIM_CLEARANCE_M above the tray's near rim where it crosses it."""
    r = ThrowSim(calibrated=True).run(c["start"], c["goal"], c["t_open"], record=True)
    ball = r["trace"]["ball"].copy()
    ball[:, :2] = to_ruler(ball[:, :2])
    near = config.THROW_F3_TRAY_X[0]
    crossing = np.flatnonzero(ball[:, 0] >= near)
    if not len(crossing):
        return False
    z = ball[crossing[0], 2] - throw_model.BALL_RADIUS
    return bool(z >= config.THROW_F3_TRAY_RIM_M + RIM_CLEARANCE_M)


def miss(r):
    """Distance of the landing from the target, plus a penalty for a short flight."""
    x, y = to_ruler(r["landing"])
    return float(np.hypot(x - TARGET_X, y) + 2 * max(0.0, MIN_FLIGHT_TRAVEL - r["flight_m"]))


def search_chunk(args):
    """Random phase: real throws (upward, >= SEED_FLIGHT_TRAVEL of flight), anywhere."""
    seed, n = args
    rng = np.random.default_rng(seed)
    sim = ThrowSim(calibrated=True)
    hits = []
    for _ in range(n):
        c = sample(rng)
        r = simulate(c, sim)
        if r is not None and r["flight_m"] >= SEED_FLIGHT_TRAVEL:
            hits.append((c, miss(r)))
    return hits


def local_search(args):
    """Hill climbing from one seed: perturb start, step and open time; keep improvements."""
    c, seed = args
    rng = np.random.default_rng(seed)
    sim = ThrowSim(calibrated=True)
    best_r = simulate(c, sim)
    best = miss(best_r)
    scale = 1.0
    for _ in range(LOCAL_ROUNDS):
        trial = {"start": dict(c["start"]), "goal": dict(c["goal"]), "t_open": c["t_open"], "roll": c["roll"]}
        for m in (2, 3, 4):
            shift = int(rng.normal(0, 40 * scale))
            trial["start"][m] += shift
            trial["goal"][m] += shift + int(rng.normal(0, 40 * scale))
        trial["t_open"] = round(c["t_open"] + float(rng.normal(0, 0.02 * scale)), 3)
        r = simulate(trial, sim)
        if r is not None and miss(r) < best:
            c, best, best_r = trial, miss(r), r
        else:
            scale = max(0.2, scale * 0.97)
    return c, best


def robustness(c):
    nominal = ThrowSim(calibrated=True).run(c["start"], c["goal"], c["t_open"])["landing"]
    shifts, dirty = {}, []
    r = ThrowSim(bounce=True, calibrated=True).run(c["start"], c["goal"], c["t_open"])
    shifts["bouncy contact"] = None if r.get("landing") is None else float(np.linalg.norm(r["landing"] - nominal))
    if r.get("landing") is not None and not clean(r):
        dirty.append("bouncy contact")
    variants = {
        "t_open -10 ms": (FITTED, 1.0, -0.010), "t_open +10 ms": (FITTED, 1.0, 0.010),
        "jaw friction x0.6": (FITTED, 0.6, 0.0), "jaw friction x1.5": (FITTED, 1.5, 0.0),
        "acceleration -5 %": (dataclasses.replace(FITTED, acceleration=FITTED.acceleration * 0.95), 1.0, 0.0),
        "acceleration +5 %": (dataclasses.replace(FITTED, acceleration=FITTED.acceleration * 1.05), 1.0, 0.0),
    }
    for name, (params, friction, dt_open) in variants.items():
        r = ThrowSim(params, friction, calibrated=True).run(c["start"], c["goal"], c["t_open"] + dt_open)
        shifts[name] = None if r.get("landing") is None else float(np.linalg.norm(r["landing"] - nominal))
        if r.get("landing") is not None and not clean(r):
            dirty.append(name)
    for name, module, attr, delta in (("gripper mapping -2 deg", throw_model, "GRIPPER_OFFSET_DEG", -2.0),
                                      ("gripper mapping +2 deg", throw_model, "GRIPPER_OFFSET_DEG", 2.0),
                                      ("squeeze -10 counts", throw_sim, "SQUEEZE_COUNT", -10),
                                      ("squeeze +10 counts", throw_sim, "SQUEEZE_COUNT", 10)):
        old = getattr(module, attr)
        setattr(module, attr, old + delta)
        try:
            r = ThrowSim(calibrated=True).run(c["start"], c["goal"], c["t_open"])
        finally:
            setattr(module, attr, old)
        shifts[name] = None if r.get("landing") is None else float(np.linalg.norm(r["landing"] - nominal))
        if r.get("landing") is not None and not clean(r):
            dirty.append(name)
    for delta in (-2.0, 2.0):
        name = f"wrist calibration {delta:+.0f} deg"
        old = throw_model.CALIBRATION_DELTA_DEG
        throw_model.CALIBRATION_DELTA_DEG = [0, 0, 0, delta, 0, 0]
        try:
            r = ThrowSim(calibrated=True).run(c["start"], c["goal"], c["t_open"])
        finally:
            throw_model.CALIBRATION_DELTA_DEG = old
        shifts[name] = None if r.get("landing") is None else float(np.linalg.norm(r["landing"] - nominal))
        if r.get("landing") is not None and not clean(r):
            dirty.append(name)
    worst = max((s if s is not None else np.inf) for s in shifts.values())
    if dirty:  # the ball touches something besides the jaws under a perturbation: fragile
        worst = np.inf
    return {"candidate": c, "landing": nominal.tolist(), "shifts_m": shifts, "worst_m": worst,
            "dirty_under": dirty, "screen": session_screen(c)}


def session_screen(c):
    """The real script's safety screen (table + tray) for this throw, held pose = its start."""
    forecast = {"start": c["start"], "goal": {**c["start"], **c["goal"]},
                "sequence": {"grip_open_count": throw_sim.GRIP_OPEN_COUNT, "squeeze_count": throw_sim.SQUEEZE_COUNT,
                             "open_goal_count": throw_sim.OPEN_GOAL_COUNT}}
    table, tray, problems = screen_session({**c["start"], 5: 2048, 6: 2100}, forecast)
    return {"table_m": table, "tray_m": tray, "problems": problems}


def main():
    workers = max(1, mp.cpu_count() - 1)
    chunks = [(SEED * 1000 + i, SAMPLES // workers) for i in range(workers)]
    with mp.Pool(workers) as pool:
        hits = [h for part in pool.map(search_chunk, chunks) for h in part]
    print(f"Random phase: {len(hits)} of {SAMPLES} are real throws (seeds)")
    if not hits:
        return
    hits.sort(key=lambda h: h[1])
    with mp.Pool(workers) as pool:
        refined = pool.map(local_search, [(h[0], i) for i, h in enumerate(hits[:SEEDS])])
    final = [c for c, _ in refined if evaluate(c) is not None]
    print(f"Local search: {len(final)} of {len(refined)} seeds now pass every hard limit")
    if not final:
        sim = ThrowSim(calibrated=True)
        for c, score in refined:
            r = simulate(c, sim)
            print(f"  roll {c['roll']:4d}: score {score * 100:.1f}; lands {np.round(r['landing'] * 100, 1)} cm, "
                  f"leaves {r['release_angle_deg']:+.0f} deg at {np.linalg.norm(r['release_velocity']):.2f} m/s "
                  f"from z {r['release_position'][2] * 100:.0f} cm, flight {r['flight_m'] * 100:.1f} cm, "
                  f"mount {r['min_mount_distance_m'] * 100:.1f} cm")
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps({"failed_seeds": [c for c, _ in refined]}, default=str))
        return
    with mp.Pool(workers) as pool:
        scored = pool.map(robustness, final)
    scored = [s for s in scored if not s["screen"]["problems"]]
    print(f"{len(scored)} pass the session screen (table + tray)")
    scored.sort(key=lambda s: s["worst_m"])
    sim = ThrowSim(calibrated=True)
    for s in scored:
        c = s["candidate"]
        r = evaluate(c, sim)
        print(f"roll {c['roll']:4d} t_open {c['t_open']:+.3f} start {[c['start'][m] for m in (2, 3, 4)]} "
              f"goal {[c['goal'][m] for m in (2, 3, 4)]} lands (ruler) {np.round(to_ruler(np.array(s['landing'])) * 100, 1)} cm, "
              f"leaves {r['release_angle_deg']:+.0f} deg at {np.linalg.norm(r['release_velocity']):.2f} m/s, "
              f"flight {r['flight_m'] * 100:.0f} cm, mount {r['min_mount_distance_m'] * 100:.1f} cm, "
              f"worst shift {s['worst_m'] * 100:.1f} cm {s['dirty_under'] or ''}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(scored, default=str))
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
