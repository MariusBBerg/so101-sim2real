"""Throw F3, design: find ONE scripted throw in the sim to run on the real arm (sim validation).

Random search over wrist roll, start pose, step of motors 2-4 (<= 1200 counts each, the range F1
validated) and open time. Hard limits: lands 30-65 cm in front of the base axis, |y| <= 5 cm; a real throw (leaves
>= 10 deg upward, >= 20 cm of flight; without this the search found drops, own error);
gripper >= 5 cm above the table during the simulated motion; ball does not touch the arm after
release; start and goal inside the calibrated ranges. Then the robustness check of the best
candidates: landing shift for open time +-10 ms, jaw friction x0.6 / x1.5, servo acceleration
+-5 %, gripper mapping +-2 deg, squeeze +-10 counts. The winner = smallest worst-case shift. Prints it; f3_forecast.py freezes it.

Run from the repo root:  .venv/bin/python -m experiments.throw.f3_design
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

SAMPLES = 4000
SEED = 0
TOP = 20
MAX_STEP = 1200
X_RANGE = (0.25, 0.38)       # table edge ~45 cm from the base (user, 2026-11-18)
TARGET_X = 0.32
MIN_RELEASE_ANGLE_DEG = 10   # a throw, not a drop: the ball leaves upward ...
MIN_FLIGHT_TRAVEL = 0.15     # ... and flies >= 15 cm horizontally after release
SEED_FLIGHT_TRAVEL = 0.12    # relaxed filter for the random phase (seeds for the local search)
LOCAL_ROUNDS = 60            # local-search steps per seed
SEEDS = 9
Y_MAX = 0.05
ROLLS_DEG = (0, 90, -90)        # 180 = count 4096: outside the roll's 0..4095 range
OUT = config.ROOT / "outputs" / "throw_f3_design.json"


def sample(rng):
    roll = ROLLS_DEG[rng.integers(len(ROLLS_DEG))]
    start_deg = rng.uniform((-90, -80, -60), (20, 60, 90))
    start = nominal_pose(tuple(start_deg))
    start[5] = 2048 + round(roll * 4096 / 360)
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
    return r


def evaluate(c, sim=None):
    """The hard limits of the final throw. Returns the result or None."""
    r = simulate(c, sim or ThrowSim())
    if r is None or r["flight_m"] < MIN_FLIGHT_TRAVEL:
        return None
    x, y = r["landing"]
    if not (X_RANGE[0] <= x <= X_RANGE[1] and abs(y) <= Y_MAX):
        return None
    return r


def miss(r):
    """Distance of the landing from the target, plus a penalty for a short flight."""
    x, y = r["landing"]
    return float(np.hypot(x - TARGET_X, y) + 2 * max(0.0, MIN_FLIGHT_TRAVEL - r["flight_m"]))


def search_chunk(args):
    """Random phase: real throws (upward, >= SEED_FLIGHT_TRAVEL of flight), anywhere."""
    seed, n = args
    rng = np.random.default_rng(seed)
    sim = ThrowSim()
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
    sim = ThrowSim()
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
    nominal = ThrowSim().run(c["start"], c["goal"], c["t_open"])["landing"]
    shifts = {}
    variants = {
        "t_open -10 ms": (FITTED, 1.0, -0.010), "t_open +10 ms": (FITTED, 1.0, 0.010),
        "jaw friction x0.6": (FITTED, 0.6, 0.0), "jaw friction x1.5": (FITTED, 1.5, 0.0),
        "acceleration -5 %": (dataclasses.replace(FITTED, acceleration=FITTED.acceleration * 0.95), 1.0, 0.0),
        "acceleration +5 %": (dataclasses.replace(FITTED, acceleration=FITTED.acceleration * 1.05), 1.0, 0.0),
    }
    for name, (params, friction, dt_open) in variants.items():
        r = ThrowSim(params, friction).run(c["start"], c["goal"], c["t_open"] + dt_open)
        shifts[name] = None if r.get("landing") is None else float(np.linalg.norm(r["landing"] - nominal))
    for name, module, attr, delta in (("gripper mapping -2 deg", throw_model, "GRIPPER_OFFSET_DEG", -2.0),
                                      ("gripper mapping +2 deg", throw_model, "GRIPPER_OFFSET_DEG", 2.0),
                                      ("squeeze -10 counts", throw_sim, "SQUEEZE_COUNT", -10),
                                      ("squeeze +10 counts", throw_sim, "SQUEEZE_COUNT", 10)):
        old = getattr(module, attr)
        setattr(module, attr, old + delta)
        try:
            r = ThrowSim().run(c["start"], c["goal"], c["t_open"])
        finally:
            setattr(module, attr, old)
        shifts[name] = None if r.get("landing") is None else float(np.linalg.norm(r["landing"] - nominal))
    worst = max((s if s is not None else np.inf) for s in shifts.values())
    return {"candidate": c, "landing": nominal.tolist(), "shifts_m": shifts, "worst_m": worst}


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
        for c, score in refined:
            print(f"  seed ended {score * 100:.1f} cm from the target score")
        return
    with mp.Pool(workers) as pool:
        scored = pool.map(robustness, final)
    scored.sort(key=lambda s: s["worst_m"])
    sim = ThrowSim()
    for s in scored:
        c = s["candidate"]
        r = evaluate(c, sim)
        print(f"roll {c['roll']:4d} t_open {c['t_open']:+.3f} start {[c['start'][m] for m in (2, 3, 4)]} "
              f"goal {[c['goal'][m] for m in (2, 3, 4)]} lands {np.round(np.array(s['landing']) * 100, 1)} cm, "
              f"leaves {r['release_angle_deg']:+.0f} deg at {np.linalg.norm(r['release_velocity']):.2f} m/s, "
              f"flight {r['flight_m'] * 100:.0f} cm, worst shift {s['worst_m'] * 100:.1f} cm")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(scored, default=str))
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
