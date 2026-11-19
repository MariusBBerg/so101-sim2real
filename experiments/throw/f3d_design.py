"""Throw F3d, design: a CATAPULT throw (LAB_NOTES Throw F3c result). The gripper is fully open
before the ball is placed and is never commanded during the throw; the arm alone throws.

1. Pocket: a start pose where the ball comes to rest on the open jaws (ThrowSim.run_catapult)
   from several placements, all ending within POCKET_SPREAD_M of each other, and still rests with
   jaw friction x0.6 and the wrist tilted +-POCKET_TILT_COUNTS. Ball >= MOUNT_MARGIN_M from the mount.
2. Throw: a step of motors 2-4 (<= 1200 counts, F1) from that pose. Same rules as F3c: only the
   jaws touch the ball, >= MOUNT_MARGIN_M from the mount, leaves >= 10 deg upward, flies >= 10 cm,
   lands in the tray's middle (ruler frame), clears the near rim, passes the session screen.
3. Robustness: landing shift for acceleration +-5 %, jaw friction x0.6 / x1.5, bouncy contact,
   gripper mapping +-2 deg, wrist calibration +-2 deg, placement depth +-1 cm. Any perturbation
   that makes the ball touch something else = fragile (worst = inf).
Calibrated mapping, as F3c. Pan may aim within +-PAN_RANGE of THROW_STRAIGHT_PAN_COUNT
(first run: every throw landed 2-9 cm right, as the ball rests off the gripper's centre line).

Run from the repo root:  .venv/bin/python -m experiments.throw.f3d_design
"""

import dataclasses
import json
import multiprocessing as mp

import numpy as np

import config
import sim.throw_model as throw_model
from experiments.throw.f1_plan import LIMIT_MARGIN, nominal_pose
from experiments.throw.f3_plan import screen_session, to_ruler
from sim.arm import load_limits
from sim.servo_model_v2 import FITTED
from sim.throw_sim import OPEN_GOAL_COUNT, ThrowSim

POSES = 6000                 # random start poses tried for a pocket
GOALS_PER_POCKET = 150       # random steps tried from each pocket
PAN_RANGE = 150              # counts either side of straight: the arm may aim (pan does not change the pocket)
LOCAL_ROUNDS = 150
SEEDS = 44
MAX_STEP = 1200
ROLLS_DEG = (0,)            # roll +-90: the ball never rests on the open jaws (diagnostic, 2026-11-19)
PLACE_DEPTHS = (0.02, 0.04, 0.06, 0.08)   # m from the fixed jaw's tip toward the palm
POCKET_SPREAD_M = 0.01
POCKET_TILT_COUNTS = 34      # ~3 deg of wrist
MOUNT_MARGIN_M = 0.02
JAWS = {"gripper", "moving_jaw_so101_v1"}
MIN_RELEASE_ANGLE_DEG = 10
MIN_FLIGHT = 0.10
X_RANGE = (0.24, 0.35)       # ruler frame, sim origin (tray 0.18-0.41)
TARGET_X = 0.295
Y_MAX = 0.04
RIM_CLEARANCE_M = 0.02
OUT = config.ROOT / "outputs" / "throw_f3d_design.json"


def sim_(**kw):
    return ThrowSim(calibrated=True, **kw)


def in_range(pose):
    limits = load_limits()
    return all(limits[m][0] + LIMIT_MARGIN <= pose[m] <= limits[m][1] - LIMIT_MARGIN for m in (2, 3, 4))


def still(start):
    return {m: start[m] for m in (1, 2, 3, 4)}


def pocket(start, sim):
    """Returns the placement depth to use (the median of those that rest), or None."""
    rests = {}
    for depth in PLACE_DEPTHS:
        r = sim.run_catapult(start, still(start), depth, duration=0.001)
        if r["ok"] and r["min_mount_distance_m"] >= MOUNT_MARGIN_M:
            rests[depth] = r["rest_in_gripper_m"]
    if len(rests) < 2:
        return None
    points = np.array(list(rests.values()))
    if np.max(np.linalg.norm(points - points.mean(axis=0), axis=1)) > POCKET_SPREAD_M:
        return None
    depth = sorted(rests)[len(rests) // 2]
    low_friction = sim_(jaw_friction_scale=0.6).run_catapult(start, still(start), depth, duration=0.001)
    if not low_friction["ok"]:
        return None
    for tilt in (-POCKET_TILT_COUNTS, POCKET_TILT_COUNTS):
        tilted = {**start, 4: start[4] + tilt}
        if not sim.run_catapult(tilted, still(tilted), depth, duration=0.001)["ok"]:
            return None
    return depth


def sample_start(rng):
    roll = ROLLS_DEG[rng.integers(len(ROLLS_DEG))]
    start = nominal_pose(tuple(rng.uniform((-90, -80, -60), (20, 60, 90))))
    start[5] = 2048 + round(roll * 4096 / 360)
    start[1] = config.THROW_STRAIGHT_PAN_COUNT
    start[6] = OPEN_GOAL_COUNT
    return start, roll


def simulate(c, sim):
    """One catapult throw. The result, or None if unsafe, not a throw, or touching anything else."""
    if not (in_range(c["start"]) and in_range(c["goal"])):
        return None
    if any(abs(c["goal"][m] - c["start"][m]) > MAX_STEP for m in (2, 3, 4)):
        return None
    r = sim.run_catapult(c["start"], c["goal"], c["depth"])
    if not r["ok"] or r["landing"] is None or r["release_velocity"] is None:
        return None
    if r["lowest_gripper_m"] < config.MIN_CLEARANCE_M:
        return None
    if not (set(r["touched"]) <= JAWS and r["min_mount_distance_m"] >= MOUNT_MARGIN_M):
        return None
    v, p = r["release_velocity"], r["release_position"]
    r["release_angle_deg"] = float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))))
    r["flight_m"] = float(np.hypot(*(r["landing"] - p[:2])))
    if r["release_angle_deg"] < MIN_RELEASE_ANGLE_DEG:
        return None
    r["ruler"] = to_ruler(r["landing"])
    return r


def miss(r):
    x, y = r["ruler"]
    return float(np.hypot(x - TARGET_X, y) + 2 * max(0.0, MIN_FLIGHT - r["flight_m"]))


def passes(c, r):
    x, y = r["ruler"]
    return (r["flight_m"] >= MIN_FLIGHT and X_RANGE[0] <= x <= X_RANGE[1] and abs(y) <= Y_MAX
            and clears_rim(c))


def clears_rim(c):
    r = sim_().run_catapult(c["start"], c["goal"], c["depth"], record=True)
    ball = r["trace"]["ball"].copy()
    ball[:, :2] = to_ruler(ball[:, :2])
    crossing = np.flatnonzero(ball[:, 0] >= config.THROW_F3_TRAY_X[0])
    if not len(crossing):
        return False
    return bool(ball[crossing[0], 2] - throw_model.BALL_RADIUS >= config.THROW_F3_TRAY_RIM_M + RIM_CLEARANCE_M)


def search_chunk(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    sim = sim_()
    hits, pockets = [], 0
    for _ in range(n):
        start, roll = sample_start(rng)
        if not in_range(start):
            continue
        depth = pocket(start, sim)
        if depth is None:
            continue
        pockets += 1
        for _ in range(GOALS_PER_POCKET):
            step = rng.integers(-MAX_STEP, MAX_STEP + 1, size=3)
            pan = config.THROW_STRAIGHT_PAN_COUNT + int(rng.integers(-PAN_RANGE, PAN_RANGE + 1))
            aimed = {**start, 1: pan}
            goal = {1: pan, 2: start[2] + int(step[0]), 3: start[3] + int(step[1]), 4: start[4] + int(step[2])}
            c = {"start": aimed, "goal": goal, "depth": depth, "roll": roll}
            r = simulate(c, sim)
            if r is not None and r["flight_m"] >= 0.05:
                hits.append((c, miss(r)))
    return hits, pockets


def local_search(args):
    """Hill climbing on the step and the aim (pan); motors 2-4 of the start pose keep their pocket."""
    c, seed = args
    rng = np.random.default_rng(seed)
    sim = sim_()
    best = miss(simulate(c, sim))
    scale = 1.0
    for _ in range(LOCAL_ROUNDS):
        trial = {**c, "goal": dict(c["goal"])}
        for m in (2, 3, 4):
            trial["goal"][m] += int(rng.normal(0, 60 * scale))
        pan = int(np.clip(c["goal"][1] + rng.normal(0, 15 * scale), config.THROW_STRAIGHT_PAN_COUNT - PAN_RANGE,
                          config.THROW_STRAIGHT_PAN_COUNT + PAN_RANGE))
        trial["start"] = {**c["start"], 1: pan}
        trial["goal"][1] = pan
        r = simulate(trial, sim)
        if r is not None and miss(r) < best:
            c, best = trial, miss(r)
        else:
            scale = max(0.2, scale * 0.97)
    return c, best


def robustness(c):
    nominal = simulate(c, sim_())["ruler"]
    shifts, dirty = {}, []

    def record(name, r):
        if r is None:
            dirty.append(name)
            shifts[name] = None
        else:
            shifts[name] = float(np.linalg.norm(r["ruler"] - nominal))

    for name, kw in (("acceleration -5 %", {"params": dataclasses.replace(FITTED, acceleration=FITTED.acceleration * 0.95)}),
                     ("acceleration +5 %", {"params": dataclasses.replace(FITTED, acceleration=FITTED.acceleration * 1.05)}),
                     ("jaw friction x0.6", {"jaw_friction_scale": 0.6}), ("jaw friction x1.5", {"jaw_friction_scale": 1.5}),
                     ("bouncy contact", {"bounce": True})):
        record(name, simulate(c, sim_(**kw)))
    for delta in (-0.01, 0.01):
        record(f"placement {delta * 100:+.0f} cm", simulate({**c, "depth": c["depth"] + delta}, sim_()))
    for delta in (-2.0, 2.0):
        old = throw_model.GRIPPER_OFFSET_DEG
        throw_model.GRIPPER_OFFSET_DEG = old + delta
        try:
            record(f"gripper mapping {delta:+.0f} deg", simulate(c, sim_()))
        finally:
            throw_model.GRIPPER_OFFSET_DEG = old
        old = throw_model.CALIBRATION_DELTA_DEG
        throw_model.CALIBRATION_DELTA_DEG = [0, 0, 0, delta, 0, 0]
        try:
            record(f"wrist calibration {delta:+.0f} deg", simulate(c, sim_()))
        finally:
            throw_model.CALIBRATION_DELTA_DEG = old
    worst = np.inf if dirty else max(shifts.values())
    return {"candidate": c, "ruler_m": nominal.tolist(), "shifts_m": shifts, "worst_m": worst,
            "dirty_under": dirty, "screen": session_screen(c)}


def session_screen(c):
    forecast = {"start": c["start"], "goal": {**c["start"], **c["goal"]},
                "sequence": {"grip_open_count": OPEN_GOAL_COUNT, "squeeze_count": OPEN_GOAL_COUNT,
                             "open_goal_count": OPEN_GOAL_COUNT}}
    table, tray, problems = screen_session({**c["start"], 5: 2048, 6: 2100}, forecast)
    return {"table_m": table, "tray_m": tray, "problems": problems}


def main():
    workers = max(1, mp.cpu_count() - 1)
    with mp.Pool(workers) as pool:
        parts = pool.map(search_chunk, [(i, POSES // workers) for i in range(workers)])
    hits = [h for part, _ in parts for h in part]
    print(f"Random phase: {sum(p for _, p in parts)} pockets in {POSES} poses; {len(hits)} throws from them")
    if not hits:
        return
    hits.sort(key=lambda h: h[1])
    with mp.Pool(workers) as pool:
        refined = pool.map(local_search, [(h[0], i) for i, h in enumerate(hits[:SEEDS])])
    sim = sim_()
    final = [c for c, _ in refined if passes(c, simulate(c, sim))]
    print(f"Local search: {len(final)} of {len(refined)} pass every hard limit")
    if not final:
        for c, score in refined[:10]:
            r = simulate(c, sim)
            print(f"  roll {c['roll']:4d}: lands (ruler) {np.round(r['ruler'] * 100, 1)}, flight {r['flight_m'] * 100:.0f} cm, "
                  f"leaves {r['release_angle_deg']:+.0f} deg")
        return
    with mp.Pool(workers) as pool:
        scored = pool.map(robustness, final)
    scored = [s for s in scored if not s["screen"]["problems"]]
    print(f"{len(scored)} pass the session screen (table + tray)")
    scored.sort(key=lambda s: s["worst_m"])
    for s in scored:
        c = s["candidate"]
        r = simulate(c, sim)
        print(f"roll {c['roll']:4d} depth {c['depth'] * 100:.0f} cm start {[c['start'][m] for m in (2, 3, 4)]} "
              f"goal {[c['goal'][m] for m in (2, 3, 4)]} lands (ruler) {np.round(r['ruler'] * 100, 1)} cm, "
              f"leaves {r['release_angle_deg']:+.0f} deg at {np.linalg.norm(r['release_velocity']):.2f} m/s, "
              f"flight {r['flight_m'] * 100:.0f} cm, worst shift {s['worst_m'] * 100:.1f} cm {s['dirty_under'] or ''}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(scored, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
