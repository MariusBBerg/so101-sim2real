"""Streamed-goal test, step 1: write the command files (frozen before any prediction or run).

Question: the servo models were fitted/tested on steps from rest. A policy sends a new goal
every 33 ms, mostly while the joint moves. Do the models hold up then?

Each file is one test, replayed open loop by experiments/stream_test_real.py:
  start        goal for motors 1-4 (raw counts), held for pre_hold_s (gravity sag settles)
  goals[k]     sent at t = k / rate_hz after the pre-hold ends (k = 0 at t = 0)
  post_hold_s  the last goal is held this long after the final goal is sent
               (so the test lasts len(goals) / rate_hz + post_hold_s after the pre-hold)
Roll (5) and gripper (6) are never commanded: they hold the reading taken at torque-on.
P = p_gain on motors 1-4, acceleration and goal speed registers 0 (no firmware profile).

Batches (config.STREAM_BATCHES): each is written once to commands/<batch>/ and then frozen
(the script refuses to overwrite). Pick one with STREAM_GENERATE_BATCH.

Two kinds:
  policy:    goal streams from a trained policy (policies/<name>, its selected seed), rolled
             out in its own sim from the exact ready pose, targets from STREAM_POLICY_TARGET_SEED.
  synthetic: one joint moves, the others hold the ready pose. Per joint:
             ramp      +A over 1.0 s, hold 1.0 s, back over 0.5 s, hold
             reversal  step +A, step back to 0 after 0.2 s (mid-motion), hold
             change    step +A/2, change to +A after 0.167 s (mid-motion), hold, step back, hold
             Sign of A per joint: + if every pose clears the table, else -.

Run from the repo root:  .venv/bin/python -m experiments.stream_test_commands
Output: data/stream_test/commands/<batch>/*.json
"""

import json
import math

import numpy as np

import config
from experiments.pan_step_sim import counts_to_sim_angles, sim_angles_to_counts
from experiments.pan_step_real import load_limits
from sim.clearance import lowest_gripper_point
from sim.reach_env import ReachEnv, sample_target, tip_position

RATE = config.REACH_CONTROL_HZ
ARM = (1, 2, 3, 4)
LIMIT_MARGIN = 50  # counts from the calibrated range ends, as pan_step_real
HALF_COUNT_DEG = 0.5 * 360 / 4096  # rounding a goal to whole counts moves it this much at most


def ready_counts():
    return [sim_angles_to_counts(np.radians(config.REACH_READY_POSE), ARM)[m] for m in ARM]


def sim_hold_roll_gripper():
    """Roll and gripper as the sim holds them. Gripper mapping is wrong, so this is only
    approximate; the real script re-checks with the real readings."""
    return sim_angles_to_counts(np.radians(config.REACH_HOLD_ROLL_GRIPPER), (5, 6))


def check_sequence(poses, hold56):
    """Safety checks for a list of 4-motor goal poses (counts), including the straight
    joint-space path between consecutive poses. Returns (lowest gripper point m, problems)."""
    limits = load_limits()
    box = np.array(config.REACH_GOAL_BOX)
    problems, lowest = [], np.inf
    for i, pose in enumerate(poses):
        angles = np.degrees(counts_to_sim_angles({**dict(zip(ARM, pose)), **hold56}))[:4]
        for motor, count, angle, (low, high) in zip(ARM, pose, angles, box):
            lo, hi = limits[motor]
            if not lo + LIMIT_MARGIN <= count <= hi - LIMIT_MARGIN:
                problems.append(f"pose {i}: motor {motor} = {count} outside calibrated range")
            if not low - HALF_COUNT_DEG <= angle <= high + HALF_COUNT_DEG:  # goals are rounded to counts
                problems.append(f"pose {i}: motor {motor} = {angle:.1f} deg outside REACH_GOAL_BOX")
    for i in range(len(poses)):
        previous = poses[i - 1] if i > 0 else poses[i]
        for f in np.linspace(0, 1, config.STREAM_PATH_CHECK_POINTS):
            point = np.round((1 - f) * np.array(previous) + f * np.array(poses[i])).astype(int)
            z, _ = lowest_gripper_point({**dict(zip(ARM, point.tolist())), **hold56})
            lowest = min(lowest, z)
    if lowest < config.MIN_CLEARANCE_M:
        problems.append(f"gripper comes to {lowest * 100:.1f} cm of the table "
                        f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm)")
    return lowest, problems


def ramp(from_goal, to_goal):
    """Slow straight move between tests at STREAM_RAMP_COUNTS_PER_S (fastest joint), one goal
    per control step, ending exactly at to_goal. Deterministic, so a model can replay it."""
    from_goal, to_goal = np.array(from_goal), np.array(to_goal)
    steps = math.ceil(np.max(np.abs(to_goal - from_goal)) / (config.STREAM_RAMP_COUNTS_PER_S / RATE))
    return [np.round(from_goal + (to_goal - from_goal) * (k + 1) / steps).astype(int).tolist()
            for k in range(steps)]


def run_order():
    """Fixed order of the real run: batches in name order; within a batch, synthetic tests
    (sorted), then policy tests (sorted). Returns ids like "batch1/synthetic_pan_ramp"."""
    order = []
    for batch in sorted(d.name for d in config.STREAM_COMMAND_DIR.iterdir() if d.is_dir()):
        names = sorted(p.stem for p in (config.STREAM_COMMAND_DIR / batch).glob("*.json"))
        order += [f"{batch}/{n}" for n in names if n.startswith("synthetic")]
        order += [f"{batch}/{n}" for n in names if n.startswith("policy")]
    return order


def synthetic(joint_index, kind, amplitude):
    """Goal sequence (counts) for one joint; the others hold the ready pose."""
    ready = ready_counts()
    offsets = []
    if kind == "ramp":
        offsets += [amplitude * (k + 1) / RATE for k in range(RATE)]           # 1.0 s out
        offsets += [amplitude] * RATE                                          # 1.0 s hold
        offsets += [amplitude * (1 - (k + 1) / (RATE // 2)) for k in range(RATE // 2)]  # 0.5 s back
    elif kind == "reversal":
        offsets += [amplitude] * 6 + [0]                                       # back after 0.2 s
    elif kind == "change":
        offsets += [amplitude / 2] * 5 + [amplitude] * round(1.5 * RATE) + [0]  # change at 0.167 s
    goals = []
    for offset in offsets:
        pose = list(ready)
        pose[joint_index] = int(round(ready[joint_index] + offset))
        goals.append(pose)
    return ready, goals


def policy_rollouts(name):
    results = json.loads((config.POLICY_DIR / name / "results.json").read_text())
    seed = results["selected_seed"]
    from stable_baselines3 import PPO
    policy = PPO.load(config.POLICY_DIR / name / f"seed{seed}.zip", device="cpu")
    env = ReachEnv(**results["settings"])  # the env the policy was trained in
    ready_rad = np.radians(config.REACH_READY_POSE)
    ready_tip = tip_position(env.model, env.scratch, ready_rad)
    rng = np.random.default_rng(config.STREAM_POLICY_TARGET_SEED)
    hold56 = sim_hold_roll_gripper()
    files, tried = [], 0
    while len(files) < config.STREAM_POLICY_ROLLOUTS:
        tried += 1
        if tried > 200:
            raise RuntimeError(f"Only {len(files)} safe rollouts in 200 targets: policy unsuitable")
        target, _ = sample_target(env.model, env.scratch, rng, ready_tip)
        obs, _ = env.reset(seed=0, options={"target": target, "start": ready_rad})
        goals = []
        while True:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            goals.append([sim_angles_to_counts(env.goal_history[-1], ARM)[m] for m in ARM])
            if terminated or truncated:
                break
        if info["safety_stop"]:
            continue
        lowest, problems = check_sequence([ready_counts()] + goals, hold56)
        if problems:
            continue  # e.g. a low target: the stream test keeps 5 cm from the table
        files.append({
            "name": f"policy_{len(files)}", "kind": "policy",
            "description": f"policy {name} seed {seed}, own sim, target {np.round(target, 3).tolist()} m",
            "source": {"policy": f"policies/{name}/seed{seed}.zip", "env_settings": results["settings"], "target_m": target.tolist(),
                       "sim_final_distance_m": info["distance"], "lowest_gripper_m": lowest},
            "start": ready_counts(), "goals": goals,
        })
    print(f"Policy rollouts: kept {len(files)} of {tried} targets (others too low or touched the table)")
    return files


def synthetic_files():
    hold56 = sim_hold_roll_gripper()
    names = {0: "pan", 1: "lift", 2: "elbow", 3: "wrist"}
    files = []
    for joint in range(4):
        for sign in (+1, -1):  # + if all three signals are safe, else -
            candidate = []
            for kind in ("ramp", "reversal", "change"):
                start, goals = synthetic(joint, kind, sign * config.STREAM_STEP_COUNTS)
                lowest, problems = check_sequence([start] + goals, hold56)
                candidate.append((kind, start, goals, lowest, problems))
            if not any(c[4] for c in candidate):
                break
        else:
            raise RuntimeError(f"No safe direction for joint {names[joint]}: {candidate[0][4][:3]}")
        for kind, start, goals, lowest, _ in candidate:
            files.append({
                "name": f"synthetic_{names[joint]}_{kind}", "kind": "synthetic",
                "description": f"motor {joint + 1} {kind}, amplitude {sign * config.STREAM_STEP_COUNTS:+d} counts",
                "source": {"motor": joint + 1, "signal": kind,
                           "amplitude_counts": sign * config.STREAM_STEP_COUNTS, "lowest_gripper_m": lowest},
                "start": start, "goals": goals,
            })
    return files


def main():
    batch = config.STREAM_GENERATE_BATCH
    spec = config.STREAM_BATCHES[batch]
    out_dir = config.STREAM_COMMAND_DIR / batch
    if out_dir.exists():
        raise RuntimeError(f"{out_dir} exists: batches are frozen once written. Pick a new batch.")
    files = synthetic_files() if spec["synthetic"] else []
    if spec["policy"]:
        files += policy_rollouts(spec["policy"])

    out_dir.mkdir(parents=True)
    for f in files:
        f.update({"batch": batch, "rate_hz": RATE, "p_gain": config.REACH_P_GAIN, "motors": list(ARM),
                  "pre_hold_s": config.STREAM_PRE_HOLD_S, "post_hold_s": config.STREAM_POST_HOLD_S,
                  "roll_gripper": "not commanded: held at the reading taken at torque-on"})
        (out_dir / f"{f['name']}.json").write_text(json.dumps(f, indent=1))
        print(f"{f['name']:>26}: {len(f['goals']):3d} goals, {f['description']}, "
              f"lowest gripper {f['source']['lowest_gripper_m'] * 100:.1f} cm")
    print("Written to", out_dir)


if __name__ == "__main__":
    main()
