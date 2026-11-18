"""Throw F1: the run plan, its safety screen, and the measurements shared by the forecast,
the real session and the scoring (so all three use one definition).

A run = one joint: hold at start (THROW_F1_HOLD_BEFORE_S), step to start + step (hold
THROW_F1_HOLD_UP_S), back to start (hold THROW_F1_HOLD_BACK_S). Time 0 = the step command.
"""

import itertools
import math

import mujoco
import numpy as np

import config
from sim.arm import COUNTS_TO_RAD, MODEL_PATH, counts_to_sim_angles, load_limits, sim_angles_to_counts
from sim.clearance import clearance_for, lowest_gripper_point
from so101.servo_bus import ARM

LIMIT_MARGIN = 50          # counts from the calibrated range ends (as so101/session.py)
PATH_SPACING = 10          # counts between screened points on a path (largest joint)
PEAK_WINDOW_S = 0.020      # peak speed = largest 20 ms position change / 20 ms (as notes/servo_model_v2.md)
STOP_TAIL_S = (1.8, 2.0)   # stop error: median position in this window after an edge, minus goal
G = 9.81


def nominal_pose(start_deg):
    """{motor 1..6: counts} for (lift, elbow, wrist) in sim degrees, pan/roll/gripper held."""
    pan, roll, gripper = config.THROW_F1_HOLD_DEG
    lift, elbow, wrist = start_deg
    return sim_angles_to_counts(np.radians([pan, lift, elbow, wrist, roll, gripper]))


def runs():
    """All runs, in session order. Names are the log file names."""
    out = []
    for joint in config.THROW_F1_JOINTS:
        motor = joint["motor"]
        for index, amplitude in enumerate(config.THROW_F1_AMPLITUDES):
            out.append({"name": f"motor{motor}_run{index}_A{amplitude}", "motor": motor,
                        "start": nominal_pose(joint["start_deg"]),
                        "step": joint["direction"] * amplitude, "amplitude": amplitude})
    return out


def end_pose():
    """Where the session ends: the exp 9 ready pose (tip ~22 cm out, gripper 8 cm up)."""
    pan, lift, elbow, wrist = config.REACH_READY_POSE
    _, roll, gripper = config.THROW_F1_HOLD_DEG
    return sim_angles_to_counts(np.radians([pan, lift, elbow, wrist, roll, gripper]))


def arm_part(pose):
    return {m: int(pose[m]) for m in ARM}


def screen_path(a, b, hold56, label):
    """Straight joint-space path a -> b (motors 1-4, counts), every PATH_SPACING counts:
    calibrated range (with margin) and sim table clearance. Returns (lowest m, problems)."""
    limits = load_limits()
    a_arr = np.array([a[m] for m in ARM], dtype=float)
    b_arr = np.array([b[m] for m in ARM], dtype=float)
    points = max(2, math.ceil(np.max(np.abs(b_arr - a_arr)) / PATH_SPACING) + 1)
    problems, lowest = [], math.inf
    for f in np.linspace(0, 1, points):
        point = np.round((1 - f) * a_arr + f * b_arr).astype(int)
        for motor, count in zip(ARM, point):
            lo, hi = limits[motor]
            if not lo + LIMIT_MARGIN <= count <= hi - LIMIT_MARGIN:
                problems.append(f"{label}: motor {motor} = {count} outside calibrated range")
                break
        z, _ = lowest_gripper_point({**dict(zip(ARM, point.tolist())), **hold56})
        lowest = min(lowest, z)
    if lowest < config.MIN_CLEARANCE_M:
        problems.append(f"{label}: gripper comes to {lowest * 100:.1f} cm of the table "
                        f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm)")
    return lowest, sorted(set(problems))


def step_envelope(run):
    """The screened range of the moving joint: both ends of the step plus the overshoot margin."""
    start, goal = run["start"][run["motor"]], run["start"][run["motor"]] + run["step"]
    margin = config.THROW_F1_OVERSHOOT_MARGIN
    return min(start, goal) - margin, max(start, goal) + margin


def screen_session(held_arm, hold56, todo):
    """Every motion of the session, in order: ramp held -> start of each joint, each step with
    its overshoot margin, and the ramp to the end pose from every point where the session can
    stop (held pose, each joint's start). Returns (lowest m, problems)."""
    problems, lowest = [], math.inf
    previous = held_arm
    z, found = screen_path(held_arm, arm_part(end_pose()), hold56, "ramp held pose -> end pose")
    lowest, problems = min(lowest, z), problems + found
    for joint in config.THROW_F1_JOINTS:
        joint_runs = [r for r in todo if r["motor"] == joint["motor"]]
        if not joint_runs:
            continue
        start = arm_part(joint_runs[0]["start"])
        checks = [(previous, start, f"ramp to motor {joint['motor']} start"),
                  (start, arm_part(end_pose()), f"ramp motor {joint['motor']} start -> end pose")]
        for run in joint_runs:
            low_end, high_end = step_envelope(run)
            a, b = dict(start), dict(start)
            a[run["motor"]], b[run["motor"]] = low_end, high_end
            checks.append((a, b, run["name"]))
        for a, b, label in checks:
            z, found = screen_path(a, b, hold56, label)
            lowest, problems = min(lowest, z), problems + found
        previous = start
    return lowest, problems


def edge_metrics(t, q, before, after):
    """Metrics of one edge. t: s from the edge's command, q: counts of the moving joint."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    keep = (t >= 0) & (t <= config.THROW_F1_HOLD_UP_S)
    t, q = t[keep], q[keep]
    grid = np.arange(0, t[-1] - PEAK_WINDOW_S, 0.001)
    change = np.interp(grid + PEAK_WINDOW_S, t, q) - np.interp(grid, t, q)
    sign = 1 if after > before else -1
    tail = (t >= STOP_TAIL_S[0]) & (t <= STOP_TAIL_S[1])
    reached = np.flatnonzero(sign * (q - before) >= 0.9 * abs(after - before))
    return {
        "peak_speed": float(np.max(sign * change) / PEAK_WINDOW_S),     # counts/s, edge direction
        "t90": float(t[reached[0]]) if len(reached) else None,          # s to 90 % of the step
        "overshoot": float(max(0.0, np.max(sign * (q - after)))),       # counts past the goal
        "stop_error": float(np.median(q[tail]) - after),                # counts, signed
    }


def throw_range_upper_bound(peak_speeds):
    """Optimistic throw range if lift, elbow and wrist ALL move at the given peak speeds
    ({motor: counts/s}) at the moment of release, in the best release pose (10 deg grid,
    >= 5 cm clearance) and with the best signs.
    "flat_range_m" (the decision metric): horizontal distance until the ball is back at its
    release height, 2 vx vz / g, outward and upward only. It measures what the throw adds.
    "table_range_m" (description only): distance from the base axis where it lands on the
    table (z = 0). Dominated by release height: even a slow arm "reaches" ~0.5 m by dropping
    the ball forward from 50 cm (found while writing the forecast, before any real data).
    Ignores: coordination (all peaks at once), coupling loads, release, drag, ball radius.
    A kill rule only: a low value rules the task out, a high value proves nothing."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    site = model.site("gripperframe").id
    clearance = clearance_for(model)
    limits = load_limits()
    motors = (2, 3, 4)
    omega = np.array([peak_speeds[m] * COUNTS_TO_RAD for m in motors])
    step = round(math.radians(10) / COUNTS_TO_RAD)
    grids = [range(limits[m][0] + LIMIT_MARGIN, limits[m][1] - LIMIT_MARGIN + 1, step) for m in motors]
    base = nominal_pose((0, 0, 0))
    jacobian = np.zeros((3, model.nv))
    best = {"flat_range_m": -math.inf, "table_range_m": -math.inf}
    for counts in itertools.product(*grids):
        pose = {**base, **dict(zip(motors, counts))}
        data.qpos[:6] = counts_to_sim_angles(pose)
        mujoco.mj_forward(model, data)
        if clearance.lowest(data) < config.MIN_CLEARANCE_M:
            continue
        mujoco.mj_jacSite(model, data, jacobian, None, site)
        position = data.site_xpos[site].copy()
        outward = position[:2] / np.linalg.norm(position[:2])
        for signs in itertools.product((1, -1), repeat=3):
            velocity = jacobian[:, [m - 1 for m in motors]] @ (np.array(signs) * omega)
            vx, vz, z = float(velocity[:2] @ outward), float(velocity[2]), float(position[2])
            if vx <= 0:
                continue
            description = {"release_pose": {str(m): c for m, c in pose.items()},
                           "signs": list(signs), "release_speed_m_s": float(np.linalg.norm(velocity)),
                           "release_angle_deg": float(math.degrees(math.atan2(vz, vx))),
                           "release_height_m": z}
            flat = 2 * vx * vz / G if vz > 0 else 0.0
            if flat > best["flat_range_m"]:
                best["flat_range_m"], best["flat"] = flat, description
            flight = (vz + math.sqrt(vz * vz + 2 * G * z)) / G
            table = float(np.hypot(*(position[:2] + velocity[:2] * flight)))
            if table > best["table_range_m"]:
                best["table_range_m"], best["table"] = table, description
    return best
