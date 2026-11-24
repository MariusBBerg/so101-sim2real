"""Read-only Step 6 throw audit. Run with python -m experiments.multi_obj.audit_real_throws.

The first 27 successful handoffs reproduce the requested historical comparison.
All additional eligible trials are replayed and reported separately and in all_groups.
Landing means first table contact. The commanded target is a table-plane policy
target; the bowl's centre is compared at the descending rim-height crossing.
"""

import json
import math
from pathlib import Path

import numpy as np

import config
from sim.arm import COUNTS_TO_RAD
from sim.throw_bowl import aim, pan_axis_behind_edge_cm
from sim.throw_env import ARM, ThrowEnv, v7_start
from sim.throw_frame import to_ruler
from sim.throw_model import counts_to_angles
from sim.throw_sim import OPEN_GOAL_COUNT

DEFAULT_ROOT = config.DATA_DIR / "pickup_step6_real"
HISTORICAL_THROWS = 27
MOTORS = range(1, 7)
# Common measured swing interval, seconds from the first synchronized read.
TRAJECTORY_TIMES = np.arange(0, 0.81, 0.05)


def _along_line(world_xy, bowl_aim):
    x, y = to_ruler(world_xy) * 100
    behind = pan_axis_behind_edge_cm()
    dx = x - config.THROW_F3_EDGE_X * 100 + behind
    angle = math.radians(bowl_aim["angle_deg"])
    return dx * math.cos(angle) + y * math.sin(angle) - behind


def _replay(env, log, start, intended, bowl_aim):
    """Replay actual successful writes on the 1 ms native plant clock.

    Render-free physics uses the installed fine cup and fitted servo_v2. Settle
    at the observed six-axis pose, then give the servos the pre-throw commanded
    references. There is no observed initial ball state or release measurement.
    """
    env.reset(seed=0)
    sim, data = env.sim, env.data
    seated = sim.seat_cup(start)
    if not seated["ok"]:
        return {"replay_outcome": seated["why"], "landing_cm": None, "rim_line_cm": None}
    data.qpos[:6] = counts_to_angles(start, calibrated=True)  # seat_cup holds jaw at 3200
    first = log["steps"][0]
    data.qvel[1:4] = np.asarray(first["speed"]) * COUNTS_TO_RAD
    reference = counts_to_angles(intended, calibrated=True)
    env.servos.reset(reference)
    writes = [(s["t_written"], counts_to_angles({**intended, **dict(zip(ARM, s["goal"], strict=True))},
                                                calibrated=True))
              for s in log["steps"] if "t_written" in s]
    if not writes:
        return {"replay_outcome": "no goal writes", "landing_cm": None, "rim_line_cm": None}
    dt = env.model.opt.timestep
    end = writes[-1][0] + 1.0
    index = 0
    prev = data.qpos[sim.ball_q:sim.ball_q + 3].copy()
    rim = None
    for tick in range(math.ceil(end / dt)):
        while index < len(writes) and writes[index][0] <= tick * dt:
            reference = writes[index][1]
            index += 1
        sim._step(env.servos, reference)
        pos = data.qpos[sim.ball_q:sim.ball_q + 3].copy()
        left_cup = sim.jaw_bodies.isdisjoint(sim._ball_contacts())
        if left_cup and prev[2] >= config.THROW_BOWL_RIM_M > pos[2]:
            frac = (prev[2] - config.THROW_BOWL_RIM_M) / (prev[2] - pos[2])
            rim = float(_along_line(prev[:2] + frac * (pos[:2] - prev[:2]), bowl_aim))
        if sim._touches_table():
            return {"replay_outcome": "landed", "landing_cm": float(_along_line(pos[:2], bowl_aim)),
                    "rim_line_cm": rim}
        prev = pos
    return {"replay_outcome": "no table contact", "landing_cm": None, "rim_line_cm": rim}


def _trial(env, key, trial):
    log = trial["throw_log"]
    steps = log["steps"]
    t = np.array([s["t_read"] for s in steps])
    pos = np.asarray([s["position"] for s in steps])
    bowl = trial["bowl_v4_cm"]
    bowl_aim = aim(*bowl)
    nominal = {**v7_start(), 6: OPEN_GOAL_COUNT}
    intended = {**nominal, 1: bowl_aim["pan_count"]}
    start = dict(zip(MOTORS, pos[0].tolist(), strict=True))
    delta = [start[i] - intended[i] for i in MOTORS]
    volt = log["voltage"]
    row = {"id": key, "hit": bool(trial["outcomes"]["throw"]), "note": trial["outcomes"].get("note", ""),
           "target_cm": trial["throw_target_cm"], "bowl_x_cm": bowl[0], "bowl_y_cm": bowl[1],
           "bowl_line_cm": bowl_aim["line_cm"], "start_delta_counts": delta,
           "start_vs_straight_v7_counts": [start[i] - nominal[i] for i in MOTORS],
           "start_flex_rms_counts": float(np.sqrt(np.mean(np.square(delta[1:4])))),
           "voltage_before_v": volt[0] / 10, "voltage_after_v": volt[1] / 10,
           "safety_stop": log["stop"], "positions_counts": {}}
    for motor, name in zip(ARM, ("shoulder", "elbow", "wrist"), strict=True):
        samples = log["samples"][str(motor)]
        # Merge 30 Hz simultaneous reads and interleaved telemetry. Restrict
        # peaks to the logged swing, excluding the post-policy tail and return.
        ts = np.r_[t, samples["t"]]
        speeds = np.r_[[s["speed"][motor - 2] for s in steps], samples["speed"]]
        active = (ts >= t[0]) & (ts <= t[-1])
        row[f"peak_{name}_rad_s"] = float(np.max(np.abs(speeds[active])) * COUNTS_TO_RAD)
        grid = TRAJECTORY_TIMES
        # First sample is a fraction of a millisecond after nominal t=0.
        if grid[-1] <= t[-1]:
            row["positions_counts"][name] = np.interp(grid, t, pos[:, motor - 1]).tolist()
    row.update(_replay(env, log, start, intended, bowl_aim))
    land, rim = row["landing_cm"], row["rim_line_cm"]
    row["landing_error_cm"] = None if land is None else land - row["target_cm"]
    row["rim_minus_bowl_cm"] = None if rim is None else rim - bowl_aim["line_cm"]
    return row


def _groups(rows):
    result = {}
    for name, hit in (("hit", True), ("miss", False)):
        group = [r for r in rows if r["hit"] == hit]
        medians = {}
        fields = ("target_cm", "bowl_x_cm", "bowl_y_cm", "bowl_line_cm", "peak_wrist_rad_s", "peak_elbow_rad_s",
                  "peak_shoulder_rad_s", "start_flex_rms_counts", "voltage_before_v", "voltage_after_v",
                  "landing_cm", "landing_error_cm", "rim_minus_bowl_cm")
        for field in fields:
            values = [r[field] for r in group if r[field] is not None]
            medians[field] = float(np.median(values)) if values else None
        errors = [r["landing_error_cm"] for r in group if r["landing_error_cm"] is not None]
        curves = {}
        for joint in ("shoulder", "elbow", "wrist"):
            values = [r["positions_counts"][joint] for r in group if joint in r["positions_counts"]]
            curves[joint] = np.median(values, axis=0).tolist() if values else []
        result[name] = {"n": len(group), "replayed_landings": len(errors), "medians": medians,
                        "median_start_delta_counts": np.median([r["start_delta_counts"] for r in group],
                                                              axis=0).tolist() if group else [],
                        "landing_error_range_cm": [min(errors), max(errors)] if errors else [],
                        "median_position_trajectory_counts": curves}
    return result


def _same_target_comparisons(rows):
    """Compare each miss to makes at its own policy target within the same cohort."""
    comparisons = []
    for miss in (r for r in rows if not r["hit"]):
        peers = [r for r in rows if r["hit"] and r["target_cm"] == miss["target_cm"]]
        comparison = {"id": miss["id"], "target_cm": miss["target_cm"], "matching_makes": len(peers)}
        for field in ("peak_wrist_rad_s", "peak_elbow_rad_s", "start_flex_rms_counts", "landing_error_cm"):
            values = [peer[field] for peer in peers if peer[field] is not None]
            comparison[field + "_difference"] = (
                float(miss[field] - np.median(values)) if values and miss[field] is not None else None
            )
        comparisons.append(comparison)
    return comparisons


def audit(root=DEFAULT_ROOT):
    """Summarize scored throws; absent directories are a valid empty audit."""
    root = Path(root)
    payloads, excluded = [], []
    no_stream = 0
    for path in sorted(root.glob("*/trial*.json")):
        if "_a" in path.stem:  # separate pickup-attempt record for the same trial
            continue
        trial = json.loads(path.read_text())
        key = str(path.relative_to(root))
        if not trial.get("throw_log"):
            no_stream += 1
        elif not trial["outcomes"]["handoff"]:
            excluded.append(key)
        else:
            payloads.append((key, trial))
    rows = []
    if payloads:
        env = ThrowEnv(seat="cup", randomize=False, start=v7_start(), cup_collision="fine", mount_rule="zone")
        rows = [_trial(env, key, trial) for key, trial in payloads]
    historical = rows[:HISTORICAL_THROWS]
    return {"missing": not root.is_dir(), "skipped": no_stream + len(excluded), "no_throw_stream": no_stream,
            "excluded_handoffs": excluded, "throws": rows, "groups": _groups(historical),
            "same_target_comparisons": _same_target_comparisons(historical),
            "all_groups": _groups(rows), "trajectory_times_s": TRAJECTORY_TIMES.tolist()}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
