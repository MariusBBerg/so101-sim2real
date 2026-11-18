"""Holding residuals of servo model v2 on exp 11 batch 1 (cold motors, streamed goals).

Used to set exp 9's friction randomization for v2 (change 8). Read-only analysis of
frozen predictions and real logs; changes nothing.

For each hold of the moved joint lasting >= MIN_HOLD_S, compare where the real joint settles
(median of the last WINDOW_S) with where v2 predicted it settles. In v2 a joint stops where
spring + gravity no longer beat friction, so the stop error is (G -/+ F) / K. An extra
shortfall of D counts (real stops further from the goal than v2, measured along the approach
direction) means extra friction D*K. Friction ratio real/v2 = 1 + D*K / F_v2(pose).

Run from the repo root:  .venv/bin/python -m experiments.v2_residuals
"""

import json

import numpy as np

import config
from sim.fitted_servo import COUNTS_TO_RAD
from sim.servo_model_v2 import FITTED, JointLoad

BATCH = "batch1"
MIN_HOLD_S = 0.8
WINDOW_S = 0.2
K_PER_COUNT = FITTED.stiffness * COUNTS_TO_RAD  # N*m per count at P = 16


def holds(command):
    """(start, end, goal, approach direction) of constant-goal intervals of the moved motor."""
    motor = command["source"]["motor"]
    i = command["motors"].index(motor)
    rate = command["rate_hz"]
    goals = [command["start"][i]] + [g[i] for g in command["goals"]]
    times = [-command["pre_hold_s"]] + [k / rate for k in range(len(command["goals"]))]
    end = len(command["goals"]) / rate + command["post_hold_s"]
    changes = [0] + [k for k in range(1, len(goals)) if goals[k] != goals[k - 1]]
    out = []
    for n, k in enumerate(changes):
        stop = times[changes[n + 1]] if n + 1 < len(changes) else end
        if k == 0 or stop - times[k] < MIN_HOLD_S:
            continue  # the pre-hold's approach direction comes from the previous file
        out.append((times[k], stop, goals[k], np.sign(goals[k] - goals[k - 1])))
    return motor, out


def main():
    predictions = json.loads((config.STREAM_DIR / "predictions" / f"{BATCH}.json").read_text())
    rows = []
    print(f"{'file':>24} {'goal':>5} {'dir':>3} | {'stop err real':>13} {'v2':>6} | "
          f"{'extra shortfall':>15} | {'F_v2 N*m':>8} {'ratio':>6}")
    for key in predictions["order"]:
        name = key.split("/")[1]
        command = json.loads((config.STREAM_COMMAND_DIR / BATCH / f"{name}.json").read_text())
        log = json.loads((config.STREAM_REAL_DIR / BATCH / f"{name}.json").read_text())
        entry = predictions["files"][key]
        motor, intervals = holds(command)
        t_real = np.array(log["samples"][str(motor)]["t"])
        q_real = np.array(log["samples"][str(motor)]["position"], dtype=float)
        t_pred = np.array(entry["t_s"])
        q_pred = np.array(entry["v2"])[:, motor - 1]
        for start, stop, goal, direction in intervals:
            real = np.median(q_real[(t_real >= stop - WINDOW_S) & (t_real < stop)])
            model = np.median(q_pred[(t_pred >= stop - WINDOW_S) & (t_pred < stop)])
            # shortfall: how far the joint stopped before the goal, along the approach
            extra = direction * (goal - real) - direction * (goal - model)
            pose = {m: c for m, c in zip(command["motors"], command["start"])}
            pose[motor] = int(round(model))
            pose.update({5: log["meta"]["held_pose"]["5"], 6: log["meta"]["held_pose"]["6"]})
            gravity = JointLoad.from_pose(pose, motor).gravity_cos
            friction = FITTED.friction + FITTED.load_friction * abs(gravity)
            ratio = 1 + extra * K_PER_COUNT / friction
            rows.append((motor, ratio, extra))
            print(f"{name:>24} {goal:>5} {int(direction):>+3} | {real - goal:>+13.1f} {model - goal:>+6.1f} | "
                  f"{extra:>+15.1f} | {friction:>8.3f} {ratio:>6.2f}")
    ratios = np.array([r[1] for r in rows])
    print(f"\n{len(rows)} holds. Friction ratio real/v2: min {ratios.min():.2f}, "
          f"median {np.median(ratios):.2f}, max {ratios.max():.2f}")
    for motor in sorted({r[0] for r in rows}):
        rs = [r[1] for r in rows if r[0] == motor]
        print(f"  motor {motor}: {', '.join(f'{x:.2f}' for x in rs)}")


if __name__ == "__main__":
    main()
