"""Throw F2 analysis: release delay of the gripper, per goal.

Run from the repo root:  .venv/bin/python -m experiments.throw.f2_analyze
Delay = time from the open command until the jaw passes THROW_F2_RELEASE (~6 cm gap),
linear interpolation between samples. Dead time = until it has moved 10 counts.
"v2 ref" = servo v2's reference profile alone (A = 5,215 counts/s^2), no tracking lag: the
gripper was never fitted, so this is only a scale for comparison.
"""

import json

import numpy as np

import config
from sim.servo_model_v2 import FITTED, position_reference

REAL_DIR = config.THROW_F2_DIR / "real"


def crossing(t, q, level):
    after = np.flatnonzero((t > 0) & (q >= level))
    if not len(after):
        return None
    i = after[0]
    return float(np.interp(level, [q[i - 1], q[i]], [t[i - 1], t[i]]))


def main():
    closed, release = config.THROW_F2_CLOSED, config.THROW_F2_RELEASE
    rows = {}
    for path in sorted(REAL_DIR.glob("*.json")):
        log = json.loads(path.read_text())
        goal = log["meta"]["run"]["goal"]
        t = np.array(log["t"]) - log["goal_writes"][0]["t"]
        q = np.array(log["position"], float)
        start = np.median(q[t < 0])
        rows.setdefault(goal, []).append((crossing(t, q, release), crossing(t, q, start + 10), start))
    grid = np.arange(0, 1.0, 0.0005)
    print(f"{'goal':>5} {'n':>2} | {'delay to ~6 cm (ms)':>21} | {'dead time (ms)':>14} | {'v2 ref (ms)':>11}")
    for goal, r in sorted(rows.items()):
        delay = np.array([x[0] for x in r if x[0] is not None]) * 1000
        dead = np.array([x[1] for x in r if x[1] is not None]) * 1000
        ref = position_reference(grid, closed, goal, FITTED.acceleration)
        v2 = grid[np.flatnonzero(ref >= release)[0]] * 1000
        print(f"{goal:>5} {len(r):>2} | mean {delay.mean():6.1f}  std {delay.std(ddof=1):5.1f} | "
              f"{dead.mean():6.1f} ± {dead.std(ddof=1):4.1f} | {v2:>11.0f}")
        print(f"{'':>5}      starts at {np.mean([x[2] for x in r]):.0f} counts (commanded {closed}); "
              f"never cleared: {sum(x[0] is None for x in r)}")


if __name__ == "__main__":
    main()
