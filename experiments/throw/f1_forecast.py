"""Throw F1, step 1: freeze servo model v2's forecast of every run BEFORE the real session.

Stand-alone v2 (sim/servo_model_v2.py, FITTED parameters, unchanged): one joint, neighbours
fixed at the nominal start pose, gravity and inertia from MuJoCo (JointLoad.from_pose), as in
the exp 10 shoulder transfer. Each joint starts at rest at its commanded start; its state
(position, speed) is carried through its runs in session order.

Run from the repo root:  .venv/bin/python -m experiments.throw.f1_forecast
Output: data/throw_f1/forecast_v2.json (refuses to overwrite). Commit it, then record its
sha256 (printed) in LAB_NOTES before the arm session.
"""

from dataclasses import asdict
import hashlib
import json

import numpy as np

import config
from experiments.throw.f1_plan import edge_metrics, runs, step_envelope, throw_range_upper_bound
from sim.servo_model_v2 import FITTED, JointLoad, simulate_hold

PATH = config.THROW_F1_DIR / "forecast_v2.json"
SAVE_EVERY = 5  # keep every 5th 1 ms sample in the file (5 ms grid)


def forecast_run(load, run, state):
    """Returns (record, final state). Times relative to the step command."""
    motor, p = run["motor"], config.THROW_F1_P_GAIN
    start = run["start"][motor]
    goal = start + run["step"]
    pieces, edges = [], {}
    t_offset = -config.THROW_F1_HOLD_BEFORE_S
    for name, before, after, duration in (
            ("hold", start, start, config.THROW_F1_HOLD_BEFORE_S),
            ("step", start, goal, config.THROW_F1_HOLD_UP_S),
            ("back", goal, start, config.THROW_F1_HOLD_BACK_S)):
        t, x, v = simulate_hold(load, p, before, after, *state, duration)
        state = (x[-1], v)
        if name != "hold":
            edges[name] = edge_metrics(t, x, before, after)
        pieces.append((t[:-1] + t_offset, x[:-1]))
        t_offset += duration
    t = np.concatenate([p[0] for p in pieces])[::SAVE_EVERY]
    x = np.concatenate([p[1] for p in pieces])[::SAVE_EVERY]
    low, high = step_envelope(run)
    record = {"motor": motor, "start": start, "goal": goal, "edges": edges,
              "inside_envelope": bool(x.min() >= low and x.max() <= high),
              "t": np.round(t, 4).tolist(), "position": np.round(x, 2).tolist()}
    return record, state


def main():
    if PATH.exists():
        raise SystemExit(f"{PATH} exists: a frozen forecast is never overwritten.")
    out = {"model": "servo_model_v2 stand-alone, FITTED", "v2_parameters": asdict(FITTED),
           "p_gain": config.THROW_F1_P_GAIN, "runs": {}}
    loads, states = {}, {}
    print(f"{'run':<22} {'peak step':>10} {'peak back':>10} {'t90':>6} {'overshoot':>9} "
          f"{'stop':>6}   (counts/s, s, counts)")
    for run in runs():
        motor = run["motor"]
        if motor not in loads:
            loads[motor] = JointLoad.from_pose(run["start"], motor)
            states[motor] = (float(run["start"][motor]), 0.0)
        record, states[motor] = forecast_run(loads[motor], run, states[motor])
        out["runs"][run["name"]] = record
        e = record["edges"]
        print(f"{run['name']:<22} {e['step']['peak_speed']:>10.0f} {e['back']['peak_speed']:>10.0f} "
              f"{e['step']['t90']:>6.3f} {e['step']['overshoot']:>9.1f} {e['step']['stop_error']:>+6.1f}"
              + ("" if record["inside_envelope"] else "   LEAVES THE SCREENED ENVELOPE"))
    peaks = {}
    for joint in config.THROW_F1_JOINTS:
        names = [n for n, r in out["runs"].items()
                 if r["motor"] == joint["motor"] and n.endswith(f"A{max(config.THROW_F1_AMPLITUDES)}")]
        peaks[joint["motor"]] = float(np.median([out["runs"][n]["edges"]["step"]["peak_speed"] for n in names]))
    out["throw_bound"] = {"peak_speeds": {str(m): v for m, v in peaks.items()},
                          **throw_range_upper_bound(peaks)}
    b = out["throw_bound"]
    print(f"\nThrow bound with v2's 1200-count peaks: flat range {b['flat_range_m']:.2f} m "
          f"(release {b['flat']['release_speed_m_s']:.2f} m/s at {b['flat']['release_angle_deg']:.0f} deg); "
          f"landing on the table up to {b['table_range_m']:.2f} m from the base (description only)")
    config.THROW_F1_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out)
    with open(PATH, "x") as f:
        f.write(text)
    print(f"Wrote {PATH}\nsha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
