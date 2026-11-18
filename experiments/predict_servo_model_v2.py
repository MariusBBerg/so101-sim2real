"""Reproduce the frozen 150/300-count forecasts using historical setup metadata."""

from dataclasses import asdict
import json
import math

import numpy as np

import config
from experiments.servo_model import DT as CURRENT_DT
from experiments.servo_model_v2_steps import stop_error
from sim.fitted_servo import load_params
from sim.servo_model_v2 import FITTED, JointLoad, simulate_hold

OUTPUT = config.ROOT / "notes/servo_model_v2_predictions.json"
REFERENCES = {"base": "data/exp2/pan_step_real_P16_A50.json",
              "elbow": "data/exp7_elbow/pan_step_real_P16_A50.json"}
GAINS = (16, 32)
AMPLITUDES = (150, 300)
T = np.arange(241) / 200
GAIN_SETTLE, HOLD, UP, BACK = 0.5, 1.0, 1.5, 1.5


def current_hold(params, p, before, after, x0, v0, duration):
    """The existing simulate_segment recurrence, with full holds and state carry.

    The original entry point fixes the horizon to 1.2 s and always starts at rest.
    Keep its explicit Euler velocity update and its zero-crossing convention.
    """
    t = np.arange(round(duration / CURRENT_DT) + 1) * CURRENT_DT
    x, v = float(x0), float(v0)
    xs = np.empty(len(t))
    xs[0] = x
    for i, now in enumerate(t[:-1], start=1):
        goal = before if now < params["delay_s"] else after
        drive = params["k"] * p * (goal - x) - params["kd"] * v
        drive = max(-params["U"], min(params["U"], drive))
        if v != 0 or abs(drive) > params["f"]:
            friction = math.copysign(params["f"], v if v != 0 else drive)
            new_v = v + CURRENT_DT * (drive - params["c"] * v - friction)
            v = 0.0 if v != 0 and (new_v > 0) != (v > 0) else new_v
            x += CURRENT_DT * v
        xs[i] = x
    return t, xs, v


def forecast(pose, motor, initial_goal, old):
    load = JointLoad.from_pose(pose, motor)
    models = {"v2": (simulate_hold, load), "current": (current_hold, old)}
    states = {name: (pose[str(motor)], 0.0) for name in models}
    results = []
    for p in GAINS:
        for amp in AMPLITUDES:
            run = {"p_gain": p, "amplitude_counts": amp}
            intervals = (("hold", initial_goal, initial_goal, GAIN_SETTLE + HOLD),
                         ("step", initial_goal, initial_goal + amp, UP),
                         ("back", initial_goal + amp, initial_goal, BACK))
            for edge, before, after, duration in intervals:
                if edge != "hold":
                    run[edge] = {"goal_counts": after}
                for name, (simulate, setup) in models.items():
                    t, x, v = simulate(setup, p, before, after, *states[name], duration)
                    states[name] = (x[-1], v)
                    if edge == "hold":
                        continue
                    positions = np.interp(T, t, x).round(5)
                    peak = np.max(np.abs(positions[4:] - positions[:-4])) / 0.020
                    run[edge][name] = {
                        "position_counts": positions.tolist(),
                        "stop_error_counts": round(stop_error(T, positions, after), 5),
                        "peak_speed_counts_s": round(float(peak), 3),
                    }
            results.append(run)
    return results


def registration():
    old = load_params()
    record = {
        "version": 1,
        "protocol": {
            "run_order_per_pose": "P16 +150, P16 +300, P32 +150, P32 +300",
            "gain_settle_before_logging_s": GAIN_SETTLE,
            "logged_holds_s": [HOLD, UP, BACK],
            "initial_state": "Recorded start_pose at rest before first gain settle. Each model carries its own position and speed through subsequent holds and gain changes.",
            "goal_origin": "First commanded goal from the reference log (elbow held_pose).",
            "position_counts": "Absolute encoder counts at the nominal pose, 4096 per turn.",
            "t_s": "Seconds since the first logged sample carrying the changed goal.",
            "stop_error_counts": "Median position minus the phase goal, 1.0 through 1.2 s inclusive.",
            "peak_speed_counts_s": "Maximum absolute 20 ms secant speed on the frozen 5 ms grid.",
            "scoring": "Translate both forecasts by actual initial commanded goal minus nominal initial commanded goal. Linearly interpolate frozen curves to native sample times. Pool both edges for full RMSE (0 to 1.2 s) and motion RMSE (0 to 0.6 s). Report signed real and predicted stops and their differences by edge. Average run RMSEs equally across the eight conditions.",
        },
        "t_s": T.tolist(),
        "v2_parameters": asdict(FITTED),
        "current_parameters": {k: old[k] for k in ("delay_s", "k", "kd", "U", "c", "f")},
        "poses": {},
    }
    for name, source in REFERENCES.items():
        reference = json.loads((config.ROOT / source).read_text())
        meta = reference["meta"]
        pose, motor, goal = meta["start_pose"], meta["motor"], reference["goal"][0]
        record["poses"][name] = {
            "reference_log": source, "motor": motor, "start_pose": pose,
            "initial_goal_counts": goal, "runs": forecast(pose, motor, goal, old),
        }
    return record


def main():
    content = json.dumps(registration(), indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        if OUTPUT.read_text() != content:
            raise SystemExit(f"Frozen forecast differs from regeneration. Preserved {OUTPUT}.")
        print(f"Reproduced {OUTPUT} exactly")
        return
    with OUTPUT.open("x") as file:
        file.write(content)
    print(f"Registered eight runs in {OUTPUT}")


if __name__ == "__main__":
    main()
