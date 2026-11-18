"""Evaluate the frozen v2 shoulder transfer with the session's continuous command history."""

from dataclasses import asdict
import json

import numpy as np

import config
from experiments.predict_servo_model_v2 import BACK, GAIN_SETTLE, HOLD, UP
from experiments.servo_model_v2_steps import read_run, rmse, stop_error
from sim.servo_model_v2 import FITTED, JointLoad, simulate_hold

DATA_DIR = config.DATA_DIR / "exp10_lift"
if not DATA_DIR.exists():  # pre-rebase worktree, with the logs in the main checkout
    DATA_DIR = config.ROOT.parent / "Robotics" / "data" / "exp10_lift"


def main():
    registration = json.loads((config.ROOT / "notes/servo_model_v2_predictions.json").read_text())
    if asdict(FITTED) != registration["v2_parameters"]:
        raise ValueError("Shoulder transfer requires the registered parameters")
    state = None
    scores = []
    print("P amp  step RMSE  back RMSE  pooled RMSE   step stop real/v2   back stop real/v2")
    for p in (16, 32):
        for amp in (50, 100):
            meta, (step, back) = read_run(DATA_DIR / f"pan_step_real_P{p}_A{amp}.json")
            pose = meta["start_pose"]
            if (meta["motor"], meta["p_gain"], step.after - step.before) != (2, p, amp):
                raise ValueError("Unexpected motor, gain or amplitude")
            load = JointLoad.from_pose(pose, 2)
            if state is None:
                state = (pose["2"], 0.0)
            _, x, v = simulate_hold(load, p, step.before, step.before, *state, GAIN_SETTLE + HOLD)
            state = (x[-1], v)
            errors, stops = [], []
            for s, duration in ((step, UP), (back, BACK)):
                t, x, v = simulate_hold(load, p, s.before, s.after, *state, duration)
                state = (x[-1], v)
                prediction = np.interp(s.t, t, x)
                errors.append(prediction - s.q)
                stops.extend(stop_error(s.t, q, s.after) for q in (s.q, prediction))
            scores.append(rmse(errors))
            print(f"{p} {amp:3}", *(f"{v:10.3f}" for v in
                                   (rmse(errors[:1]), rmse(errors[1:]), scores[-1], *stops)))
    print(f"Mean of four pooled RMSEs {np.mean(scores):.3f} counts")


if __name__ == "__main__":
    main()
