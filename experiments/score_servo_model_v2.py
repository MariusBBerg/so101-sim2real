"""Score the committed forecasts against new logs. Set DATA_DIRS to their folders.

Run from the worktree root with python -m experiments.score_servo_model_v2.
No simulator, fitting code or measurement-conditioned initialization is used.
"""

import hashlib
import json

import numpy as np

import config
from experiments.servo_model_v2_steps import EDGES, read_run, rmse, stop_error

PREDICTIONS = config.ROOT / "notes/servo_model_v2_predictions.json"
REGISTERED_SHA256 = "ef54b8dddde5213f4086b26ea39319f50e6a6d93a327c905ad7a5861117787f7"
DATA_DIRS = {
    "base": config.DATA_DIR / "servo_model_v2_base",
    "elbow": config.DATA_DIR / "servo_model_v2_elbow",
}
MODELS = ("current", "v2")


def score_run(path, times, pose, run):
    meta, segments = read_run(path)
    step = segments[0]
    amplitude = run["amplitude_counts"]
    if (meta.get("motor") != pose["motor"] or meta.get("p_gain") != run["p_gain"]
            or step.after - step.before != amplitude
            or meta.get("amplitude", amplitude) != amplitude):
        raise ValueError(f"{path}: logged motor, gain or commanded step differs from registration")
    offset = step.before - pose["initial_goal_counts"]
    observed_stops = [stop_error(s.t, s.q, s.after) for s in segments]
    scores = {}
    for name in MODELS:
        full, motion, stops = [], [], []
        for edge, seg in zip(EDGES, segments):
            phase = run[edge]
            if phase["goal_counts"] + offset != seg.after:
                raise ValueError(f"{path}: unexpected {edge} goal")
            prediction = phase[name]
            q = np.asarray(prediction["position_counts"])
            residual = np.interp(seg.t, times, q) + offset - seg.q
            full.append(residual)
            motion.append(residual[seg.t <= 0.6])
            stops.append(prediction["stop_error_counts"])
        scores[name] = {
            "rmse": rmse(full), "motion_rmse": rmse(motion), "stops": stops,
            "stop_delta": np.subtract(stops, observed_stops),
        }
    return observed_stops, scores


def main():
    content = PREDICTIONS.read_bytes()
    if hashlib.sha256(content).hexdigest() != REGISTERED_SHA256:
        raise ValueError("Forecast file differs from the registration in Git commit 1207989")
    registration = json.loads(content)
    times = np.asarray(registration["t_s"])
    totals, missing = [], []
    print("RMSE columns pool step and back. Stop pairs are step / back, in counts.")
    print("pose   P   amp model    RMSE  motion  observed stops  predicted stops  pred minus obs")
    for label, pose in registration["poses"].items():
        for run in pose["runs"]:
            p, amp = run["p_gain"], run["amplitude_counts"]
            path = DATA_DIRS[label] / f"pan_step_real_P{p}_A{amp}.json"
            if not path.is_file():
                missing.append(path)
                continue
            observed, scores = score_run(path, times, pose, run)
            totals.append(scores)
            for name in MODELS:
                s = scores[name]
                pairs = [f"{a:+6.2f}/{b:+6.2f}" for a, b in
                         (observed, s["stops"], s["stop_delta"])]
                print(f"{label:5} {p:2} {amp:4} {name:7} {s['rmse']:5.2f} "
                      f"{s['motion_rmse']:6.2f}  " + "   ".join(pairs))
    if missing:
        print(f"Incomplete forecast set. Scored {len(totals)} of {len(totals) + len(missing)}.")
        for path in missing:
            print("Missing", path)
        return 1
    for name in MODELS:
        full = np.mean([r[name]["rmse"] for r in totals])
        motion = np.mean([r[name]["motion_rmse"] for r in totals])
        stop_mae = np.mean([np.abs(r[name]["stop_delta"]) for r in totals])
        print(f"{name}: mean run RMSE {full:.2f}, mean motion RMSE {motion:.2f}, "
              f"mean absolute stop discrepancy {stop_mae:.2f} counts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
