"""Fit a simple STS3215 servo model to the real step responses, then test it.

Model (units: encoder counts and seconds):
    goal seen by servo = commanded goal, delayed by `delay`
    drive              = clip(k * P * error - kd * speed, -U, U)   firmware PD, saturating
    acceleration       = drive - c * speed - f * sign(speed)
    if stopped and |drive| <= f: stay stopped              static friction

Fitted on config.HISTORIC_FIT_AMPLITUDES only; evaluated on all amplitudes.
Baseline: the stock MuJoCo Menagerie model (experiments/pan_step_sim.py).

Run from the repo root:  .venv/bin/python -m experiments.servo_model
Output: outputs/servo_model_fit.png, sim/servo_params.json
"""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import config
from experiments.pan_step_sim import counts_to_sim_angles
from experiments.pan_step_sim import simulate as simulate_menagerie
import mujoco

from experiments.pan_step_sim import counts_to_sim_angles
from sim.fitted_servo import MODEL_PATH, PARAMS_PATH, effective_inertia

OUT = config.ROOT / "outputs"
FIT_DATA_DIR = config.DATA_DIR / "exp2"  # the model is always fitted on exp 2
DT = 0.002                         # model integration step, s
WINDOW = 1.2                       # seconds simulated after each goal change
# Delay is fixed at the value measured directly in exp 2 (first 1-count move, ~74 ms).
# Fitting it is poorly identified: fit RMSE only goes 3.24 -> 3.53 counts from 50 to 75 ms,
# because an earlier start trades off against slower acceleration (U).
DELAY_GRID = [0.074]
PARAM_NAMES = ["k", "kd", "U", "c", "f"]
INITIAL = [30.0, 30.0, 3e4, 5.0, 2000.0]


def load_segments(p_gain, amplitude, data_dir=FIT_DATA_DIR):
    """Split one run into its two goal changes (up and back).
    Each segment: real times (s since goal change), real positions, start pose, goals."""
    d = json.loads((data_dir / f"pan_step_real_P{p_gain}_A{amplitude}.json").read_text())
    start = d["meta"]["start_pose"][str(d["meta"].get("motor", 1))]
    t = np.array(d["t"])
    q = np.array(d["position"], float) - start
    goal = np.array(d["goal"], float) - start
    segments = []
    for i in np.flatnonzero(np.diff(goal) != 0) + 1:   # indices where the goal changed
        t0 = t[i]
        before = (t > t0 - 0.05) & (t < t0)
        window = (t >= t0) & (t < t0 + WINDOW)
        segments.append({
            "t": t[window] - t0,
            "q": q[window],
            "x0": np.median(q[before]),
            "goal_before": goal[i - 1],
            "goal_after": goal[i],
        })
    return d, segments


def simulate_segment(seg, p_gain, delay, k, kd, U, c, f):
    """Integrate the model (semi-implicit Euler) and sample it at the real timestamps."""
    steps = int(WINDOW / DT)
    x, v = seg["x0"], 0.0
    xs = np.empty(steps + 1)
    xs[0] = x
    for n in range(steps):
        goal = seg["goal_after"] if n * DT >= delay else seg["goal_before"]
        drive = max(-U, min(U, k * p_gain * (goal - x) - kd * v))
        if v == 0.0:
            if abs(drive) <= f:
                xs[n + 1] = x
                continue
            acc = drive - math.copysign(f, drive)
        else:
            acc = drive - c * v - math.copysign(f, v)
        v_new = v + acc * DT
        if v != 0.0 and (v_new > 0) != (v > 0):  # crossing zero speed: friction sticks it
            v_new = 0.0
        v = v_new
        x += v * DT
        xs[n + 1] = x
    return np.interp(seg["t"], np.arange(steps + 1) * DT, xs)


def residuals(log_params, delay, data):
    k, kd, U, c, f = np.exp(log_params)
    res = []
    for p_gain, segments in data:
        for seg in segments:
            sim = simulate_segment(seg, p_gain, delay, k, kd, U, c, f)
            res.append((sim - seg["q"])[::8])  # every 8th sample (~4 ms) is plenty
    return np.concatenate(res)


def fit(data):
    best = None
    for delay in DELAY_GRID:
        result = least_squares(residuals, np.log(INITIAL), args=(delay, data))
        rmse = math.sqrt(np.mean(result.fun ** 2))
        print(f"  delay {delay*1000:.0f} ms -> fit RMSE {rmse:.2f} counts", flush=True)
        if best is None or rmse < best[0]:
            best = (rmse, delay, np.exp(result.x))
    return best


def rmse(a, b):
    return math.sqrt(np.mean((a - b) ** 2))


def menagerie_segments(meta, p_gain, amplitude, segments):
    """Stock MuJoCo model on the same command, sampled like the real data."""
    pose = {int(k): v for k, v in meta["start_pose"].items()}
    t_sim, q_sim = simulate_menagerie(counts_to_sim_angles(pose), p_gain, amplitude, meta.get("motor", 1))
    goal_times = (config.STEP_HOLD_BEFORE, config.STEP_HOLD_BEFORE + config.STEP_HOLD_UP)
    return [np.interp(seg["t"] + t0, t_sim, q_sim) for seg, t0 in zip(segments, goal_times)]


def main():
    fit_data = [(p, load_segments(p, a)[1])
                for p in config.STEP_P_VALUES for a in config.HISTORIC_FIT_AMPLITUDES]
    print("Fitting on amplitudes", config.HISTORIC_FIT_AMPLITUDES, "...")
    fit_rmse, delay, (k, kd, U, c, f) = fit(fit_data)
    # Inertia of the joint in the pose the data was recorded in. Turns the fitted
    # accelerations into torques (see sim/fitted_servo.py).
    fit_meta = load_segments(16, 50)[0]["meta"]
    fit_pose = {int(k): v for k, v in fit_meta["start_pose"].items()}
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:6] = counts_to_sim_angles(fit_pose)
    fit_inertia = effective_inertia(model, data, fit_meta.get("motor", 1) - 1)
    params = {"fit_inertia": fit_inertia, "delay_s": delay, "k": k, "kd": kd, "U": U, "c": c, "f": f, "fit_rmse_counts": fit_rmse}
    PARAMS_PATH.write_text(json.dumps(params, indent=2))
    print("\nFitted:", {name: round(v, 4) for name, v in params.items()})
    print(f"  implied max speed U/c = {U / c:.0f} counts/s; "
          f"stopping error f/(kP) = {f / (k * 16):.1f} (P16), {f / (k * 32):.1f} (P32) counts")

    print(f"\n{'P':>3} {'amp':>4} {'split':>8} {'RMSE fitted':>12} {'RMSE stock':>11} "
          f"{'real final':>11} {'model final':>12}")
    fig, axes = plt.subplots(len(config.HISTORIC_AMPLITUDES), len(config.STEP_P_VALUES),
                             figsize=(11, 11), sharex=True)
    for col, p_gain in enumerate(config.STEP_P_VALUES):
        for row, amplitude in enumerate(config.HISTORIC_AMPLITUDES):
            meta, segments = load_segments(p_gain, amplitude)
            fitted = [simulate_segment(s, p_gain, delay, k, kd, U, c, f) for s in segments]
            stock = menagerie_segments(meta["meta"], p_gain, amplitude, segments)
            real_all = np.concatenate([s["q"] for s in segments])
            split = "fit" if amplitude in config.HISTORIC_FIT_AMPLITUDES else "held-out"
            up = segments[0]
            tail = up["t"] > 1.0
            print(f"{p_gain:>3} {amplitude:>4} {split:>8} "
                  f"{rmse(np.concatenate(fitted), real_all):>12.2f} "
                  f"{rmse(np.concatenate(stock), real_all):>11.2f} "
                  f"{np.median(up['q'][tail]) - amplitude:>+11.1f} "
                  f"{np.median(fitted[0][tail]) - amplitude:>+12.1f}")

            ax = axes[row, col]
            ax.plot(up["t"], up["q"], label="real", color="tab:blue")
            ax.plot(up["t"], fitted[0], label="fitted model", color="tab:green", ls="--")
            ax.plot(up["t"], stock[0], label="stock MuJoCo", color="tab:orange", alpha=0.6)
            ax.axhline(amplitude, color="gray", lw=0.8)
            ax.set_title(f"P={p_gain}, {amplitude} counts ({split})", fontsize=10)
            if col == 0:
                ax.set_ylabel("counts")
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time since step command (s)")
    fig.tight_layout()
    fig.savefig(OUT / "servo_model_fit.png", dpi=110)
    print("\nPlot:", OUT / "servo_model_fit.png")


if __name__ == "__main__":
    main()
