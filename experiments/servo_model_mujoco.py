"""Check: does the fitted servo model reproduce the real steps when run inside MuJoCo?

Compares, per run: real arm vs stand-alone fitted model vs fitted model in MuJoCo.
If MuJoCo matches the stand-alone model, the integration is correct. Differences point
at what MuJoCo does differently (mainly its soft-constraint friction).

Run from the repo root:  .venv/bin/python -m experiments.servo_model_mujoco
Output: outputs/servo_model_mujoco.png
"""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import config
from experiments.pan_step_sim import counts_to_sim_angles
from experiments.servo_model import WINDOW, load_segments, simulate_segment
from sim.fitted_servo import COUNTS_TO_RAD, MODEL_PATH, STALL_TORQUE, FittedServo, load_params

OUT = config.ROOT / "outputs"


def simulate_mujoco(start_pose, seg, p_gain, params, mode="acceleration", motor=1):
    joint = motor - 1
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.opt.timestep = config.SIM_TIMESTEP
    data = mujoco.MjData(model)
    angles = counts_to_sim_angles(start_pose)
    # Real data is relative to the start pose; the segment may start a few counts off it.
    start_rad = angles[joint]
    angles[joint] = start_rad + seg["x0"] * COUNTS_TO_RAD
    data.qpos[:6] = angles
    data.ctrl[:6] = angles  # other joints keep their stock actuators, holding the pose
    servo = FittedServo(model, data, joint, p_gain, params, mode)

    goal_before = start_rad + seg["goal_before"] * COUNTS_TO_RAD
    goal_after = start_rad + seg["goal_after"] * COUNTS_TO_RAD
    times, positions = [0.0], [seg["x0"]]
    while data.time < WINDOW:
        goal = goal_after if data.time >= params["delay_s"] else goal_before
        data.ctrl[joint] = servo.torque(goal, data.qpos[joint], data.qvel[joint])
        mujoco.mj_step(model, data)
        times.append(data.time)
        positions.append((data.qpos[joint] - start_rad) / COUNTS_TO_RAD)
    return np.interp(seg["t"], times, positions), servo


def rmse(a, b):
    return math.sqrt(np.mean((a - b) ** 2))


def main():
    params = load_params()
    fit_params = [params[n] for n in ("k", "kd", "U", "c", "f")]
    print(f"{'P':>3} {'amp':>4} {'split':>8} {'real vs model':>14} {'real vs MuJoCo':>15} "
          f"{'model vs MuJoCo':>16} {'real final':>11} {'MuJoCo final':>13}")
    fig, axes = plt.subplots(len(config.HISTORIC_AMPLITUDES), len(config.STEP_P_VALUES),
                             figsize=(11, 11), sharex=True)
    servo = None
    for col, p_gain in enumerate(config.STEP_P_VALUES):
        for row, amplitude in enumerate(config.HISTORIC_AMPLITUDES):
            log, segments = load_segments(p_gain, amplitude)
            pose = {int(k): v for k, v in log["meta"]["start_pose"].items()}
            model_runs, mujoco_runs = [], []
            for seg in segments:
                model_runs.append(simulate_segment(seg, p_gain, params["delay_s"], *fit_params))
                q, servo = simulate_mujoco(pose, seg, p_gain, params)
                mujoco_runs.append(q)
            real = np.concatenate([s["q"] for s in segments])
            stand_alone = np.concatenate(model_runs)
            in_mujoco = np.concatenate(mujoco_runs)
            up = segments[0]
            tail = up["t"] > 1.0
            split = "fit" if amplitude in config.HISTORIC_FIT_AMPLITUDES else "held-out"
            print(f"{p_gain:>3} {amplitude:>4} {split:>8} {rmse(stand_alone, real):>14.2f} "
                  f"{rmse(in_mujoco, real):>15.2f} {rmse(in_mujoco, stand_alone):>16.2f} "
                  f"{np.median(up['q'][tail]) - amplitude:>+11.1f} "
                  f"{np.median(mujoco_runs[0][tail]) - amplitude:>+13.1f}")

            ax = axes[row, col]
            ax.plot(up["t"], up["q"], label="real", color="tab:blue")
            ax.plot(up["t"], model_runs[0], label="fitted (stand-alone)", color="tab:green", ls="--")
            ax.plot(up["t"], mujoco_runs[0], label="fitted (MuJoCo)", color="tab:red", ls=":")
            ax.axhline(amplitude, color="gray", lw=0.8)
            ax.set_title(f"P={p_gain}, {amplitude} counts ({split})", fontsize=10)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "servo_model_mujoco.png", dpi=110)

    print(f"\nEffective pan inertia in this pose: {servo.inertia:.5f} kg*m^2")
    print(f"Implied peak motor torque: {servo.peak_torque():.3f} N*m "
          f"(stall torque cap used by Menagerie: {STALL_TORQUE} N*m)")
    print("Plot:", OUT / "servo_model_mujoco.png")


if __name__ == "__main__":
    main()
