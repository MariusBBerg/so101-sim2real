"""Does the fitted servo model transfer to a different arm pose? (no refitting)

Two hypotheses, both using the parameters fitted in the rest pose (exp 2):
  acceleration: the servo produces a fixed acceleration -> stand-alone model, pose-independent
  torque:       the servo produces a fixed torque       -> MuJoCo model, inertia from the pose
Pre-registered rule: lower mean RMSE over all runs in data/exp5_extended wins, by at least
WIN_MARGIN counts. In the rest pose (where both must agree) they differ by 0.1, so smaller
differences are noise -> inconclusive.

Run from the repo root:  .venv/bin/python -m experiments.pose_transfer
Output: outputs/pose_transfer.png
"""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from experiments.servo_model import load_segments, simulate_segment
from experiments.servo_model_mujoco import simulate_mujoco
from sim.fitted_servo import load_params

REST_POSE_INERTIA = 0.03002
WIN_MARGIN = 1.0  # counts of mean RMSE


def rmse(a, b):
    return math.sqrt(np.mean((a - b) ** 2))


def main():
    params = load_params()
    fit_params = [params[n] for n in ("k", "kd", "U", "c", "f")]
    data_dir = config.DATA_DIR / "exp5_extended"
    print(f"Data: {data_dir}")
    print(f"{'P':>3} {'amp':>4} {'RMSE accel-hyp':>15} {'RMSE torque-hyp':>16}")
    totals = {"acceleration": [], "torque": []}
    fig, axes = plt.subplots(len(config.HISTORIC_AMPLITUDES), len(config.STEP_P_VALUES),
                             figsize=(11, 11), sharex=True)
    inertia = None
    for col, p_gain in enumerate(config.STEP_P_VALUES):
        for row, amplitude in enumerate(config.HISTORIC_AMPLITUDES):
            if not (data_dir / f"pan_step_real_P{p_gain}_A{amplitude}.json").exists():
                continue
            log, segments = load_segments(p_gain, amplitude, data_dir)
            pose = {int(k): v for k, v in log["meta"]["start_pose"].items()}
            accel_runs, torque_runs = [], []
            for seg in segments:
                accel_runs.append(simulate_segment(seg, p_gain, params["delay_s"], *fit_params))
                q, servo = simulate_mujoco(pose, seg, p_gain, params, mode="torque")
                torque_runs.append(q)
                inertia = servo.inertia
            real = np.concatenate([s["q"] for s in segments])
            e_acc = rmse(np.concatenate(accel_runs), real)
            e_tor = rmse(np.concatenate(torque_runs), real)
            totals["acceleration"].append(e_acc)
            totals["torque"].append(e_tor)
            print(f"{p_gain:>3} {amplitude:>4} {e_acc:>15.2f} {e_tor:>16.2f}")

            up = segments[0]
            ax = axes[row, col]
            ax.plot(up["t"], up["q"], label="real", color="tab:blue")
            ax.plot(up["t"], accel_runs[0], label="acceleration hyp.", color="tab:green", ls="--")
            ax.plot(up["t"], torque_runs[0], label="torque hyp. (MuJoCo)", color="tab:red", ls=":")
            ax.axhline(amplitude, color="gray", lw=0.8)
            ax.set_title(f"P={p_gain}, {amplitude} counts", fontsize=10)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.ROOT / "outputs" / "pose_transfer.png", dpi=110)

    if inertia is None:
        print("No runs found.")
        return
    print(f"\nBase inertia in this pose: {inertia:.4f} kg*m^2 ({inertia / REST_POSE_INERTIA:.2f}x rest)")
    for name, values in totals.items():
        print(f"Mean RMSE, {name} hypothesis: {np.mean(values):.2f} counts")
    means = {name: np.mean(values) for name, values in totals.items()}
    winner = min(means, key=means.get)
    loser = max(means, key=means.get)
    if means[loser] - means[winner] >= WIN_MARGIN:
        print(f"Winner by the pre-registered rule: {winner} hypothesis")
    else:
        print(f"Inconclusive: difference {means[loser] - means[winner]:.2f} < margin {WIN_MARGIN}")
    print("Plot:", config.ROOT / "outputs" / "pose_transfer.png")


if __name__ == "__main__":
    main()
