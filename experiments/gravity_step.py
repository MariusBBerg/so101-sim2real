"""Exp 7: does gravity matter for a loaded joint (elbow), and does our sim get it right?

Two hypotheses, both with the parameters fitted on the base (exp 2), no refitting:
  H1 gravity acts:        MuJoCo + fitted servo ("acceleration" mode). Gravity pulls; the
                          servo's finite stiffness lets the joint sag while holding.
  H2 gravity compensated: stand-alone model, no gravity at all (like the base joint).
Pre-registered rule: lower mean RMSE over all runs wins by >= WIN_MARGIN counts.
Also reported: holding sag (before the step) and stopping error, real vs H1.

Run from the repo root:  .venv/bin/python -m experiments.gravity_step
Output: outputs/gravity_step.png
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

WIN_MARGIN = 1.0  # counts of mean RMSE


def rmse(a, b):
    return math.sqrt(np.mean((a - b) ** 2))


def settled(t, q):
    """Position at the end of a hold: median of the last 0.2 s of the window."""
    return np.median(q[t > t[-1] - 0.2])


def main():
    params = load_params()
    fit_params = [params[n] for n in ("k", "kd", "U", "c", "f")]
    data_dir = config.DATA_DIR / "exp7_elbow"
    print(f"Data: {data_dir}\n")
    print(f"{'P':>3} {'amp':>4} {'RMSE H1':>8} {'RMSE H2':>8} | {'sag real':>8} {'sag H1':>7} | "
          f"{'stop up real':>12} {'H1':>6} | {'stop back real':>14} {'H1':>6}")
    totals = {"H1 gravity acts": [], "H2 gravity compensated": []}
    fig, axes = plt.subplots(len(config.HISTORIC_AMPLITUDES), len(config.STEP_P_VALUES),
                             figsize=(11, 11), sharex=True)
    for col, p_gain in enumerate(config.STEP_P_VALUES):
        for row, amplitude in enumerate(config.HISTORIC_AMPLITUDES):
            if not (data_dir / f"pan_step_real_P{p_gain}_A{amplitude}.json").exists():
                continue
            log, segments = load_segments(p_gain, amplitude, data_dir)
            meta = log["meta"]
            motor = meta["motor"]
            pose = {int(k): v for k, v in meta["start_pose"].items()}
            h1, h2 = [], []
            for seg in segments:
                h2.append(simulate_segment(seg, p_gain, params["delay_s"], *fit_params))
                q, _ = simulate_mujoco(pose, seg, p_gain, params, mode="acceleration", motor=motor)
                h1.append(q)
            real = np.concatenate([s["q"] for s in segments])
            e1 = rmse(np.concatenate(h1), real)
            e2 = rmse(np.concatenate(h2), real)
            totals["H1 gravity acts"].append(e1)
            totals["H2 gravity compensated"].append(e2)

            up, back = segments
            sag_real = up["x0"] - up["goal_before"]          # held goal vs where it sat
            # H1 starts from the real x0, so its own holding sag is read off where it
            # settles at the end of the "back" hold.
            sag_h1 =settled(back["t"], h1[1]) - back["goal_after"]
            stop_up_real = settled(up["t"], up["q"]) - up["goal_after"]
            stop_up_h1 = settled(up["t"], h1[0]) - up["goal_after"]
            stop_back_real = settled(back["t"], back["q"]) - back["goal_after"]
            print(f"{p_gain:>3} {amplitude:>4} {e1:>8.2f} {e2:>8.2f} | {sag_real:>+8.1f} {sag_h1:>+7.1f} | "
                  f"{stop_up_real:>+12.1f} {stop_up_h1:>+6.1f} | {stop_back_real:>+14.1f} {sag_h1:>+6.1f}")

            ax = axes[row, col]
            for seg, q1, q2, offset in ((up, h1[0], h2[0], 0.0), (back, h1[1], h2[1], 1.5)):
                ax.plot(seg["t"] + offset, seg["q"], color="tab:blue", label="real" if offset == 0 else None)
                ax.plot(seg["t"] + offset, q1, color="tab:red", ls=":", label="H1 gravity acts" if offset == 0 else None)
                ax.plot(seg["t"] + offset, q2, color="tab:green", ls="--", label="H2 compensated" if offset == 0 else None)
            ax.set_title(f"motor {motor}, P={p_gain}, {amplitude} counts (up, then back at 1.5 s)", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.ROOT / "outputs" / "gravity_step.png", dpi=110)

    if not totals["H1 gravity acts"]:
        print("No runs found.")
        return
    print("\nsag = where the joint sits while holding, minus its goal. stop = same, after a step.")
    means = {name: np.mean(values) for name, values in totals.items()}
    for name, value in means.items():
        print(f"Mean RMSE, {name}: {value:.2f} counts")
    winner, loser = min(means, key=means.get), max(means, key=means.get)
    if means[loser] - means[winner] >= WIN_MARGIN:
        print(f"Winner by the pre-registered rule: {winner}")
    else:
        print(f"Inconclusive: difference {means[loser] - means[winner]:.2f} < margin {WIN_MARGIN}")
    print("Plot:", config.ROOT / "outputs" / "gravity_step.png")


if __name__ == "__main__":
    main()
