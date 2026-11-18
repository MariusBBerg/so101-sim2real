"""Metrics and plots for the real step-response runs (no model fitting yet).

Run from the repo root:  .venv/bin/python -m experiments.pan_step_analyze
Output: outputs/pan_step_amplitudes.png
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config

OUT = config.ROOT / "outputs"


def load(path):
    d = json.loads(path.read_text())
    start = d["meta"]["start_pose"][str(d["meta"].get("motor", 1))]
    t = np.array(d["t"]) - config.STEP_HOLD_BEFORE  # 0 = step command
    q = np.array(d["position"], float) - start
    return t, q


def metrics(t, q, amplitude):
    up = (t >= 0) & (t < config.STEP_HOLD_UP)
    tu, qu = t[up], q[up]
    baseline = q[t < 0].mean()

    def first_time(mask):
        return tu[np.argmax(mask)] * 1000 if mask.any() else float("nan")

    return {
        "dead_ms": first_time(np.abs(qu - baseline) >= 1),
        "t90_ms": first_time(qu - baseline >= 0.9 * amplitude),
        "peak_speed": np.max(np.diff(qu) / np.diff(tu)) if len(tu) > 1 else float("nan"),
        # Relative to the GOAL (start pose + amplitude), not to where the arm happened to sit.
        "final_err": np.median(qu[tu > 1.0]) - amplitude,
    }


def smooth_speed(t, q, window=0.02):
    """Speed from position over a 20 ms window. Raw sample-to-sample diffs are too noisy."""
    j = np.searchsorted(t, t + window)
    ok = j < len(t)
    return np.max((q[j[ok]] - q[ok]) / (t[j[ok]] - t[ok]))


def main():
    print(f"{'P':>3} {'amp':>4} {'split':>8} {'dead ms':>8} {'t90 ms':>7} "
          f"{'peak counts/s':>14} {'final err':>10}")
    fig, axes = plt.subplots(1, len(config.STEP_P_VALUES), figsize=(12, 4.5), sharey=True)
    for ax, p_gain in zip(axes, config.STEP_P_VALUES):
        for amplitude in config.STEP_AMPLITUDES:
            path = config.STEP_DATA_DIR / f"pan_step_real_P{p_gain}_A{amplitude}.json"
            if not path.exists():
                continue
            t, q = load(path)
            m = metrics(t, q, amplitude)
            up = (t >= 0) & (t < config.STEP_HOLD_UP)
            m["peak_speed"] = smooth_speed(t[up], q[up])
            split = "fit" if amplitude in config.STEP_FIT_AMPLITUDES else "held-out"
            print(f"{p_gain:>3} {amplitude:>4} {split:>8} {m['dead_ms']:>8.0f} {m['t90_ms']:>7.0f} "
                  f"{m['peak_speed']:>14.0f} {m['final_err']:>+10.1f}")
            ax.plot(t, q / amplitude, label=f"{amplitude} counts")

        # Repeat check: same 200-count step from experiment 1
        old = config.DATA_DIR / "exp1" / f"pan_step_real_P{p_gain}.json"
        if old.exists():
            t, q = load(old)
            m = metrics(t, q, 200)
            up = (t >= 0) & (t < config.STEP_HOLD_UP)
            m["peak_speed"] = smooth_speed(t[up], q[up])
            print(f"{p_gain:>3} {200:>4} {'exp1':>8} {m['dead_ms']:>8.0f} {m['t90_ms']:>7.0f} "
                  f"{m['peak_speed']:>14.0f} {m['final_err']:>+10.1f}")
            ax.plot(t, q / 200, color="black", ls=":", label="200 (exp 1 repeat)")

        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_xlim(-0.1, 1.0)
        ax.set_title(f"motor {config.STEP_MOTOR}, P={p_gain}: normalized step", fontsize=10)
        ax.set_xlabel("time since step command (s)")
        ax.legend()
    axes[0].set_ylabel("fraction of step")
    fig.tight_layout()
    path = OUT / "pan_step_amplitudes.png"
    fig.savefig(path, dpi=120)
    print("Plot:", path)


if __name__ == "__main__":
    main()
