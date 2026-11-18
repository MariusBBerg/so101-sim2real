"""Throw F1, step 3: score the real runs against the frozen v2 forecast (rules in LAB_NOTES).

R1 (v2 at high speed), per joint: every edge (step and back) of the 800 and 1200 runs has
   |real - v2| / v2 peak speed <= THROW_F1_SPEED_TOLERANCE. Inconclusive if the two 1200 runs
   differ by more than half the tolerance (noise too large for the rule).
R2 (speed ceiling), per joint: real peak(1200) / real peak(400), step edge, below
   THROW_F1_CEILING_RATIO. v2 predicts sqrt(3) = 1.73.
R3 (kill rule): flat throw range from the real 1200 step-edge peaks (median of the two) below
   THROW_F1_MIN_RANGE_M -> rethink the task. Upper bound, see f1_plan.throw_range_upper_bound.

Run from the repo root:  .venv/bin/python -m experiments.throw.f1_score
Output: printed tables, outputs/throw_f1.png
"""

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from experiments.throw.f1_plan import edge_metrics, runs, throw_range_upper_bound

FORECAST = config.THROW_F1_DIR / "forecast_v2.json"
REAL_DIR = config.THROW_F1_DIR / "real"
DEG = 360 / 4096


def real_edges(log, run):
    """Edge metrics of the moving joint, each edge timed from its actual goal write."""
    motor = run["motor"]
    start = run["start"][motor]
    goal = start + run["step"]
    s = log["samples"][str(motor)]
    t, q = np.array(s["t"]), np.array(s["position"], float)
    writes = {w["phase"]: w["t"] for w in log["goal_writes"]}
    return {"step": edge_metrics(t - writes["step"], q, start, goal),
            "back": edge_metrics(t - writes["back"], q, goal, start)}


def score(real_dir=REAL_DIR, forecast_path=FORECAST, plot=True):
    forecast = json.loads(forecast_path.read_text())
    sha = hashlib.sha256(forecast_path.read_bytes()).hexdigest()
    results = {}
    for run in runs():
        path = real_dir / f"{run['name']}.json"
        if not path.exists():
            continue
        log = json.loads(path.read_text())
        if log["meta"]["forecast_sha256"] != sha:
            raise ValueError(f"{path.name}: recorded against a different forecast")
        results[run["name"]] = {"run": run, "log": log, "real": real_edges(log, run),
                                "v2": forecast["runs"][run["name"]]["edges"]}
    if not results:
        print("No real runs yet.")
        return None

    print(f"{'run':<20} {'edge':<5} {'peak real':>9} {'v2':>6} {'error':>7} | {'t90 real':>8} {'v2':>6} | "
          f"{'stop real':>9} {'v2':>6} | {'overshoot':>9}")
    for name, r in results.items():
        for edge in ("step", "back"):
            a, b = r["real"][edge], r["v2"][edge]
            error = a["peak_speed"] / b["peak_speed"] - 1
            r.setdefault("errors", {})[edge] = error
            t90 = f"{a['t90']:.3f}" if a["t90"] is not None else "never"
            print(f"{name:<20} {edge:<5} {a['peak_speed']:>9.0f} {b['peak_speed']:>6.0f} {error:>+7.1%} | "
                  f"{t90:>8} {b['t90']:>6.3f} | {a['stop_error']:>+9.1f} {b['stop_error']:>+6.1f} | "
                  f"{a['overshoot']:>9.1f}")
        meta = r["log"]["meta"]
        print(f"{'':<20} {meta['moving_joint_rate_hz']:.0f} Hz, voltage "
              f"{meta['voltage_before'] / 10:.1f} -> {meta['voltage_after'] / 10:.1f} V, "
              f"inside envelope: {meta['inside_envelope']}")

    tol, top = config.THROW_F1_SPEED_TOLERANCE, max(config.THROW_F1_AMPLITUDES)
    verdicts, peaks = {}, {}
    print()
    for joint in config.THROW_F1_JOINTS:
        motor = joint["motor"]
        mine = {n: r for n, r in results.items() if r["run"]["motor"] == motor}
        by_amp = {}
        for r in mine.values():
            by_amp.setdefault(r["run"]["amplitude"], []).append(r)
        if not {400, 800, top} <= set(by_amp) or len(by_amp[top]) < 2:
            print(f"motor {motor}: incomplete ({len(mine)} runs), no verdict")
            continue
        top_peaks = [r["real"]["step"]["peak_speed"] for r in by_amp[top]]
        noise = abs(top_peaks[0] - top_peaks[1]) / np.mean(top_peaks)
        errors = [e for a in (800, top) for r in by_amp[a] for e in r["errors"].values()]
        if noise > tol / 2:
            r1 = f"INCONCLUSIVE (repeat differs {noise:.1%} > {tol / 2:.1%})"
        else:
            r1 = "PASS" if max(abs(e) for e in errors) <= tol else "FAIL"
        ratio = np.median(top_peaks) / by_amp[400][0]["real"]["step"]["peak_speed"]
        r2 = "CEILING" if ratio < config.THROW_F1_CEILING_RATIO else "no ceiling"
        peaks[motor] = float(np.median(top_peaks))
        verdicts[motor] = {"R1": r1, "R2": r2, "ratio": ratio, "worst_error": max(errors, key=abs),
                           "noise": noise, "peak_1200": peaks[motor]}
        print(f"motor {motor}: R1 v2 within {tol:.0%}: {r1} (worst {verdicts[motor]['worst_error']:+.1%}, "
              f"repeat {noise:.1%}); R2 peak(1200)/peak(400) = {ratio:.2f} -> {r2}; "
              f"1200 peak {peaks[motor]:.0f} counts/s = {peaks[motor] * DEG:.0f} deg/s")

    if len(peaks) == 3:
        bound = throw_range_upper_bound(peaks)
        r3 = "RETHINK" if bound["flat_range_m"] < config.THROW_F1_MIN_RANGE_M else "proceed to F2"
        v2b = forecast["throw_bound"]
        print(f"\nR3 flat throw range (upper bound) {bound['flat_range_m']:.2f} m (v2 forecast "
              f"{v2b['flat_range_m']:.2f} m), threshold {config.THROW_F1_MIN_RANGE_M} m -> {r3}")
        print(f"   release {bound['flat']['release_speed_m_s']:.2f} m/s at "
              f"{bound['flat']['release_angle_deg']:.0f} deg; table landing up to "
              f"{bound['table_range_m']:.2f} m (description only)")
        verdicts["R3"] = {"flat_range_m": bound["flat_range_m"], "verdict": r3}

    if plot:
        fig, axes = plt.subplots(len(config.THROW_F1_JOINTS), 1, figsize=(10, 10))
        for ax, joint in zip(axes, config.THROW_F1_JOINTS):
            motor = joint["motor"]
            for name, r in results.items():
                if r["run"]["motor"] != motor:
                    continue
                s = r["log"]["samples"][str(motor)]
                t0 = {w["phase"]: w["t"] for w in r["log"]["goal_writes"]}["step"]
                line, = ax.plot(np.array(s["t"]) - t0, s["position"], lw=1, label=f"{name} real")
                f = forecast["runs"][name]
                ax.plot(f["t"], f["position"], ls=":", color=line.get_color(), label="v2")
            ax.set_title(f"motor {motor}: real (solid) vs v2 forecast (dotted)", fontsize=9)
            ax.set_ylabel("counts")
        axes[-1].set_xlabel("s from the step command")
        axes[0].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        out = config.ROOT / "outputs" / "throw_f1.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=110)
        print("Plot:", out)
    return verdicts


if __name__ == "__main__":
    score()
