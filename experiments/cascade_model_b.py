"""Exp 8b: cascade with asymmetric ramp. Chosen AFTER seeing exp 8 held-out data, so the
held-out numbers here are validation only, not a clean test (see LAB_NOTES).

    v_target = Kp * P * error                      outer loop (P register)
    v_cmd    ramps UP toward v_target at most A;   braking (|v_target| < |v_cmd|) is immediate
    accel    = Kin * (v_cmd - v) + a_g - friction  strong inner speed loop
    stuck while |Kin * v_cmd + a_g| <= f           static friction
a_g = gravity torque / pose inertia (from MuJoCo), in counts/s^2. 0 for the base.

Run from the repo root:  .venv/bin/python -m experiments.cascade_model
Output: outputs/cascade_model_b.png, outputs/cascade_b_params.json
"""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import least_squares

import config
from experiments.pan_step_sim import counts_to_sim_angles
from experiments.servo_model import WINDOW, load_segments, simulate_segment
from experiments.servo_model_mujoco import simulate_mujoco
from sim.fitted_servo import COUNTS_TO_RAD, MODEL_PATH, effective_inertia, load_params

DT = 0.002
DELAY = 0.074
PARAM_NAMES = ["Kp", "A", "Kin", "f_base", "f_elbow"]
INITIAL = [0.2, 7000.0, 175.0, 2800.0, 6000.0]
PARAMS_PATH = config.ROOT / "outputs" / "cascade_b_params.json"  # rejected model: not used by sim

# (label, data folder, amplitudes used for fitting). Everything else is held-out.
DATASETS = [
    ("base exp2", config.DATA_DIR / "exp2", (50, 200)),
    ("elbow exp7", config.DATA_DIR / "exp7_elbow", (50, 200)),
    ("base exp6 extended", config.DATA_DIR / "exp5_extended", ()),
]


def gravity_acceleration(meta):
    """Gravity's pull on the stepping joint as an acceleration, counts/s^2 (+ = increasing)."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:6] = counts_to_sim_angles({int(k): v for k, v in meta["start_pose"].items()})
    joint = meta["motor"] - 1
    inertia = effective_inertia(model, data, joint)  # also runs mj_forward
    return -data.qfrc_bias[joint] / inertia / COUNTS_TO_RAD


def simulate_cascade(seg, p_gain, a_g, f, Kp, A, Kin):
    steps = int(WINDOW / DT)
    x, v = seg["x0"], 0.0
    v_cmd = Kp * p_gain * (seg["goal_before"] - x)  # holding equilibrium before the step
    xs = np.empty(steps + 1)
    xs[0] = x
    for n in range(steps):
        goal = seg["goal_after"] if n * DT >= DELAY else seg["goal_before"]
        v_target = Kp * p_gain * (goal - x)
        if abs(v_target) < abs(v_cmd) and v_target * v_cmd >= 0:
            v_cmd = v_target  # braking: no ramp limit
        else:
            v_cmd += max(-A * DT, min(A * DT, v_target - v_cmd))
        if v == 0.0:
            drive = Kin * v_cmd + a_g
            if abs(drive) <= f:
                xs[n + 1] = x
                continue
            friction = math.copysign(f, drive)
        else:
            friction = math.copysign(f, v)
        # Implicit in the inner loop: stable for any Kin * DT.
        v_new = (v + DT * (Kin * v_cmd + a_g - friction)) / (1 + DT * Kin)
        if v != 0.0 and (v_new > 0) != (v > 0):  # crossing zero speed: friction sticks it
            v_new = 0.0
        v = v_new
        x += v * DT
        xs[n + 1] = x
    return np.interp(seg["t"], np.arange(steps + 1) * DT, xs)


def load_runs():
    runs = []
    for label, folder, fit_amps in DATASETS:
        for p_gain in config.STEP_P_VALUES:
            for amplitude in config.HISTORIC_AMPLITUDES:
                log, segments = load_segments(p_gain, amplitude, folder)
                meta = log["meta"]
                runs.append({"label": label, "p": p_gain, "amp": amplitude, "meta": meta,
                             "motor": meta.get("motor", 1), "segments": segments,
                             "a_g": gravity_acceleration({**meta, "motor": meta.get("motor", 1)}),
                             "fit": amplitude in fit_amps})
    return runs


def run_cascade(run, params):
    Kp, A, Kin, f_base, f_elbow = params
    f = f_base if run["motor"] == 1 else f_elbow
    return [simulate_cascade(s, run["p"], run["a_g"], f, Kp, A, Kin) for s in run["segments"]]


def residuals(log_params, fit_runs):
    params = np.exp(log_params)
    res = []
    for run in fit_runs:
        for seg, sim in zip(run["segments"], run_cascade(run, params)):
            res.append((sim - seg["q"])[::8])
    return np.concatenate(res)


def rmse(a, b):
    return math.sqrt(np.mean((a - b) ** 2))


def old_model(run, old):
    """Best old model per dataset, as pre-registered."""
    fit_params = [old[n] for n in ("k", "kd", "U", "c", "f")]
    stand_alone = [simulate_segment(s, run["p"], old["delay_s"], *fit_params) for s in run["segments"]]
    if run["motor"] == 1:
        return {"old": stand_alone}
    pose = {int(k): v for k, v in run["meta"]["start_pose"].items()}
    h1 = [simulate_mujoco(pose, s, run["p"], old, motor=run["motor"])[0] for s in run["segments"]]
    return {"H1": h1, "H2": stand_alone}


def main():
    runs = load_runs()
    for label, *_ in DATASETS:
        a_g = [r["a_g"] for r in runs if r["label"] == label]
        print(f"{label}: gravity acceleration {np.mean(a_g):+.0f} counts/s^2")
    fit_runs = [r for r in runs if r["fit"]]
    print(f"\nFitting on {len(fit_runs)} runs ...", flush=True)
    result = least_squares(residuals, np.log(INITIAL), args=(fit_runs,))
    params = np.exp(result.x)
    fitted = dict(zip(PARAM_NAMES, params))
    fitted.update({"delay_s": DELAY, "fit_rmse_counts": math.sqrt(np.mean(result.fun ** 2))})
    PARAMS_PATH.write_text(json.dumps(fitted, indent=2))
    print("Fitted:", {k: round(v, 3) for k, v in fitted.items()})

    old = load_params()
    print(f"\n{'dataset':>19} {'P':>3} {'amp':>4} {'split':>8} {'cascade':>8} {'old':>16}")
    heldout = {}
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(14, 7))
    for run in runs:
        real = np.concatenate([s["q"] for s in run["segments"]])
        cascade = run_cascade(run, params)
        e_cas = rmse(np.concatenate(cascade), real)
        olds = {name: rmse(np.concatenate(sim), real) for name, sim in old_model(run, old).items()}
        split = "fit" if run["fit"] else "held-out"
        old_text = " ".join(f"{n} {e:.2f}" for n, e in olds.items())
        print(f"{run['label']:>19} {run['p']:>3} {run['amp']:>4} {split:>8} {e_cas:>8.2f} {old_text:>16}")
        if not run["fit"]:
            entry = heldout.setdefault(run["label"], {"cascade": []})
            entry["cascade"].append(e_cas)
            for name, e in olds.items():
                entry.setdefault(name, []).append(e)
        if run["amp"] == 400:
            col = [d[0] for d in DATASETS].index(run["label"])
            ax = axes[config.STEP_P_VALUES.index(run["p"]), col]
            for seg, sim, offset in zip(run["segments"], cascade, (0.0, 1.5)):
                ax.plot(seg["t"] + offset, seg["q"], color="tab:blue", label="real" if offset == 0 else None)
                ax.plot(seg["t"] + offset, sim, color="tab:purple", ls="--", label="cascade" if offset == 0 else None)
            ax.set_title(f"{run['label']}, P={run['p']}, 400 counts", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.ROOT / "outputs" / "cascade_model_b.png", dpi=110)

    print("\nHeld-out mean RMSE (pre-registered comparison):")
    for label, entry in heldout.items():
        cas = np.mean(entry["cascade"])
        best_old_name = min((n for n in entry if n != "cascade"), key=lambda n: np.mean(entry[n]))
        best_old = np.mean(entry[best_old_name])
        verdict = "cascade better by >= 1" if best_old - cas >= 1 else "NOT better by >= 1"
        print(f"  {label:>19}: cascade {cas:.2f} vs best old ({best_old_name}) {best_old:.2f} -> {verdict}")

    print("\nElbow holding band (stop minus goal; with gravity / against gravity):")
    for run in runs:
        if run["motor"] != 3:
            continue
        up, back = run["segments"]
        cas_up, cas_back = run_cascade(run, params)
        real_with = np.median(up["q"][up["t"] > 1.0]) - up["goal_after"]
        real_against = np.median(back["q"][back["t"] > 1.0]) - back["goal_after"]
        sim_with = np.median(cas_up[up["t"] > 1.0]) - up["goal_after"]
        sim_against = np.median(cas_back[back["t"] > 1.0]) - back["goal_after"]
        print(f"  P={run['p']:>2} amp={run['amp']:>3}: real {real_with:+5.1f} / {real_against:+5.1f}   "
              f"cascade {sim_with:+5.1f} / {sim_against:+5.1f}")
    print("Plot:", config.ROOT / "outputs" / "cascade_model_b.png")


if __name__ == "__main__":
    main()
