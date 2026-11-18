"""The same step test in MuJoCo, plus a plot comparing sim and real.

Experiment 1 (200-count step). Uses the real start pose from data/exp1/ if it exists,
otherwise the rest pose below. Real data is plotted when available.

Run from the repo root:  .venv/bin/python -m experiments.pan_step_sim
Output: outputs/pan_step_compare.png
"""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import config

MODEL_PATH = config.ROOT / "sim" / "robotstudio_so101" / "so101.xml"
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
COUNTS_TO_RAD = 2 * math.pi / 4096
MENAGERIE_P = 16  # the model's gains were derived for this servo P (see so101.xml)

# Follower rest pose read on 2026-11-18, in raw counts. Used if no real log exists.
DEFAULT_START_POSE = {1: 1348, 2: 836, 3: 3127, 4: 2910, 5: 2100, 6: 2181}


def counts_to_sim_angles(pose):
    """ASSUMPTION: sim angle 0 = middle of the calibrated range, same sign as the servo.
    That matches LeRobot's convention, but signs are not verified against the model."""
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    angles = []
    for name in JOINT_NAMES:
        item = calibration[name]
        middle = (item["range_min"] + item["range_max"]) / 2
        angles.append((pose[item["id"]] - middle) * COUNTS_TO_RAD)
    return np.array(angles)


def sim_angles_to_counts(angles, motors=(1, 2, 3, 4, 5, 6)):
    """Inverse of counts_to_sim_angles (same assumption). Returns {motor: raw count}."""
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    by_id = {item["id"]: item for item in calibration.values()}
    counts = {}
    for motor, angle in zip(motors, angles):
        middle = (by_id[motor]["range_min"] + by_id[motor]["range_max"]) / 2
        counts[motor] = int(round(middle + angle / COUNTS_TO_RAD))
    return counts


def simulate(start_angles, p_gain, amplitude_counts, motor=1):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.opt.timestep = config.SIM_TIMESTEP
    data = mujoco.MjData(model)

    # Scale the position gain with the servo P, assuming torque is proportional to P.
    # A position actuator computes force = kp * (ctrl - q) - kv * qdot.
    actuator = motor - 1
    kp = model.actuator_gainprm[actuator, 0] * p_gain / MENAGERIE_P
    model.actuator_gainprm[actuator, 0] = kp
    model.actuator_biasprm[actuator, 1] = -kp

    data.qpos[:6] = start_angles
    data.ctrl[:6] = start_angles
    mujoco.mj_forward(model, data)

    amplitude = amplitude_counts * COUNTS_TO_RAD
    step_up = config.STEP_HOLD_BEFORE
    step_back = config.STEP_HOLD_BEFORE + config.STEP_HOLD_UP
    duration = step_back + config.STEP_HOLD_BACK
    start = start_angles[actuator]

    times, positions = [], []
    while data.time < duration:
        offset = amplitude if step_up <= data.time < step_back else 0.0
        data.ctrl[actuator] = start + offset
        mujoco.mj_step(model, data)
        times.append(data.time)
        positions.append((data.qpos[actuator] - start) / COUNTS_TO_RAD)  # counts from start
    return np.array(times), np.array(positions)


def main():
    fig, axes = plt.subplots(len(config.STEP_P_VALUES), 1, figsize=(9, 6), sharex=True)
    for ax, p_gain in zip(np.atleast_1d(axes), config.STEP_P_VALUES):
        real_path = config.DATA_DIR / "exp1" / f"pan_step_real_P{p_gain}.json"
        real = json.loads(real_path.read_text()) if real_path.exists() else None
        pose = ({int(k): v for k, v in real["meta"]["start_pose"].items()}
                if real else DEFAULT_START_POSE)

        t_sim, q_sim = simulate(counts_to_sim_angles(pose), p_gain, 200)
        ax.plot(t_sim, q_sim, label="sim", color="tab:orange")
        if real:
            start = pose[1]
            ax.plot(real["t"], np.array(real["position"]) - start, label="real", color="tab:blue")
            ax.plot(real["t"], np.array(real["goal"]) - start, label="goal", color="gray", ls="--")

        rise = np.argmax(q_sim >= 0.9 * 200)
        print(f"P={p_gain}: sim reaches 90% of the step "
              f"{t_sim[rise] - config.STEP_HOLD_BEFORE:.3f} s after the command")
        ax.set_title(f"shoulder_pan step, P={p_gain}")
        ax.set_ylabel("counts from start")
        ax.legend()
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    out = config.ROOT / "outputs" / "pan_step_compare.png"
    fig.savefig(out, dpi=120)
    print("Plot:", out)


if __name__ == "__main__":
    main()
