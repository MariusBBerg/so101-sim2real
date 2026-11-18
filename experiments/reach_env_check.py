"""Checks on sim/reach_env.py before any training (stage 3).

1. ArmServos (vectorized, used by the env) == FittedServo (validated in exp 4-8) on one step.
2. Env timestep 1/600 s vs the 1 ms used when validating the servo model.
3. Gymnasium API check.
4. Speed (env steps per second), which sets training time.
5. IK oracle, no learning: command the target's joint solution at once and hold it.
   If this already succeeds in the fitted sim, the task does not need dynamics.
6. The env's "fitted" actuator is servo model v2: replay exp 11 batch 1 in the env's physics
   (1/600 s, all joints on v2) and compare with v2's frozen predictions and the real logs.

Run from the repo root:  .venv/bin/python -m experiments.reach_env_check
"""

import time

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

import config

from experiments.pan_step_sim import DEFAULT_START_POSE, counts_to_sim_angles
from sim.fitted_servo import COUNTS_TO_RAD, MODEL_PATH, ArmServos, FittedServo, load_params
from sim.reach_env import ReachEnv

DELAY_STEPS_NOTE = "goal switches at t >= delay, as in experiments/servo_model_mujoco.py"


def pan_step(use_arm_servos, timestep, amplitude=400, p_gain=16, duration=1.0):
    """Pan steps +amplitude from rest; other joints on stock actuators. Returns counts vs time."""
    params = load_params()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.opt.timestep = timestep
    data = mujoco.MjData(model)
    angles = counts_to_sim_angles(DEFAULT_START_POSE)
    data.qpos[:6] = angles
    data.ctrl[:6] = angles
    if use_arm_servos:
        mujoco.mj_forward(model, data)
        servo = ArmServos(model, [0], p_gain, params)
        servo.update_pose(model, data)  # once, like FittedServo (single-step comparison)
    else:
        servo = FittedServo(model, data, 0, p_gain, params)
    goal = angles[0] + amplitude * COUNTS_TO_RAD
    times, q = [], []
    while data.time < duration:
        g = goal if data.time >= params["delay_s"] else angles[0]
        if use_arm_servos:
            data.ctrl[0] = servo.torque(np.array([g]), data.qpos[:1], data.qvel[:1])[0]
        else:
            data.ctrl[0] = servo.torque(g, data.qpos[0], data.qvel[0])
        mujoco.mj_step(model, data)
        times.append(data.time)
        q.append((data.qpos[0] - angles[0]) / COUNTS_TO_RAD)
    return np.array(times), np.array(q)


def oracle(actuator, randomize, episodes=200):
    env = ReachEnv(actuator=actuator, randomize=randomize)
    successes, touched, final, reach_time = 0, 0, [], []
    for ep in range(episodes):
        env.reset(seed=ep)
        first_inside = None
        while True:
            action = env.action_for_goal(env.target_q)
            _, _, terminated, truncated, info = env.step(action)
            if first_inside is None and info["distance"] <= 0.01:
                first_inside = env.step_count / 30
            if terminated or truncated:
                break
        successes += info["is_success"]
        touched += info["safety_stop"]
        final.append(info["distance"])
        reach_time.append(first_inside if first_inside is not None else np.nan)
    rt = np.array(reach_time)
    print(f"  {actuator:>6}, randomize={randomize!s:>5}: success {successes / episodes:5.1%}, "
          f"safety stops {touched}, final dist median {np.median(final) * 100:.2f} cm "
          f"(90th pct {np.percentile(final, 90) * 100:.2f}), first <= 1 cm: median "
          f"{np.nanmedian(rt):.2f} s, never {np.isnan(rt).mean():.0%}")


def replay_batch1():
    import json
    from experiments.pan_step_sim import COUNTS_TO_RAD as C2R
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    middle = {item["id"]: (item["range_min"] + item["range_max"]) / 2 for item in calibration.values()}
    predictions = json.loads((config.STREAM_DIR / "predictions" / "batch1.json").read_text())
    env = ReachEnv("fitted", False, "delta")
    to_pred, to_real, pred_real = [], [], []
    print(f"  {'file':>24} {'env vs v2 pred':>14} {'env vs real':>12} {'v2 pred vs real':>16}  (RMSE, counts, moved joint)")
    for key in predictions["order"]:
        name = key.split("/")[1]
        command = json.loads((config.STREAM_COMMAND_DIR / "batch1" / f"{name}.json").read_text())
        log = json.loads((config.STREAM_REAL_DIR / "batch1" / f"{name}.json").read_text())
        motor = command["source"]["motor"]
        rad = lambda counts: np.array([(c - middle[m]) * C2R for m, c in zip((1, 2, 3, 4), counts)])
        start = rad(command["start"])
        env.reset(seed=0, options={"start": start, "target": [0.2, 0.0, 0.1]})
        hold = np.concatenate([start, env.hold])
        for _ in range(round(0.5 * config.REACH_CONTROL_HZ)):  # reset held 0.5 s; pre-hold is 1.0 s
            env._run(hold, config.REACH_PHYSICS_STEPS)
        times, q = [0.0], [env.data.qpos[motor - 1]]
        steps = [rad(g) for g in command["goals"]]
        steps += [steps[-1]] * round(command["post_hold_s"] * command["rate_hz"])
        for k, goal in enumerate(steps):
            env._run(np.concatenate([goal, env.hold]), config.REACH_PHYSICS_STEPS)
            times.append((k + 1) / command["rate_hz"])
            q.append(env.data.qpos[motor - 1])
        times = np.array(times)
        q = middle[motor] + np.array(q) / C2R
        entry = predictions["files"][key]
        pred = np.interp(times, entry["t_s"], np.array(entry["v2"])[:, motor - 1])
        samples = log["samples"][str(motor)]
        real = np.interp(times, samples["t"], samples["position"])
        rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
        to_pred.append(rm(q, pred)); to_real.append(rm(q, real)); pred_real.append(rm(pred, real))
        print(f"  {name:>24} {to_pred[-1]:>14.2f} {to_real[-1]:>12.2f} {pred_real[-1]:>16.2f}")
    print(f"  {'mean':>24} {np.mean(to_pred):>14.2f} {np.mean(to_real):>12.2f} {np.mean(pred_real):>16.2f}")


def main():
    print("1. ArmServos vs FittedServo, pan +400 counts, P=16, dt=1 ms")
    t, a = pan_step(True, 0.001)
    _, b = pan_step(False, 0.001)
    print(f"  max difference {np.max(np.abs(a - b)):.2e} counts (should be ~0)")

    print("2. Timestep 1/600 s vs 1 ms (same model)")
    t2, c = pan_step(True, 1 / 600)
    print(f"  max difference {np.max(np.abs(np.interp(t, t2, c) - a)):.2f} counts, "
          f"final {a[-1]:.1f} vs {c[-1]:.1f}")

    print("3. Gymnasium check_env")
    for variant in config.REACH_VARIANTS:
        check_env(ReachEnv(**config.REACH_VARIANTS[variant]), skip_render_check=True)
        print(f"  {variant}: OK")

    print("4. Speed")
    for actuator in ("stock_delta", "fitted_delta"):
        env = ReachEnv(**config.REACH_VARIANTS[actuator])
        env.reset(seed=0)
        n, start = 0, time.perf_counter()
        while time.perf_counter() - start < 3.0:
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            n += 1
            if term or trunc:
                env.reset()
        print(f"  {actuator}: {n / (time.perf_counter() - start):.0f} env steps/s (one core)")

    print("6. Env fitted actuator = v2? Replay of exp 11 batch 1")
    replay_batch1()

    print("5. IK oracle (command the target's joint solution, hold it)")
    for actuator, randomize in (("stock", False), ("fitted", False), ("fitted", True)):
        oracle(actuator, randomize)


if __name__ == "__main__":
    main()
