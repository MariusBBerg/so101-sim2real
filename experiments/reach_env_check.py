"""Checks on sim/reach_env.py before any training (stage 3).

1. ArmServos (vectorized, used by the env) == FittedServo (validated in exp 4-8) on one step.
2. Env timestep 1/600 s vs the 1 ms used when validating the servo model.
3. Gymnasium API check.
4. Speed (env steps per second), which sets training time.
5. IK oracle, no learning: command the target's joint solution at once and hold it.
   If this already succeeds in the fitted sim, the task does not need dynamics.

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

    print("5. IK oracle (command the target's joint solution, hold it)")
    for actuator, randomize in (("stock", False), ("fitted", False), ("fitted", True)):
        oracle(actuator, randomize)


if __name__ == "__main__":
    main()
