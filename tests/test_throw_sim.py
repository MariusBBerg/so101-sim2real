"""Throw sim: the gripper matches the real F2 measurements, and the ball is held."""

import mujoco
import numpy as np

import config
from experiments.throw.f1_plan import nominal_pose
from sim.servo_v2 import ArmServos
from sim.throw_model import ball_ids, build_model, counts_to_angles, gripper_rad_to_count
from sim.throw_sim import ThrowSim


def test_v2_gripper_reproduces_f2_release_delay():
    """F2 (real): 2379 -> 3200 clears 2550 at 288 ms; -> 2600 at 310 ms."""
    m = build_model()
    d = mujoco.MjData(m)
    _, bq, _ = ball_ids(m)
    for goal_count, real_ms in ((3200, 288), (2600, 310)):
        pose = nominal_pose(config.THROW_F2_ARM_DEG)
        pose[6] = 2379
        q0 = counts_to_angles(pose)
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = q0
        d.qpos[bq:bq + 3] = [1.0, 1.0, 0.02]  # ball out of the way
        servos = ArmServos(m, range(6), 32)
        servos.reset(q0)
        goal = q0.copy()
        goal[5] = counts_to_angles({**pose, 6: goal_count})[5]
        for k in range(600):
            servos.update_pose(m, d)
            d.ctrl[servos.actuators] = servos.torque(goal, d.qpos[:6], d.qvel[:6])
            mujoco.mj_step(m, d)
            if gripper_rad_to_count(d.qpos[5]) >= 2550:
                break
        assert abs((k + 1) - real_ms) <= 5


def test_ball_is_held_and_the_jaws_stop_on_it():
    r = ThrowSim().run(nominal_pose((0, -60, 40)), {m: nominal_pose((0, -60, 40))[m] for m in (1, 2, 3, 4)},
                       5.0, duration=0.01)
    assert r["ok"]


def test_env_scripted_throw_lands_and_a_drop_is_not_rewarded():
    import numpy as np
    from sim.throw_env import ThrowEnv
    env = ThrowEnv(randomize=False)
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    done = False
    while not done:  # constant goal speed along throw A's direction, open at once: a real throw
        obs, reward, done, _, info = env.step(np.array([0.8, -0.8, -0.8, 1.0]))
    assert info["outcome"] == "landed" and info["flight_m"] >= 0.15 and reward > 0
    env.reset(seed=2)
    done = False
    while not done:  # do nothing, open at once: the ball drops out
        obs, reward, done, _, info = env.step(np.array([0.0, 0.0, 0.0, 1.0]))
    assert info["outcome"] != "landed" and reward < 0
