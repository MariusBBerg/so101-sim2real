"""The real-arm throw script computes what the env computed in training (plans/throw.md TODO)."""

import glob
import json
import math

import numpy as np
import pytest

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw import rl_throw_real
from experiments.throw.rl_real_plan import POLICY, Controller, StepCheck, make_env, ruler_x
from sim.arm import COUNTS_TO_RAD
from sim.throw_model import _mapping, gripper_rad_to_count


@pytest.fixture(scope="module")
def env():
    return make_env()


def sim_counts(q):
    """Sim angles -> counts, the inverse of counts_to_angles(calibrated=True). Floats: exact."""
    mapping = _mapping()
    counts = {m: mapping["center_counts"][m - 1] + (q[m - 1] - math.radians(mapping["offset_deg"][m - 1]))
              / COUNTS_TO_RAD for m in range(1, 6)}
    counts[6] = gripper_rad_to_count(q[5])
    return counts


@pytest.mark.parametrize("cm", [28, 33, 38])
def test_controller_matches_the_env_step_for_step(env, cm):
    """Fed the sim's joint positions (as counts) and speeds (as PRESENT_SPEED, counts/s), the
    controller builds the env's observation, takes its action and writes its goals."""
    policy = NumpyPolicy(POLICY)
    controller = Controller(env, policy)
    obs, _ = env.reset(options={"target_x": ruler_x(cm)})
    controller.reset(ruler_x(cm))
    assert all(sign == 1 for sign in _mapping()["sign"])  # qvel = PRESENT_SPEED * COUNTS_TO_RAD needs it
    for _ in range(env.steps):
        d = env.data
        speeds = d.qvel[1:4] / COUNTS_TO_RAD
        real_obs, action, goal = controller.step(sim_counts(d.qpos[:6]), speeds)
        np.testing.assert_allclose(real_obs, obs, atol=1e-5)
        obs, _, done, _, _ = env.step(np.r_[action, 0.0])
        assert goal == [int(round(c)) for c in env.goal_counts]
        np.testing.assert_allclose(controller.goal, env.goal_counts)
        if done:
            break


def test_whole_count_readings_change_the_action_little(env):
    """Real positions are whole counts and speeds come in 50 counts/s steps."""
    policy = NumpyPolicy(POLICY)
    controller = Controller(env, policy)
    obs, _ = env.reset(options={"target_x": ruler_x(33)})
    for _ in range(18):  # into the fast part of the throw
        obs, *_ = env.step(np.r_[policy.predict(obs)[0], 0.0])
    controller.reset(ruler_x(33))
    controller.goal = env.goal_counts.copy()
    controller.k, controller.last_action = env.step_count, env.last_action.copy()
    exact = controller.observation(sim_counts(env.data.qpos[:6]), env.data.qvel[1:4] / COUNTS_TO_RAD)
    np.testing.assert_allclose(exact, obs, atol=1e-5)
    rounded = {m: round(c) for m, c in sim_counts(env.data.qpos[:6]).items()}
    speeds = np.round(env.data.qvel[1:4] / COUNTS_TO_RAD / 50) * 50
    real = controller.observation(rounded, speeds)
    a, b = policy.predict(exact)[0], policy.predict(real)[0]
    assert np.max(np.abs(a - b)) < 0.1


def test_present_speed_is_counts_per_second_with_the_count_sign():
    """F1 real logs: PRESENT_SPEED against the finite difference of PRESENT_POSITION."""
    slopes = []
    for path in sorted(glob.glob(str(config.THROW_F1_DIR / "real" / "motor*_A1200.json"))):
        for samples in json.loads(open(path).read())["samples"].values():
            t, x = np.array(samples["t"]), np.array(samples["position"], float)
            if len(t) < 50 or np.ptp(x) < 300:
                continue
            fd = np.gradient(x, t)
            fast = np.abs(fd) > 500
            slopes.append(np.polyfit(fd[fast], np.array(samples["speed"], float)[fast], 1)[0])
    assert slopes and all(0.7 < s < 1.1 for s in slopes)


def test_step_check_passes_the_start_and_refuses_a_low_goal(env):
    check = StepCheck(env)
    start = [env.start[m] for m in (2, 3, 4)]
    assert check.goal(start, start) is None
    # Found by trying poses (2026-11-20): lift forward, elbow and wrist at their centre counts
    # puts the gripper on the table; a lower reach over the tray hits the tray rule.
    assert check.goal(start, [2500, 2048, 2048]).startswith("clearance")
    assert check.goal(start, [2400, 1800, 2600]).startswith("tray_clearance")


class FakeBus:
    def __init__(self):
        self.writes = []

    def write(self, motor, address, data):
        self.writes.append((motor, int.from_bytes(data, "little")))


def test_gripper_guard_refuses_goals_below_the_minimum():
    bus = FakeBus()
    with pytest.raises(RuntimeError):
        rl_throw_real.write_gripper(bus, config.THROW_RL_GRIPPER_MIN - 1)
    with pytest.raises(RuntimeError):
        rl_throw_real.check_goals_pose({1: 1381, 2: 1168, 3: 2507, 4: 2946, 5: 2048, 6: 2500})
    rl_throw_real.write_gripper(bus, 3200)
    assert bus.writes == [(6, 3200)]


class StaticBus(FakeBus):
    """Reads the start pose, speed 0, load 0, from every motor."""

    def __init__(self, pose):
        super().__init__()
        self.pose = pose

    def read(self, motor, address, size):
        return (self.pose[motor].to_bytes(2, "little") + bytes(4))[:size]


def test_the_throw_loop_runs_and_writes_only_motors_2_to_4(env, monkeypatch):
    monkeypatch.setattr(config, "THROW_RL_REAL_LOG_AFTER_S", 0.05)
    bus = StaticBus({**env.start, 6: 3200})
    controller, check = Controller(env, NumpyPolicy(POLICY)), StepCheck(env)
    log = rl_throw_real.run_throw(bus, controller, check, ruler_x(33), policy_steps=4)
    json.dumps(log)  # the session saves it as JSON
    assert {motor for motor, _ in bus.writes} <= {2, 3, 4}
    assert len(log["steps"]) == 5 and sum("goal" in s for s in log["steps"]) == 4


def test_landing_input_asks_again_until_it_gets_x_and_y(monkeypatch):
    answers = iter(["20", "20 0.5"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    landing, keep_going = rl_throw_real.ask_landing()
    assert landing["x_cm"] == 20.0 and landing["y_cm"] == 0.5 and keep_going
