"""Dry-run tests for Step 5c-B's real-arm script (no hardware, no serial port, no camera touched)."""

import json

import numpy as np
import pytest

import config
import experiments.pickup.real_5cb_pick_and_throw as R
from experiments.pickup.perception_data import build_const
from experiments.pickup.real_5ca_pick_and_throw import plan_retreat_to_p2
from sim.pickup_e2e import V7_START, Proprio
from sim.pickup_model import build_pickup_model
from sim.pickup_safety import screen_pose
from so101.servo_bus import GOAL_POSITION, MOTORS, PRESENT_POSITION, word

S = config.PICKUP_5CB_REAL


@pytest.fixture(scope="module")
def const():
    return build_const()


def test_frozen_model_sha256_hashes():
    assert S["student_sha256"] is not None, "freeze the student: set PICKUP_5CB_REAL['student_sha256']"
    R.verify_frozen_models()


def test_settings_mirror_5ca_safety():
    assert S["pickup_torque_limit"] == config.PICKUP_TORQUE_LIMIT == 500
    assert S["throw_torque_limit"] == 1000
    assert S["c920_sha256"] == config.PICKUP_5CA_REAL["c920_sha256"]
    assert S["max_pickup_steps"] == config.PICKUP_5CA_REAL["max_pickup_steps"]
    assert S["done_steps"] >= 10


def test_screen_goal_never_returns_an_unsafe_or_out_of_range_goal(const):
    rng = np.random.default_rng(0)
    goal = V7_START.copy()
    refusals = 0
    for _ in range(400):                       # a random walk with big actions, pushed down towards the table
        action = np.clip(rng.normal(0, 1, 6) + np.array([0, 0.6, 0.4, 0.4, 0, -0.3]), -1, 1)
        goal, written, refused = R.screen_goal(goal, action, const)
        refusals += refused
        assert not screen_pose(written, "pickup")[0]
        assert config.PICKUP_GRIPPER_FLOOR <= written[6] <= config.PICKUP_GRIPPER_MAX
        assert all(const["low"][m - 1] <= written[m] <= const["high"][m - 1] for m in MOTORS)
        assert np.allclose([written[m] for m in MOTORS], np.round(goal))
    assert refusals > 0                       # the walk did reach the screen


def test_done_trigger_needs_consecutive_steps_with_the_jaw_open():
    t = R.DoneTrigger(0.5, 10)
    assert not any(t.update(0.9, 3000) for _ in range(9))
    assert not t.update(0.2, 3000)              # a dip resets the count
    assert not any(t.update(0.9, 3000) for _ in range(9))
    assert t.update(0.9, 3000)
    t = R.DoneTrigger(0.5, 10)
    assert not any(t.update(0.99, 2700) for _ in range(30))    # jaw closed: never


class _MockBus:
    """Positions follow the last written goal instantly; registers in memory."""

    def __init__(self, pose):
        self.goal = {m: int(pose[m - 1]) for m in MOTORS}
        self.writes = []

    def read(self, motor, reg, n):
        assert reg == PRESENT_POSITION and n == 6
        return word(self.goal[motor]) + word(0) + word(0)

    def write(self, motor, reg, data):
        assert reg == GOAL_POSITION
        self.goal[motor] = int.from_bytes(data, "little")
        self.writes.append((motor, self.goal[motor]))

    def positions(self):
        return dict(self.goal)


class _MockCap:
    def __init__(self, fail_every=7):
        self.k, self.fail_every = 0, fail_every

    def read(self):
        self.k += 1
        if self.k % self.fail_every == 0:
            return False, None
        return True, np.full((480, 640, 3), 90, np.uint8)


class _MockC920Worker:
    def __init__(self):
        self.seq, self.polls = 0, 0

    def poll(self, last_seq):
        self.polls += 1
        self.seq += 1
        return {"ball_cm": (17.0, 3.0), "ball_vis": 0.95, "bowl_cm": (33.0, 0.0), "bowl_vis": 0.9}, self.seq


class _StubPolicy:
    """Random actions with a bias down and closing; done high after step 30 (exercises screen + trigger)."""

    def __init__(self):
        self.rng, self.k, self.c920_inputs = np.random.default_rng(3), 0, []

    def reset(self):
        self.k = 0

    def step(self, wrist_small, c920_in, prop):
        assert wrist_small.shape == (120, 160, 3) and wrist_small.dtype == np.uint8
        assert prop.shape == (33,) and c920_in.shape == (5,)
        self.c920_inputs.append(c920_in.copy())
        self.k += 1
        action = np.clip(self.rng.normal(0, 0.8, 6) + np.array([0, 0.5, 0.3, 0.3, 0, 0.5]), -1, 1)
        return action, (0.95 if self.k > 30 else 0.1), {"ball_cup_m": np.zeros(3), "ball_vis": 0.5, "frame_vis": 0.5}


def test_dry_run_attempt_screens_every_goal_and_saves_the_trace(tmp_path, const, monkeypatch):
    model = build_pickup_model()
    bus = _MockBus(V7_START)
    worker = _MockC920Worker()
    policy = _StubPolicy()
    monkeypatch.setattr(R, "S", {**S, "max_pickup_steps": 60})
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    identity = np.indices((480, 640))
    map1, map2 = identity[1].astype(np.float32), identity[0].astype(np.float32)
    seed = {"ball_cm": (16.0, -2.0), "ball_vis": 0.99}
    ok, log = R.run_student_attempt(bus, _MockCap(), map1, map2, worker, policy, Proprio(model), R.CupHeight(model),
                                    const, tmp_path, "trial01_a1", c920_seed=seed)
    assert len(bus.writes) == 6 * log["steps"]
    for k in range(log["steps"]):
        pose = {m: v for m, v in bus.writes[6 * k:6 * k + 6]}
        assert not screen_pose(pose, "pickup")[0]
        assert config.PICKUP_GRIPPER_FLOOR <= pose[6] <= config.PICKUP_GRIPPER_MAX
    saved = json.loads((tmp_path / "trial01_a1.json").read_text())
    assert saved["steps"] == log["steps"] and len(saved["trace"]) == log["steps"]
    with pytest.raises(FileExistsError):       # never overwrite a log
        R.run_student_attempt(bus, _MockCap(), map1, map2, worker, policy, Proprio(model), R.CupHeight(model),
                              const, tmp_path, "trial01_a1", c920_seed=seed)
    ages = [int(round(c[4] * 30)) for c in policy.c920_inputs[:40]]
    assert ages[:6] == [0, 1, 2, 3, 4, 0]      # the seed at k = 0, then a new C920 output every 5 steps
    assert all(log["trace"][k]["wrist_ok"] is False for k in range(6, 60, 7) if k < log["steps"])
    assert ok == any(t["done_run"] >= 10 for t in log["trace"])


def test_retry_retreat_from_a_low_pose_back_to_v7_start():
    model = build_pickup_model()
    start = {m + 1: int(v) for m, v in enumerate(V7_START)}
    low = {1: 1550, 2: 1980, 3: 2990, 4: 1350, 5: 2048, 6: 2600}
    if screen_pose(low, "pickup")[0]:
        pytest.skip("test pose not pickup-safe in this calibration")
    wps, problems = plan_retreat_to_p2(low, start, model)
    assert not problems
    assert wps[-1] == {**start, 6: 3200}
