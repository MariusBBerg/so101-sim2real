"""Dry-run tests for Step 6's real-arm script (no hardware, no serial port, no camera touched)."""

import json

import numpy as np
import pytest

import config
import experiments.rl_pickup.real_step6_pick_and_throw as R
from experiments.pickup.perception_data import build_const
from sim.arm import COUNTS_TO_RAD
from sim.pickup_e2e import V7_START, c920_input
from sim.pickup_model import build_pickup_model
from sim.pickup_rl import ActorInputs, ActorNP, SeatedRule, c920_vec
from sim.pickup_safety import screen_pose
from sim.pickup_vision import WristBallEstimator
from sim.throw_model import counts_to_angles
from so101.servo_bus import GOAL_POSITION, MOTORS, PRESENT_POSITION, word

S = config.PICKUP_STEP6_REAL


@pytest.fixture(scope="module")
def const():
    return build_const()


@pytest.fixture(scope="module")
def policy(const):
    model = build_pickup_model()
    return R.Step6Policy(ActorNP(str(S["actor"])), WristBallEstimator(S["wrist_ckpt"], device="cpu"),
                         ActorInputs(model, const["rest"]))


def test_frozen_model_sha256_hashes():
    R.verify_frozen_models()


def test_settings_mirror_5cb_safety():
    B = config.PICKUP_5CB_REAL
    for key in ("pickup_torque_limit", "throw_torque_limit", "c920_every", "done_thresh", "done_steps",
                "max_pickup_steps", "allow_retry", "trials", "c920_sha256", "throw_head_sha256", "throw_plan_sha256"):
        assert S[key] == B[key], key
    assert S["pickup_torque_limit"] == config.PICKUP_TORQUE_LIMIT == 500 and S["throw_torque_limit"] == 1000
    assert S["wrist_ckpt"].name == "wrist_v4.pt" and len(S["wrist_sha256"]) == 64


def test_policy_matches_the_sim_gates_pixel_path(policy, const):
    """Step6Policy == experiments/rl_pickup/gate1.run's pixel path (wrist.pt on the 160x120 RGB frame ->
    ActorInputs with sim/pickup_e2e.c920_input -> ActorNP), step by step with the GRU state carried."""
    model = build_pickup_model()
    ref_actor, ref_wrist, ref_inputs = (ActorNP(str(S["actor"])), WristBallEstimator(S["wrist_ckpt"], device="cpu"),
                                        ActorInputs(model, const["rest"]))
    rng = np.random.default_rng(0)
    policy.reset()
    ref_actor.reset()
    goal = V7_START.copy()
    for k in range(12):
        frame = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        c_in = c920_input({"ball_cm": (17.0 + k * 0.1, -3.0), "ball_vis": 0.9}, k % 5)
        enc = counts_to_angles({m + 1: float(goal[m]) for m in range(6)}, calibrated=True)
        qvel = rng.normal(0, 0.2, 6)
        a, d, info = policy.step(frame, c_in, enc, qvel, goal)
        rel, p = ref_wrist(frame, order="rgb")
        a_ref, d_ref = ref_actor.step(ref_inputs(rel, p, c_in, enc, qvel, goal))
        np.testing.assert_allclose(a, a_ref, atol=1e-6)
        assert abs(d - d_ref) < 1e-6
        np.testing.assert_allclose(info["wrist_rel_mm"], np.asarray(rel) * 1000, atol=1e-6)
        goal = goal + a * 10


def test_c920_input_equals_the_sensor_models_encoding():
    """The real runner feeds c920_input(c920.pt output, age); the simulated sensors fed c920_vec(x, y, p, fresh, age)."""
    for age in (0, 1, 4, 29, 30, 45):
        real = c920_input({"ball_cm": (21.3, -7.5), "ball_vis": 0.83}, age)
        sim = c920_vec(21.3, -7.5, 0.83, float(age == 0), age)
        np.testing.assert_allclose(real, sim, atol=1e-6)


def test_encoder_and_speed_conversion_match_the_sim():
    """enc = calibrated counts -> angles (PickupCPU.encoders' mapping); qvel = signed counts/s * COUNTS_TO_RAD equals
    the derivative of that mapping for every joint (the gripper included)."""
    base = {m: 2000.0 + 37 * m for m in MOTORS}
    a0 = counts_to_angles(base, calibrated=True)
    a1 = counts_to_angles({m: v + 10 for m, v in base.items()}, calibrated=True)
    np.testing.assert_allclose((a1 - a0) / 10, np.full(6, COUNTS_TO_RAD), rtol=1e-6)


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
        self.seq = 0

    def poll(self, last_seq):
        self.seq += 1
        return {"ball_cm": (17.0, 3.0), "ball_vis": 0.95, "bowl_cm": (33.0, 0.0), "bowl_vis": 0.9}, self.seq


class _Recorder:
    """Wraps the real Step6Policy and records the C920 inputs it got."""

    def __init__(self, inner):
        self.inner, self.c920_inputs = inner, []

    def reset(self):
        self.inner.reset()

    def step(self, wrist_rgb_small, c920_in, enc, qvel, goal):
        assert wrist_rgb_small.shape == (120, 160, 3) and wrist_rgb_small.dtype == np.uint8
        assert c920_in.shape == (5,) and enc.shape == (6,) and qvel.shape == (6,)
        self.c920_inputs.append(c920_in.copy())
        return self.inner.step(wrist_rgb_small, c920_in, enc, qvel, goal)


def test_dry_run_attempt_with_the_real_actor(tmp_path, const, policy, monkeypatch):
    model = build_pickup_model()
    bus = _MockBus(V7_START)
    rec = _Recorder(policy)
    monkeypatch.setattr(R, "S", {**S, "max_pickup_steps": 60})
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    identity = np.indices((480, 640))
    map1, map2 = identity[1].astype(np.float32), identity[0].astype(np.float32)
    seed = {"ball_cm": (16.0, -2.0), "ball_vis": 0.99}
    rule = SeatedRule(model, const["rest"])
    ok, log = R.run_actor_attempt(bus, _MockCap(), map1, map2, _MockC920Worker(), rec, R.CupHeight(model), const,
                                  tmp_path, "trial01_a1", rule, c920_seed=seed)
    assert len(bus.writes) == 6 * log["steps"]
    for k in range(log["steps"]):
        pose = {m: v for m, v in bus.writes[6 * k:6 * k + 6]}
        assert not screen_pose(pose, "pickup")[0]
        assert config.PICKUP_GRIPPER_FLOOR <= pose[6] <= config.PICKUP_GRIPPER_MAX
    saved = json.loads((tmp_path / "trial01_a1.json").read_text())
    assert saved["steps"] == log["steps"] and len(saved["trace"]) == log["steps"]
    assert all(np.isfinite(t["done_p"]) and len(t["wrist_rel_mm"]) == 3 for t in saved["trace"])
    with pytest.raises(FileExistsError):       # never overwrite a log
        R.run_actor_attempt(bus, _MockCap(), map1, map2, _MockC920Worker(), rec, R.CupHeight(model), const,
                            tmp_path, "trial01_a1", rule, c920_seed=seed)
    ages = [int(round(c[4] * 30)) for c in rec.c920_inputs[:12]]
    assert ages[:6] == [0, 1, 2, 3, 4, 0]      # the seed at k = 0, then a new C920 output every 5 steps
    assert ok == (log["trigger"] is not None)
    if log["trigger"] == "learned":
        assert any(t["done_run"] >= 10 for t in log["trace"])


def _upright_pose(rule):
    """A pose near v7_start with the cup upright enough for the rule (v7_start itself is at 20.07 deg)."""
    for wrist in range(2800, 2600, -10):
        pose = np.array([V7_START[0], V7_START[1], V7_START[2], wrist, V7_START[4], 3200.0])
        enc = counts_to_angles({m + 1: float(pose[m]) for m in range(6)}, calibrated=True)
        if rule.pose(enc, pose)[0] and not screen_pose({m + 1: int(pose[m]) for m in range(6)}, "pickup")[0]:
            return pose, enc
    pytest.skip("no upright pose found near v7_start")


def _tilted_goal(rule, pose, deg=30.0):
    """The same pose with the wrist turned until the cup is tilted >= deg (a commanded dump)."""
    for d in range(10, 800, 10):
        for sign in (1, -1):
            g = pose.copy()
            g[3] += sign * d
            if rule.tilt_deg(counts_to_angles({m + 1: float(g[m]) for m in range(6)}, calibrated=True)) >= deg:
                return g
    pytest.skip("no tilted goal found")


def test_seated_rule_needs_five_of_ten_confirmed_frames(const):
    rule = SeatedRule(build_pickup_model(), const["rest"])
    pose, enc = _upright_pose(rule)
    v7 = counts_to_angles({m + 1: float(V7_START[m]) for m in range(6)}, calibrated=True)
    seated, far = np.array([0.010, 0.0, 0.003]), np.array([0.08, 0.0, 0.0])
    assert not any(rule.update(enc, seated, 0.95, pose) for _ in range(4))
    assert rule.update(enc, seated, 0.95, pose)                   # the 5th confirmed frame
    assert not rule.update(enc, seated, 0.95, pose)               # fires once
    rule.reset()
    assert not any(rule.update(enc, seated, 0.6, pose) for _ in range(20))     # wrist unsure: never
    rule.reset()
    assert not any(rule.update(enc, far, 0.99, pose) for _ in range(20))       # ball not at the seat: never
    rule.reset()
    assert not any(rule.update(v7, seated, 0.99) for _ in range(20))           # v7_start: tilt 20.07 deg > 20


def test_seated_rule_needs_the_measured_jaw_open(const):
    """Real bug 2 (20261123_182017): the jaw GOAL was open (~3150) while the measured jaw still pinched (2412-2491)."""
    rule = SeatedRule(build_pickup_model(), const["rest"])
    pose, _ = _upright_pose(rule)
    pinching = pose.copy()
    pinching[5] = 2450
    enc_pinch = counts_to_angles({m + 1: float(pinching[m]) for m in range(6)}, calibrated=True)
    assert abs(rule.pose(enc_pinch)[3] - 2450) < 1
    assert not any(rule.update(enc_pinch, np.array([0.010, 0.0, 0.003]), 0.99, pose) for _ in range(20))


def test_seated_rule_does_not_fire_while_a_dump_is_commanded(const):
    """Real bug 1 (20261123_182017): measured tilt 15-20 deg, commanded 30-34 deg (on the way down)."""
    rule = SeatedRule(build_pickup_model(), const["rest"])
    pose, enc = _upright_pose(rule)
    dump = _tilted_goal(rule, pose)
    assert not any(rule.update(enc, np.array([0.010, 0.0, 0.003]), 0.99, dump) for _ in range(20))


class _SeatedStub:
    """wrist.pt reports the ball at the seat, done never confident; holds the pose, except a pan step from k = 4 on
    (so the goal it asks for differs from the measured pose at the firing step)."""

    def __init__(self):
        self.k = 0

    def reset(self):
        self.k = 0

    def step(self, wrist_rgb_small, c920_in, enc, qvel, goal):
        self.k += 1
        a = np.zeros(6)
        if self.k >= 5:
            a[0] = 0.8
        return a, 0.05, {"wrist_rel_mm": np.array([10.0, 0.0, 3.0]), "wrist_p": 0.95}


def test_attempt_hands_off_by_the_rule_and_freezes_the_arm(tmp_path, const, monkeypatch):
    model = build_pickup_model()
    rule = SeatedRule(model, const["rest"])
    pose, _ = _upright_pose(rule)
    bus = _MockBus(pose)
    monkeypatch.setattr(R, "S", {**S, "max_pickup_steps": 60})
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    identity = np.indices((480, 640))
    map1, map2 = identity[1].astype(np.float32), identity[0].astype(np.float32)
    ok, log = R.run_actor_attempt(bus, _MockCap(fail_every=1000), map1, map2, _MockC920Worker(), _SeatedStub(),
                                  R.CupHeight(model), const, tmp_path, "trial01_a1", rule)
    assert ok and log["trigger"] == "rule" and log["steps"] == 5
    last = {m: v for m, v in bus.writes[-6:]}
    assert last == {m: int(pose[m - 1]) for m in MOTORS}          # frozen at the measured pose, the pan step not sent
    assert log["trace"][-1]["frozen"] is True
    assert json.loads((tmp_path / "trial01_a1.json").read_text())["trigger"] == "rule"


def test_jaw_opens_gently_before_the_handoff(monkeypatch):
    import experiments.pickup.real_session1 as RS
    monkeypatch.setattr(RS.time, "sleep", lambda s: None)
    bus = _MockBus(np.array([2048, 2048, 2048, 2048, 2048, 2495]))
    pose = {m: int(v) for m, v in zip(MOTORS, (2048, 2048, 2048, 2048, 2048, 2495))}
    after = R.open_jaw_gently(bus, pose)
    jaw = [v for m, v in bus.writes if m == 6]
    assert after[6] == R.OPEN and jaw[-1] == R.OPEN and len(jaw) > 5 and all(b >= a for a, b in zip(jaw, jaw[1:]))
    bus2 = _MockBus(np.array([2048, 2048, 2048, 2048, 2048, R.OPEN]))
    assert R.open_jaw_gently(bus2, {**pose, 6: R.OPEN - 20})[6] == R.OPEN - 20 and not bus2.writes


class _FlakyCap:
    """Fails `fails` reads, then returns frames (fails=None: never a frame)."""

    def __init__(self, fails):
        self.fails, self.n = fails, 0

    def read(self):
        self.n += 1
        if self.fails is None or self.n <= self.fails:
            return False, None
        return True, np.full((360, 640, 3), 50, np.uint8)


def test_c920_read_retries_and_never_returns_an_empty_frame(monkeypatch):
    """Real crash (20261123_195021): one empty C920 read reached cv2.imwrite."""
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    frame = R.read_c920_frame(_FlakyCap(fails=20))
    assert frame is not None and frame.shape == (360, 640, 3)
    assert R.read_c920_frame(_FlakyCap(fails=None), tries=5) is None
