"""Dry-run tests for Step 5c-A.4 real-arm scripts (no hardware, no serial port touched)."""

import math

import numpy as np

import config
from experiments.pickup.real_5ca_pick_and_throw import (
    AsyncC920Worker,
    RealArmState,
    TORQUE_LIMIT_REG,
    plan_level_handoff,
    plan_retreat_to_p2,
    set_torque_limit,
    verify_frozen_models,
)
from sim.pickup_model import build_pickup_model
from sim.throw_env import v7_start
from so101.servo_bus import MOTORS, word


class _MockBus:
    """In-memory mock of ServoBus registers to test torque-limit 500 <-> 1000 switching and verification."""

    def __init__(self):
        self.regs = {(m, TORQUE_LIMIT_REG): word(1000) for m in MOTORS}

    def sync_write(self, reg, payload):
        for m, data in payload.items():
            self.regs[(m, reg)] = bytes(data)

    def read(self, motor, reg, n):
        return self.regs[(motor, reg)][:n]


def test_frozen_model_sha256_hashes():
    verify_frozen_models()


def test_torque_limit_switch_500_to_1000_and_back():
    bus = _MockBus()
    original = {m: bus.read(m, TORQUE_LIMIT_REG, 2) for m in MOTORS}
    set_torque_limit(bus, config.PICKUP_5CA_REAL["pickup_torque_limit"], label="pickup")
    for m in MOTORS:
        assert int.from_bytes(bus.read(m, TORQUE_LIMIT_REG, 2), "little") == 500
    set_torque_limit(bus, config.PICKUP_5CA_REAL["throw_torque_limit"], label="throw")
    for m in MOTORS:
        assert int.from_bytes(bus.read(m, TORQUE_LIMIT_REG, 2), "little") == 1000
    set_torque_limit(bus, original, label="restore")
    for m in MOTORS:
        assert int.from_bytes(bus.read(m, TORQUE_LIMIT_REG, 2), "little") == 1000


def test_level_handoff_from_p2_and_lifted_pickup_end_poses():
    model = build_pickup_model()
    target = {**v7_start(), 6: 3200}
    # Test from P2 (known 8/8 real handoff) and two representative lifted pickup end poses (with pan & roll offset)
    starts = [
        dict(config.PICKUP_5CA_REAL["p2"]),
        {1: 1550, 2: 1750, 3: 2450, 4: 2250, 5: 1948, 6: 3000},
        {1: 1180, 2: 1650, 3: 2550, 4: 2300, 5: 2148, 6: 3150},
    ]
    for idx, pose in enumerate(starts):
        wps, max_tilt, probs = plan_level_handoff(pose, target, model)
        assert probs == [], f"handoff {idx} failed screen: {probs}"
        assert len(wps) >= 2
        assert wps[-1] == target
        assert max_tilt < 32.0, f"handoff {idx} tilted too much: {max_tilt:.1f} deg"


def test_retreat_to_p2_from_low_pregrasp_pose_passes_screen():
    model = build_pickup_model()
    p2 = dict(config.PICKUP_5CA_REAL["p2"])
    # Low pre-grasp pose near table (~3-4 cm, where 'transit' 5 cm clearance fails)
    low_pose = {1: 1377, 2: 2166, 3: 2263, 4: 2859, 5: 1948, 6: 2600}
    wps, probs = plan_retreat_to_p2(low_pose, p2, model)
    assert probs == [], f"low retreat to P2 failed screen: {probs}"
    assert len(wps) >= 2 and wps[-1] == p2


def test_real_arm_state_adapter_works_with_expert_and_fusion():
    from experiments.pickup.perception_data import build_const
    from sim.pickup_expert import PickupExpert
    from sim.pickup_vision import PickupPerceptionFusion
    from sim.throw_model import counts_to_angles

    const = build_const()
    model = build_pickup_model()
    expert = PickupExpert(str(config.PICKUP_5CA_REAL["pickup_policy"]), const)
    fusion = PickupPerceptionFusion(model, const, wrist_vis_thresh=config.PICKUP_5CA_REAL["wrist_vis_thresh"])
    p2 = np.array([config.PICKUP_5CA_REAL["p2"][m] for m in range(1, 7)], float)
    state = RealArmState(p2)
    enc = counts_to_angles({m + 1: float(p2[m]) for m in range(6)}, calibrated=True)
    fusion.update(enc, c920_out={"ball_cm": (18.0, 0.0), "ball_vis": 0.99, "bowl_cm": (33.0, 0.0), "bowl_vis": 0.99},
                  wrist_out=(np.zeros(3), 0.05))
    act, phase, stage = expert.act(state, perception=fusion, enc=enc)
    assert act.shape == (6,) and np.all(np.isfinite(act))
    assert phase == "approach" and stage == "hover"


def test_async_c920_worker_start_poll_stop_restart():
    import time

    class _FakeCap:
        def __init__(self):
            self.calls = 0

        def read(self):
            self.calls += 1
            time.sleep(0.005)
            return True, np.zeros((16, 16, 3), np.uint8)

    cap = _FakeCap()
    w = AsyncC920Worker(cap, lambda frame, order="bgr": {"ball_cm": (18.0, 0.0), "ball_vis": 0.99})
    w.start()
    try:
        res, seq = None, -1
        t0 = time.monotonic()
        while res is None and time.monotonic() - t0 < 1.0:
            res, seq = w.poll(seq)
            time.sleep(0.005)
        assert res is not None and seq >= 1
        # Stale poll returns None without changing seq
        res2, seq2 = w.poll(seq)
        assert res2 is None or seq2 > seq
    finally:
        w.stop()
    calls_after_stop = cap.calls
    time.sleep(0.03)
    assert cap.calls == calls_after_stop, "Worker kept reading cap after stop()!"
    # Restartable for trial 2
    w.start()
    try:
        time.sleep(0.03)
        assert cap.calls > calls_after_stop
    finally:
        w.stop()
