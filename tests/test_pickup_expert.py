"""Step 5c.3: regression tests for sim/pickup_ik.py hover safety and sim/pickup_expert.py recovery / noise rules."""

import math

import mujoco
import numpy as np

from sim.pickup_cpu import PickupCPU, counts_to_q
from sim.pickup_expert import (
    GRIP_CLOSED,
    JAW_OPEN,
    JAW_PREGRASP,
    PickupExpert,
    toward,
)
from sim.pickup_ik import pregrasp_table
from sim.pickup_safety import count_ranges, screen_path, screen_pose
from sim.throw_cup import CUP_BODY
from sim.throw_frame import ruler_heading
from sim.vision_scene import cm_to_world


def _const():
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    ranges = count_ranges()
    low = np.array([ranges[m][0] for m in range(1, 7)], float)
    high = np.array([ranges[m][1] for m in range(1, 7)], float)
    from sim.pickup_model import ball_rest_in_cup
    rest = np.asarray(ball_rest_in_cup(), float)
    return {
        "low": low,
        "high": high,
        "max_delta": np.array([40.0, 40.0, 40.0, 40.0, 60.0, 60.0]),
        "torque_max": 2.94,
        "rest": rest,
        "axis": np.asarray(axis, float),
        "rot": np.array([[c, s], [-s, c]]),
        "table": pregrasp_table(),
    }


def _draw(pose, ball_xy):
    return {
        "start": np.asarray(pose, float),
        "ball_xy": np.asarray(ball_xy, float),
        "lift_offset": 0.0,
        "jaw_friction": 1.0,
        "ball_slide": 0.6,
        "ball_roll": 1e-4,
        "joint_friction": np.ones(6),
        "acceleration": 1.0,
        "torque_scale": 1.0,
        "delay_ticks": 0,
        "ball_bias": np.zeros(2),
    }


def test_hover_table_bounded_and_safe():
    """Every lookup hover must be bounded (no undamped Jacobian singularity) and pass the pickup screen."""
    table = pregrasp_table()
    diffs = np.max(np.abs(table["poses"][:, :5] - table["hovers"][:, :5]), axis=1)
    assert diffs.max() < 500, f"hover singularity regression: max diff {diffs.max()}"
    path_idxs = set(range(0, len(diffs), 12)) | set(np.argsort(diffs)[-16:].tolist())
    for i, (pose, hov) in enumerate(zip(table["poses"], table["hovers"])):
        h_dict = {m + 1: int(round(c)) for m, c in enumerate(np.r_[hov[:5], JAW_OPEN])}
        assert screen_pose(h_dict, "pickup")[0] == [], f"unsafe hover at pool idx {i}"
        if i in path_idxs:
            p_dict = {m + 1: int(round(c)) for m, c in enumerate(np.r_[pose[:5], JAW_OPEN])}
            assert screen_path([p_dict], "pickup", start=h_dict) == [], f"unsafe descent at pool idx {i}"


def test_toward_decouples_arm_and_jaw():
    """Jaw travel must not throttle arm noise rejection."""
    goal = np.array([1500.0, 2000.0, 2000.0, 2800.0, 2048.0, 3200.0])
    target = np.array([1520.0, 2000.0, 2000.0, 2800.0, 2048.0, 2600.0])
    max_delta = np.array([40.0, 40.0, 40.0, 40.0, 60.0, 60.0])
    act = toward(goal, target, max_delta)
    assert abs(act[0] - 0.5) < 1e-9     # full 20-count pan correction, not throttled 10x by 600-count jaw diff
    assert abs(act[5] - (-1.0)) < 1e-9  # full jaw closing step


def test_expert_policy_hysteresis_and_sideways_nudge_retreat():
    """Sideways 4 cm nudge must exit policy and retreat with jaw fixed; jaw noise in policy must not exit."""
    const = _const()
    env = PickupCPU(const, cup="coarse")
    expert = PickupExpert("policies/gpu_pickup/run8_final.pkl", const)
    ball_xy = cm_to_world(18.0, 0.0)
    from sim.pickup_ik import lookup
    target, _ = lookup(const["table"], ball_xy)
    target = np.clip(target, const["low"], const["high"])
    target[5] = JAW_PREGRASP
    env.reset(_draw(target, ball_xy), seed=0)
    expert.reset()

    # At aligned pre-grasp with jaw closed: enters policy.
    _, phase, _ = expert.act(env)
    assert phase == "policy"

    # Mild jaw noise (2600 -> 2760) while ball is still in pinch window: must STAY in policy.
    env.goal[5] = 2760.0
    _, phase, _ = expert.act(env)
    assert phase == "policy"

    # 4 cm sideways nudge: must EXIT policy and enter retreat with jaw held fixed (action[5] == 0).
    env.goal[5] = JAW_PREGRASP
    env.data.qpos[env.ball_q + 1] += 0.04
    mujoco.mj_forward(env.model, env.data)
    act, phase, stage = expert.act(env)
    assert phase == "approach" and stage == "retreat"
    assert abs(act[5]) < 1e-9, f"retreat must hold jaw fixed while low, got jaw action {act[5]}"


def test_expert_close_hysteresis_does_not_snap_jaw_open():
    """Once jaw closing has started (goal[5] < 3100), moderate joint noise must not snap jaw back to 3200."""
    const = _const()
    env = PickupCPU(const, cup="coarse")
    expert = PickupExpert("policies/gpu_pickup/run8_final.pkl", const)
    ball_xy = cm_to_world(18.0, 0.0)
    from sim.pickup_ik import lookup
    target, _ = lookup(const["table"], ball_xy)
    target = np.clip(target, const["low"], const["high"])
    perturbed = target.copy()
    perturbed[0] += 45.0   # > NEAR_TARGET_ARM (35) but < CLOSE_EXIT_ARM (80)
    perturbed[5] = 2900.0  # closing in progress
    env.reset(_draw(perturbed, ball_xy), seed=0)
    expert.reset()
    act, phase, stage = expert.act(env)
    assert phase == "approach" and stage == "close"
    assert act[5] < 0, f"expected jaw to keep closing, got {act[5]}"


def test_expert_holds_pan_once_lifted_and_fine_centers_anchor_on_descent():
    """1) Once lifted >4 cm or curled <65 deg in policy, action[0] (pan) must be 0.0.
    2) During perception descent (hover_reached=True), 1.5 cm refinement updates self.anchor without resetting hover_reached,
       while a >2.5 cm nudge resets hover_reached=False."""
    from sim.pickup_model import build_pickup_model
    from sim.pickup_vision import PickupPerceptionFusion
    from sim.throw_env import v7_start
    from sim.throw_model import BALL_RADIUS

    const = _const()
    model = build_pickup_model()
    expert = PickupExpert("policies/gpu_pickup/run8_final.pkl", const)
    fusion = PickupPerceptionFusion(model, const)

    # 1. Lifted upright cup (tilt ~7.6 deg, height ~16 cm) with ball seated in policy -> holds arm steady and opens jaw!
    up_goal = np.array([1400.0, 1304.0, 3117.0, 1749.0, 2110.0, 2650.0], float)
    q_up = counts_to_q(up_goal, 0.0)
    fusion.update(q_up, wrist_out=(np.array([0.005, 0.001, 0.002]), 0.99), in_policy=True)
    expert.in_policy = True
    state = type("S", (), {
        "goal": up_goal.copy(),
        "prev_action": np.zeros(6),
        "data": type("D", (), {"qvel": np.zeros(6)})(),
    })()
    act, phase, _ = expert.act(state, perception=fusion, enc=q_up)
    assert phase == "policy"
    assert np.allclose(act[:5], 0.0), f"expected arm steady once seated upright, got {act[:5]}"
    assert act[5] > 0.5, f"expected jaw to open once seated upright, got {act[5]}"

    # 1b. Lifted mid-curl (not yet in_cup) -> holds pan steady (action[0]==0.0) while policy curls arm
    fusion.update(q_up, wrist_out=(np.array([0.025, 0.005, 0.010]), 0.99), in_policy=True)
    act_mid, phase_mid, _ = expert.act(state, perception=fusion, enc=q_up)
    assert phase_mid == "policy" and act_mid[0] == 0.0

    # 2. Descent fine-centering: 1.5 cm refinement moves anchor cleanly without resetting hover_reached
    expert.reset()
    anchor0 = cm_to_world(17.0, 0.0)
    expert.anchor = anchor0.copy()
    expert.hover_reached = True
    fusion.source = "wrist"
    fusion.rel_cup = np.array([0.035, 0.005, 0.010])  # < 6 cm close range -> direct snap
    fusion.ball_world = np.r_[cm_to_world(18.5, 0.0), BALL_RADIUS]  # 1.5 cm shift <= 2.5 cm
    state_open = type("S", (), {"goal": np.array([1381, 1994, 2982, 1261, 2048, 3200], float)})()
    expert._update_anchor(state_open, perception=fusion)
    assert expert.hover_reached is True, "1.5 cm close-range refinement must NOT reset hover_reached"
    assert np.allclose(expert.anchor, fusion.ball_world[:2], atol=1e-9)

    # Genuine 3.5 cm nudge (> 2.5 cm) MUST reset hover_reached = False
    fusion.ball_world = np.r_[cm_to_world(18.5, 3.5), BALL_RADIUS]
    expert._update_anchor(state_open, perception=fusion)
    assert expert.hover_reached is False, "3.5 cm nudge must reset hover_reached"
