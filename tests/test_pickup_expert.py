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


def test_expert_holds_pan_once_lifted_and_opens_jaw_upright():
    """Once seated upright (>=6 cm, tilt <=20 deg) in policy, hold arm steady and open jaw;
    while lifting/curling (>4 cm or tilt <65 deg), zero action[0] (pan)."""
    from sim.pickup_model import build_pickup_model
    from sim.pickup_vision import PickupPerceptionFusion

    const = _const()
    model = build_pickup_model()
    expert = PickupExpert("policies/gpu_pickup/run8_final.pkl", const)
    fusion = PickupPerceptionFusion(model, const)

    # 1. Lifted upright cup (tilt ~7.6 deg, height ~16 cm) with ball seated in policy -> latches upright_open,
    #    holds arm steady and opens jaw; a 1-frame noisy rel_z=-10.5 mm spike must NOT slam jaw shut!
    up_goal = np.array([1400.0, 1304.0, 3117.0, 1749.0, 2110.0, 2650.0], float)
    q_up = counts_to_q(up_goal, 0.0)
    fusion.update(q_up, wrist_out=(np.array([0.018, 0.002, 0.005]), 0.99), in_policy=True)
    expert.in_policy = True
    state = type("S", (), {
        "goal": up_goal.copy(),
        "prev_action": np.zeros(6),
        "data": type("D", (), {"qvel": np.zeros(6)})(),
    })()
    act, phase, _ = expert.act(state, perception=fusion, enc=q_up)
    assert phase == "policy" and expert.upright_open
    assert np.allclose(act[:5], 0.0), f"expected arm steady once seated upright, got {act[:5]}"
    assert act[5] > 0.5, f"expected jaw to open once seated upright, got {act[5]}"

    # 1b. Noisy rel_z=-25 mm spike while still upright above 15 cm -> latch keeps arm steady & jaw opening!
    fusion.rel_cup = np.array([0.015, -0.015, -0.025])
    act_n, phase_n, _ = expert.act(state, perception=fusion, enc=q_up)
    assert phase_n == "policy" and expert.upright_open
    assert np.allclose(act_n[:5], 0.0) and act_n[5] > 0.5

    # 2. Lifted mid-curl (not yet in_cup, fresh expert) -> holds pan steady (action[0]==0.0) while policy curls arm
    expert.reset()
    expert.in_policy = True
    fusion.update(q_up, wrist_out=(np.array([0.040, 0.005, 0.010]), 0.99), in_policy=True)
    act_mid, phase_mid, _ = expert.act(state, perception=fusion, enc=q_up)
    assert phase_mid == "policy" and not expert.upright_open and act_mid[0] == 0.0
