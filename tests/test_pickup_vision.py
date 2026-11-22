"""Step 5c-A: unit tests for sim/pickup_vision.py (C920PickupHead, WristBallNet, and sag-cancelling fusion)."""

import math
import time

import mujoco
import numpy as np
import torch

from sim.pickup_cpu import counts_to_q
from sim.pickup_model import ball_rest_in_cup, build_pickup_model
from sim.pickup_vision import (
    C920PickupHead,
    PickupPerceptionFusion,
    WRIST_H,
    WRIST_W,
    WristBallNet,
    c920_to_cm,
    wrist_to_m,
)
from sim.throw_cup import CUP_BODY
from sim.throw_frame import ruler_heading
from sim.throw_model import BALL_RADIUS
from sim.vision_model import GRID_H, GRID_W
from sim.vision_scene import cm_to_world


def test_wrist_ball_net_shapes_and_cpu_latency():
    net = WristBallNet().eval()
    x = torch.rand(2, 3, WRIST_H, WRIST_W)
    with torch.no_grad():
        emb = net.encode(x)
        out = net(x)
    assert emb.shape == (2, net.embed_dim)
    assert out.shape == (2, 4)
    rel_m, p = wrist_to_m(out)
    assert rel_m.shape == (2, 3) and p.shape == (2,)
    assert ((p >= 0) & (p <= 1)).all()
    x1 = torch.rand(1, 3, WRIST_H, WRIST_W)
    with torch.no_grad():
        for _ in range(10):
            net(x1)
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            net(x1)
            ts.append((time.perf_counter() - t0) * 1000)
    assert np.median(ts) < 5.0, f"wrist CNN too slow on CPU: {np.median(ts):.2f} ms"


def test_c920_pickup_head_shapes():
    head = C920PickupHead().eval()
    tokens = torch.randn(2, GRID_H * GRID_W, 384)
    with torch.no_grad():
        out = head(tokens)
    assert out.shape == (2, 6)
    bcm, bp, rcm, rp = c920_to_cm(out)
    assert bcm.shape == (2, 2) and rcm.shape == (2, 2)
    assert bp.shape == (2,) and rp.shape == (2,)


def test_fusion_cancels_4p5_deg_hidden_lift_sag_on_table_and_zero_switch_vel_spike():
    """Under +4.5 deg hidden lift sag, online table-z bias keeps ball_z at 2.0 cm on the table, rel_cup is sag-free,
    and switching from C920 to wrist produces zero velocity spike."""
    model = build_pickup_model()
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    const = {
        "rest": np.asarray(ball_rest_in_cup(), float),
        "axis": np.asarray(axis, float),
        "rot": np.array([[c, s], [-s, c]]),
    }
    fusion = PickupPerceptionFusion(model, const)

    # Physical plant at session-1 (19, 0) pre-grasp WITH +4.5 deg hidden lift sag!
    pregrasp = np.array([1377, 2166, 2263, 2859, 1948, 2600], float)
    sag_rad = math.radians(4.5)
    q_phys = counts_to_q(pregrasp, sag_rad)
    q_enc = counts_to_q(pregrasp, 0.0)
    d_phys = mujoco.MjData(model)
    d_phys.qpos[:6] = q_phys
    mujoco.mj_kinematics(model, d_phys)
    cup = model.body(CUP_BODY).id
    cr_phys = d_phys.xmat[cup].reshape(3, 3)
    seat_phys = d_phys.xpos[cup] + cr_phys @ const["rest"]

    ball_true = np.r_[cm_to_world(19.0, 0.0), BALL_RADIUS]
    rel_true = cr_phys.T @ (ball_true - seat_phys)  # exact physical cup-frame vector

    # Step 1: C920 only (high approach, wrist doesn't see ball yet)
    bw1, bv1, _, src1 = fusion.update(
        q_enc,
        c920_out={"ball_cm": (20.5, 0.5), "ball_vis": 0.95, "bowl_cm": (34.0, -5.0), "bowl_vis": 0.99},
        wrist_out=(np.zeros(3), 0.05),
        in_policy=False,
    )
    assert src1 == "c920" and np.allclose(bv1, 0.0)
    assert fusion.bowl_cm is not None and abs(fusion.bowl_cm[0] - 34.0) < 1e-6

    # Step 2: Wrist sees ball on the table -> switches to wrist, zero velocity spike, exact sag-free ball_z = 2.0 cm!
    bw2, bv2, rel2, src2 = fusion.update(q_enc, wrist_out=(rel_true, 0.95), in_policy=False)
    assert src2 == "wrist"
    assert np.allclose(bv2, 0.0), f"switch velocity spike: {bv2}"
    assert np.allclose(rel2, rel_true, atol=1e-9)
    assert abs(bw2[2] - BALL_RADIUS) < 0.002, f"ball_z leaked sag: {bw2[2] * 100:.2f} cm (expected 2.00 cm)"
    # Verify z_bias actually captured the ~1.4 cm sag (without correction raw_z would have been > 3.0 cm!)
    assert fusion.z_bias > 0.008, f"expected >0.8 cm sag bias captured, got {fusion.z_bias * 100:.2f} cm"

    # Step 3: Policy observation matches 47-dim contract and passes sag-free rel_cup * 10 directly
    obs = fusion.policy_obs(q_enc, np.zeros(6), pregrasp, np.zeros(6), clock=0.0)
    assert obs.shape == (47,)
    assert np.allclose(obs[32:35], rel_true * 10.0, atol=1e-6)


def test_fusion_async_c920_velocity_uses_actual_elapsed_time():
    """Async C920 updates every 5 steps must not produce 0 / 5x velocity sawtooth spikes."""
    model = build_pickup_model()
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    const = {"rest": np.asarray(ball_rest_in_cup(), float), "axis": np.asarray(axis, float),
             "rot": np.array([[c, s], [-s, c]])}
    fusion = PickupPerceptionFusion(model, const, dt=1.0 / 30.0, vel_alpha=1.0)
    q_enc = counts_to_q(np.array([1381, 1994, 2982, 1261, 2048, 3200], float), 0.0)

    # Ball moving at exactly +6.0 cm/s along x (1.0 cm per 5 steps = 0.06 m/s)
    speeds = []
    for t in range(16):
        c920_out = {"ball_cm": (15.0 + 0.2 * t, 0.0), "ball_vis": 0.99,
                    "bowl_cm": (34.0, 0.0), "bowl_vis": 0.99} if t % 5 == 0 else None
        _, bv, _, src = fusion.update(q_enc, c920_out=c920_out, wrist_out=(np.zeros(3), 0.0))
        assert src == "c920"
        if t >= 5:
            speeds.append(float(np.linalg.norm(bv)))
    # After first interval (t=5..15), estimated speed should be steady at ~0.06 m/s (never 0 or 0.30 m/s!).
    assert all(abs(v - 0.06) < 0.005 for v in speeds), f"bad async C920 speeds: {speeds}"
