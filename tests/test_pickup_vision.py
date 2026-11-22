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

    # Step 2a: First consistent wrist frame waits for confirmation (prevents single-frame glare switch)
    _, _, _, src2a = fusion.update(q_enc, wrist_out=(rel_true, 0.95), in_policy=False)
    assert src2a == "c920"

    # Step 2b: Second consistent wrist frame -> switches to wrist, zero velocity spike, exact sag-free ball_z = 2.0 cm!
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


def test_fusion_rejects_midair_glare_and_c920_mismatch_and_expert_blocks_hover_lift_jitter():
    """Reproduces Trial 1 real bugs:
    1) Mid-air wrist outlier (raw_world[2] > BALL_RADIUS + 4.5 cm) must be rejected and not poison z_bias.
    2) Wrist detection disagreeing with C920 by >7.5 cm must not switch from C920 to wrist.
    3) +9 mm wrist depth jitter while hovering 7-10 cm away with jaw open must NOT trigger PickupExpert policy.
    """
    import config
    from sim.pickup_expert import PickupExpert

    model = build_pickup_model()
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    const = {
        "rest": np.asarray(ball_rest_in_cup(), float),
        "axis": np.asarray(axis, float),
        "rot": np.array([[c, s], [-s, c]]),
    }
    fusion = PickupPerceptionFusion(model, const, wrist_vis_thresh=0.38)
    # High hover pose (cup ~12 cm above table)
    p2 = np.array([1381, 1994, 2982, 1261, 2048, 3200], float)
    q_enc = counts_to_q(p2, 0.0)
    c920_ok = {"ball_cm": (18.0, 0.0), "ball_vis": 0.99, "bowl_cm": (33.0, 0.0), "bowl_vis": 0.99}
    fusion.update(q_enc, c920_out=c920_ok, wrist_out=(np.zeros(3), 0.05), in_policy=False)

    # 1. Impossible mid-air wrist glare hit inside cup at P2 height (raw_world[2] ~ 12 cm >> 6.5 cm)
    for _ in range(3):
        bw, _, _, src = fusion.update(q_enc, wrist_out=(np.array([0.008, 0.010, -0.011]), 0.95), in_policy=False)
        assert src == "c920", f"mid-air glare spike was accepted: src={src}, bz={bw[2]*100:.2f} cm"
        assert fusion.z_bias is None, f"z_bias poisoned by mid-air outlier: {fusion.z_bias}"

    # 2. Plausible table-z wrist glitch but 14 cm off from C920 xy -> rejected
    cup_pos, cr, seat, _ = fusion._kinematics(q_enc)
    wrong_world = np.r_[cm_to_world(32.0, 0.0), BALL_RADIUS + 0.01]
    rel_wrong = cr.T @ (wrong_world - seat)
    for _ in range(3):
        _, _, _, src = fusion.update(q_enc, wrist_out=(rel_wrong, 0.90), in_policy=False)
        assert src == "c920", "C920-inconsistent wrist hit was accepted"

    # 3. Hovering 8 cm above ball with jaw open (3200) and +9 mm depth jitter (bz = 2.9 cm) -> MUST NOT trigger policy!
    expert = PickupExpert(str(config.PICKUP_5CA_REAL["pickup_policy"]), const)
    fusion.ball_world = np.r_[cm_to_world(18.0, 0.0), BALL_RADIUS + 0.009]
    fusion.rel_cup = np.array([0.070, 0.003, 0.015])  # ||rel|| = 7.2 cm
    state = type("S", (), {"goal": p2.copy()})()
    want_pol, lifted = expert._want_policy(state, perception=fusion)
    assert not want_pol and not lifted, f"hover depth jitter falsely triggered policy: want_pol={want_pol}, lifted={lifted}"

    # 4. Once in policy (or jaw closed in pinch window) and lifted 9 mm near cup (<5.2 cm), policy MUST stay active!
    fusion.rel_cup = np.array([0.015, 0.002, 0.010])
    state_closed = type("S", (), {"goal": np.array([1381, 1994, 2982, 1261, 2048, 2600], float)})()
    want_pol2, lifted2 = expert._want_policy(state_closed, perception=fusion)
    assert want_pol2 and lifted2, "real close-range lift must keep policy active"


def test_fusion_hover_jitter_smoothing_prevents_vel_block_and_retarget_thrash():
    """Reproduces Trial 1 Run 2 bug: +-1.5 cm raw hover wrist jitter on a stationary ball must keep
    ball_vel < 6 cm/s and zero anchor retargets, while still detecting a real 15 cm/s rolling ball."""
    from sim.pickup_expert import BALL_STILL_MPS, RETARGET_PERCEPTION_HOVER_M

    model = build_pickup_model()
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    const = {"rest": np.asarray(ball_rest_in_cup(), float), "axis": np.asarray(axis, float),
             "rot": np.array([[c, s], [-s, c]])}
    fusion = PickupPerceptionFusion(model, const, wrist_vis_thresh=0.38)
    # Hover pose ~8 cm above (18, 0)
    hover_counts = np.array([1381, 2000, 2600, 2200, 1948, 3200], float)
    q_enc = counts_to_q(hover_counts, 0.0)
    _, cr, seat, _ = fusion._kinematics(q_enc)
    ball_true = np.r_[cm_to_world(18.0, 0.0), BALL_RADIUS]
    rel_true = cr.T @ (ball_true - seat)
    c920_ok = {"ball_cm": (18.0, 0.0), "ball_vis": 0.99, "bowl_cm": (33.0, 0.0), "bowl_vis": 0.99}
    fusion.update(q_enc, c920_out=c920_ok, wrist_out=(np.zeros(3), 0.0), in_policy=False)

    rng = np.random.default_rng(42)
    speeds, anchor, retargets = [], None, 0
    for _ in range(120):
        noisy_rel = rel_true + rng.normal(0.0, 0.012, size=3)
        bw, bv, _, src = fusion.update(q_enc, wrist_out=(noisy_rel, 0.95), in_policy=False)
        if src == "wrist":
            speeds.append(float(np.linalg.norm(bv[:2])))
            if anchor is None or np.linalg.norm(bw[:2] - anchor) > RETARGET_PERCEPTION_HOVER_M:
                if anchor is not None:
                    retargets += 1
                anchor = bw[:2].copy()
    sp = np.array(speeds)
    assert len(sp) >= 100
    assert (sp < BALL_STILL_MPS).mean() >= 0.90, f"stationary jitter still tripped BALL_STILL_MPS: p90={np.percentile(sp, 90)*100:.2f} cm/s"
    assert retargets <= 1, f"stationary hover jitter caused {retargets} retargets"

    # Real 15 cm/s rolling ball must still exceed BALL_STILL_MPS within 0.3 s
    rolling_speeds = []
    for k in range(1, 15):
        b_roll = ball_true + np.array([0.15 * k / 30.0, 0.0, 0.0])
        _, bv, _, src = fusion.update(q_enc, wrist_out=(cr.T @ (b_roll - seat), 0.95), in_policy=False)
        assert src == "wrist"
        rolling_speeds.append(float(np.linalg.norm(bv[:2])))
    assert max(rolling_speeds) > 0.09, f"real rolling ball not detected: max={max(rolling_speeds)*100:.1f} cm/s"


def test_in_policy_spike_clamp_dropout_hold_debounce_and_carried_cup_acceptance():
    """Reproduces Trial 1 Run 4 k=103..115 bug:
    1) Single-frame mid-lift +58 mm rel_cup spike while in_policy is clamped to prev rel_cup.
    2) Brief 3-frame wrist dropout mid-curl holds cup-frame rel_cup instead of teleporting to table-z C920.
    3) Policy exit debounce keeps policy active through brief non-policy glitches and exits cleanly if sustained.
    4) Upright lifted cup (tilt <= 45 deg, cup_z > 8 cm) with ball seated inside is accepted even when not in_policy.
    """
    import config
    from sim.pickup_expert import POLICY_EXIT_STREAK, PickupExpert
    from sim.throw_env import v7_start

    model = build_pickup_model()
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    const = {"rest": np.asarray(ball_rest_in_cup(), float), "axis": np.asarray(axis, float),
             "rot": np.array([[c, s], [-s, c]])}
    fusion = PickupPerceptionFusion(model, const, wrist_vis_thresh=0.38)
    # Upright lifted pose (~18 cm high, tilt ~10 deg)
    v7 = v7_start()
    upright_counts = np.array([v7[m] for m in range(1, 6)] + [2650.0], float)
    q_up = counts_to_q(upright_counts, 0.0)
    c920_stale = {"ball_cm": (17.0, 0.0), "ball_vis": 0.99, "bowl_cm": (33.0, 0.0), "bowl_vis": 0.99}
    fusion.update(q_up, c920_out=c920_stale, wrist_out=(np.array([0.012, -0.003, 0.021]), 0.90), in_policy=True)
    assert fusion.source == "wrist"

    # 1. Single-frame +58 mm spike (Run 4 k=103: rel=[21.8, -18.8, 78.8] mm) -> clamped cleanly!
    bw_s, _, rel_s, src_s = fusion.update(q_up, wrist_out=(np.array([0.0218, -0.0188, 0.0788]), 0.88), in_policy=True)
    assert src_s == "wrist"
    assert float(np.linalg.norm(rel_s)) < 0.035, f"in-policy spike leaked through: rel={rel_s*1000} mm"
    assert bw_s[2] > 0.10

    # 2. Brief 3-frame mid-curl wrist dropout (Run 4 k=104..106) -> holds cup-frame rel_cup, stays >10 cm high!
    for _ in range(3):
        bw_h, _, rel_h, src_h = fusion.update(q_up, wrist_out=(np.zeros(3), 0.08), in_policy=True)
        assert src_h == "wrist_hold"
        assert float(np.linalg.norm(rel_h)) < 0.035
        assert bw_h[2] > 0.10

    # 3. Recovery on k=107 (ball seated cleanly inside upright cup)
    bw_r, _, rel_r, src_r = fusion.update(q_up, wrist_out=(np.array([0.004, 0.002, 0.001]), 0.99), in_policy=True)
    assert src_r == "wrist" and float(np.linalg.norm(rel_r)) < 0.015

    # 4. Upright lifted cup with seated ball accepted even if in_policy=False AFTER policy has run (2-frame confirm,
    #    does NOT poison z_bias), while P2 mid-air glare BEFORE any grasp attempt stays rejected.
    fusion.reset()
    fusion._had_policy = True
    fusion.update(q_up, c920_out=c920_stale, wrist_out=(np.zeros(3), 0.05), in_policy=False)
    _, _, _, src_c1 = fusion.update(q_up, wrist_out=(np.array([0.003, 0.001, 0.000]), 0.99), in_policy=False)
    assert src_c1 == "c920"
    bw_c2, _, rel_c2, src_c2 = fusion.update(q_up, wrist_out=(np.array([0.003, 0.001, 0.000]), 0.99), in_policy=False)
    assert src_c2 == "wrist", "seated ball inside upright lifted cup was rejected by table-z guard!"
    assert bw_c2[2] > 0.10 and fusion.z_bias is None

    # 5. Policy exit debounce: stays in policy for POLICY_EXIT_STREAK - 1 frames, exits on frame POLICY_EXIT_STREAK
    from experiments.pickup.perception_data import build_const
    full_const = build_const()
    expert = PickupExpert(str(config.PICKUP_5CA_REAL["pickup_policy"]), full_const)
    expert.in_policy = True
    fusion.ball_world = np.r_[cm_to_world(18.0, 0.0), BALL_RADIUS]
    fusion.rel_cup = np.array([0.10, 0.0, 0.0])  # far away -> _want_policy is False
    state = type("S", (), {
        "goal": np.array([1381, 1994, 2982, 1261, 2048, 3200], float),
        "prev_action": np.zeros(6),
        "data": type("D", (), {"qvel": np.zeros(6)})(),
    })()
    for step_i in range(POLICY_EXIT_STREAK - 1):
        _, phase, _ = expert.act(state, perception=fusion, enc=q_up)
        assert phase == "policy", f"exited policy too early at debounce step {step_i + 1}"
    _, phase_exit, _ = expert.act(state, perception=fusion, enc=q_up)
    assert phase_exit == "approach" and not expert.in_policy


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
