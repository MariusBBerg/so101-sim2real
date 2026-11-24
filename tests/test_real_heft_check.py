"""Offline tests for Step 7 Test 1 (real_heft_check) and Test 2 (check_wrist_obj_real). No hardware."""

import numpy as np

from experiments.multi_obj.real_heft_check import (
    HEFT_P_GAIN, LEG_S, RATE, SETTLE_S, analyze_sweep, build_sweep_poses, smooth_qvel,
)
from experiments.pickup.real_session1 import screen_route
from sim.heft_estimator import HeftEstimator, _native_model, _native_trajectory
from sim.pickup_model import ball_rest_in_cup


def test_heft_sweep_poses_pass_transit_screen():
    start, base_d, low_d, high_d, _, _ = build_sweep_poses()
    probs = screen_route([start, base_d, low_d, high_d, low_d, base_d, start], "transit")
    assert probs == [], probs


def test_analyze_sweep_recovers_simulated_mass():
    _, _, _, _, base, _ = build_sweep_poses()
    model = _native_model(ball_rest_in_cup())
    holds, sweeps = _native_trajectory(model, base, mass_kg=0.045, friction_scale=1.0)
    # Build synthetic telemetry dict at 30 Hz-like spacing matching analyze_sweep's contract
    n_h, n_s = len(holds[0]), len(sweeps[0])
    pos = np.concatenate([holds[0], sweeps[0]], axis=0)
    goal = np.concatenate([holds[1], sweeps[1]], axis=0)
    dt = 0.02
    times = np.arange(n_h + n_s) * dt
    # phases: hold < 0, first half of sweeps in [0.22, 0.88], second half in [1.22, 1.88]
    mid = n_s // 2
    phases = np.concatenate([
        np.linspace(-0.2, -0.01, n_h),
        np.linspace(0.22, 0.88, mid),
        np.linspace(1.22, 1.88, n_s - mid),
    ])
    tel = {"times": times.tolist(), "phases": phases.tolist(), "pos": pos.tolist(), "goal": goal.tolist(),
           "n_settle": n_h, "n_leg": round(LEG_S * RATE)}
    est_s, est_p = analyze_sweep(tel, HeftEstimator(p_gain=HEFT_P_GAIN))
    assert est_p.samples >= 6
    assert abs(est_p.mass_g - 45.0) < 5.0
    assert np.isfinite(est_s.mass_g)
    assert smooth_qvel(times, pos).shape == pos.shape
