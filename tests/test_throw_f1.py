"""Throw F1: the scoring pipeline and the safety screen, on synthetic data (no arm)."""

import hashlib
import json
import math

import numpy as np

import config
from experiments.throw.f1_plan import arm_part, edge_metrics, end_pose, runs, screen_path, screen_session
from experiments.throw.f1_score import FORECAST, score
from sim.servo_model_v2 import FITTED, position_reference


def test_peak_speed_of_a_triangle_profile():
    """Rest-to-rest triangle over d counts: peak speed sqrt(A d), minus the 20 ms window's
    averaging: the mean of a linear drop from the peak to A * 0.010 below it at the window ends."""
    d, a = 1200, FITTED.acceleration
    t = np.arange(0, 2.0, 0.001)
    q = 1000 + position_reference(t, 0, d, a)
    m = edge_metrics(t, q, 1000, 1000 + d)
    assert math.isclose(m["peak_speed"], math.sqrt(a * d) - a * 0.005, rel_tol=1e-4)
    assert m["overshoot"] == 0 and abs(m["stop_error"]) < 1e-9


def test_screen_rejects_a_path_into_the_table():
    pose = arm_part(end_pose())
    low = dict(pose)
    low[2] += 600  # shoulder forward and down from the ready pose
    _, problems = screen_path(pose, low, {5: 2048, 6: 2658}, "test")
    assert problems


def test_session_screen_passes_from_ready():
    _, problems = screen_session(arm_part(end_pose()), {5: 2048, 6: 2658}, runs())
    assert not problems


def test_score_on_the_forecast_itself(tmp_path):
    """Logs made from the forecast's own trajectories: R1 passes with ~0 error, no ceiling,
    and R3's bound equals the forecast's."""
    forecast = json.loads(FORECAST.read_text())
    sha = hashlib.sha256(FORECAST.read_bytes()).hexdigest()
    for run in runs():
        f = forecast["runs"][run["name"]]
        samples = {str(m): {"t": [], "position": [], "speed": [], "load": []} for m in (1, 2, 3, 4)}
        samples[str(run["motor"])]["t"] = f["t"]
        samples[str(run["motor"])]["position"] = f["position"]
        log = {"samples": samples,
               "goal_writes": [{"phase": "hold", "t": -1.0}, {"phase": "step", "t": 0.0},
                               {"phase": "back", "t": config.THROW_F1_HOLD_UP_S}],
               "meta": {"forecast_sha256": sha, "moving_joint_rate_hz": 200.0,
                        "voltage_before": 120, "voltage_after": 120, "inside_envelope": True}}
        (tmp_path / f"{run['name']}.json").write_text(json.dumps(log))
    verdicts = score(real_dir=tmp_path, plot=False)
    for joint in config.THROW_F1_JOINTS:
        v = verdicts[joint["motor"]]
        assert v["R1"] == "PASS" and abs(v["worst_error"]) < 0.01
        assert v["R2"] == "no ceiling"
    assert math.isclose(verdicts["R3"]["flat_range_m"], forecast["throw_bound"]["flat_range_m"],
                        rel_tol=0.02)
