"""Offline regression checks for the frozen-forecast scorer and baseline adapter."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.predict_servo_model_v2 import current_hold
from experiments.score_servo_model_v2 import PREDICTIONS, score_run
from experiments.servo_model import simulate_segment
from sim.fitted_servo import load_params


class ForecastTests(unittest.TestCase):
    def test_shifted_elbow_with_distinct_step_and_return_errors(self):
        record = json.loads(PREDICTIONS.read_bytes())
        pose = record["poses"]["elbow"]
        run = pose["runs"][0]
        # Different encoder origin, 1 ms real samples, known +2/-3 count
        # discrepancies. The elbow's recorded start_pose differs from its goal.
        shift = 37
        t = np.arange(4000) / 1000
        goal = np.full(t.shape, pose["initial_goal_counts"] + shift)
        position = np.full(t.shape, pose["start_pose"]["3"] + shift, dtype=float)
        for edge, lo, hi, error in (("step", 1, 2.5, 2), ("back", 2.5, 4, -3)):
            phase = run[edge]
            mask = (lo <= t) & (t < hi)
            goal[mask] = phase["goal_counts"] + shift
            position[mask] = np.interp(t[mask] - lo, record["t_s"],
                                       phase["v2"]["position_counts"]) + shift + error
        start_pose = dict(pose["start_pose"])
        start_pose["3"] += shift
        log = {"meta": {"motor": 3, "p_gain": 16, "amplitude": 150, "start_pose": start_pose},
               "t": t.tolist(), "goal": goal.tolist(), "position": position.tolist()}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(log))
            _, scores = score_run(path, record["t_s"], pose, run)
        self.assertAlmostEqual(scores["v2"]["rmse"], np.sqrt(6.5), places=8)
        np.testing.assert_allclose(scores["v2"]["stop_delta"], [-2, 3], atol=0.00001)
        self.assertGreater(scores["current"]["rmse"], scores["v2"]["rmse"])

    def test_long_hold_baseline_matches_original_window(self):
        params = load_params()
        args = [params[k] for k in ("delay_s", "k", "kd", "U", "c", "f")]
        for before, after, x0 in [(1393, 1693, 1399), (1693, 1393, 1690)]:
            t, x, _ = current_hold(params, 32, before, after, x0, 0, 1.5)
            seg = dict(t=t[t <= 1.2], x0=x0, goal_before=before, goal_after=after)
            expected = simulate_segment(seg, 32, *args)
            np.testing.assert_array_equal(x[t <= 1.2], expected)


if __name__ == "__main__":
    unittest.main()
