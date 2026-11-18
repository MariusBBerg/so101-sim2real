"""Exercise the real logger schema using only frozen curves and fabricated samples."""

import json
import unittest

import numpy as np

from experiments.score_exp11 import ROOT, checked_bytes, score_file, winner


class StreamScoringTests(unittest.TestCase):
    def test_all_frozen_files_and_shift_sign(self):
        out = ROOT / "predictions/batch1.json"
        reg = json.loads(checked_bytes(out, out.with_suffix(".sha256").read_text().strip()))
        self.assertEqual(len(reg["files"]), 12)
        for key, entry in reg["files"].items():
            command = json.loads(checked_bytes(ROOT / "commands" / f"{key}.json",
                                               entry["command_sha256"]))
            t = np.asarray(entry["t_s"])
            self.assertAlmostEqual(t[-1], len(command["goals"])/command["rate_hz"] + command["post_hold_s"])
            self.assertTrue(np.all(np.diff(t) > 0))
            writes = [dict(phase="stream", goal=g, t_due=k/command["rate_hz"])
                      for k, g in enumerate(command["goals"])]
            meta = dict(name=key, command_sha256=entry["command_sha256"], p_gain=command["p_gain"],
                        order=reg["order"].index(key), run_order=reg["order"])
            log = dict(meta=meta, goal_writes=writes, samples={})
            for truth in ("v1", "v2"):
                q = np.asarray(entry[truth])
                self.assertEqual(q.shape, (len(t), 6))
                self.assertTrue(np.isfinite(q).all())
                for delay in (0, 0.037):
                    for j in range(6):
                        ts = np.arange(-0.19 + 0.0004*j, t[-1], 0.007)
                        ys = np.interp(ts-delay, t, q[:, j])
                        if j >= 4:
                            ys += 500  # torque-on positions unknown
                        log["samples"][str(j+1)] = dict(t=ts, position=ys)
                    metrics = score_file(key, entry, command, log, reg["order"])
                    score, lag = metrics[truth][-1]
                    self.assertEqual(lag, str(round(delay*1000)), (key, truth))
                    if delay == 0:
                        self.assertLess(score, 1e-9)
                        self.assertLess(max(x[0] for x in metrics[truth]), 1e-9)
            meta["command_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                score_file(key, entry, command, log, reg["order"])

    def test_margin_includes_boundary(self):
        self.assertEqual(winner(5, 3), "v2")
        self.assertEqual(winner(2, 4), "v1")
        self.assertEqual(winner(4, 3), "tie")


if __name__ == "__main__":
    unittest.main()
