"""Pure pieces of experiments/multi_obj/real_multi_pick_and_throw.py (no bus, no camera)."""

import numpy as np

from experiments.multi_obj.real_multi_pick_and_throw import LocatorC920, object_extents_m


class FakeLocator:
    def __init__(self, fixes):
        self.fixes = list(fixes)

    def locate(self, frame):
        return self.fixes.pop(0)


def fix(x, y, area=100, edge=False):
    return {"found": True, "x_cm": x, "y_cm": y, "diam_cm": 3.0, "area_px": area, "n_blobs": 1,
            "touches_zone_edge": edge}


def test_locator_c920_reports_consistent_fixes_and_holds_the_last_one_otherwise():
    est = LocatorC920(FakeLocator([fix(18.2, 0.1), fix(18.0, 0.0, area=500), {"found": False, "n_blobs": 0},
                                   fix(18.4, 0.3)]))
    est.seed(fix(18.0, 0.0))
    assert est.p_seen > 0.5 > est.p_occ                       # from the sim C920 model's quantiles
    a = est(None)
    assert a["ball_cm"] == (18.2, 0.1) and a["ball_vis"] == est.p_seen
    b = est(None)                                             # merged with the arm: held, low p
    assert b["ball_cm"] == (18.2, 0.1) and b["ball_vis"] == est.p_occ
    c = est(None)                                             # nothing: held, low p
    assert c["ball_cm"] == (18.2, 0.1) and c["ball_vis"] == est.p_occ
    assert est(None)["ball_cm"] == (18.4, 0.3)


def test_extents_from_wrist_frames_or_cube_fallback():
    trace = [{"wrist_p": 0.9, "wrist_extents_mm": [30, 31, 40]} for _ in range(5)]
    ext, src = object_extents_m({"trace": trace}, 3.5)
    np.testing.assert_allclose(ext, [0.030, 0.031, 0.040])
    assert src.startswith("wrist_obj")
    ext, src = object_extents_m({"trace": [{"wrist_p": 0.2, "wrist_extents_mm": [1, 1, 1]}] * 5}, 3.5)
    np.testing.assert_allclose(ext, [0.035] * 3)
    assert "cube" in src
