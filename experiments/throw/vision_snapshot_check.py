"""Step 4b: the trained head on the 8 framing snapshots (VALIDATION, user's OK 2026-11-20; not the gate).

Truth is rough: the bowl was placed by eye-and-ruler (+-1-2 cm), and the four side snapshots were placed on swapped
sides (the user: "all left/right reversed"), so their true y is the negative of the printed one. out_far_45 is cut
by the frame edge. Results here may steer choices, so they are validation, not a test.
Run: .venv/bin/python -m experiments.throw.vision_snapshot_check
"""

import math

import cv2

import config
from sim.vision_model import Estimator

RUN = config.THROW_4B_SNAPSHOT_DIR / "20261120_215441"
TRUTH = {"empty": None, "mid_33_0": (33.0, 0.0), "near_left": (24.0, -18.5), "near_right": (24.0, 18.5),
         "far_left": (30.0, -22.5), "far_right": (30.0, 22.5), "out_near_22": (22.0, 0.0), "out_far_45": (45.0, 0.0)}


def main():
    estimator = Estimator(config.POLICY_DIR / "vision_4b" / "head.pt")
    print(f"{'frame':12s} {'truth (cm)':>14s} {'estimate (cm)':>16s} {'p_visible':>9s} {'error cm':>8s}")
    for name, truth in TRUTH.items():
        x, y, p = estimator(cv2.imread(str(RUN / f"{name}.jpg")), order="bgr")
        err = "" if truth is None else f"{math.hypot(x - truth[0], y - truth[1]):8.1f}"
        print(f"{name:12s} {str(truth):>14s} {f'({x:.1f}, {y:.1f})':>16s} {p:9.2f} {err}")


if __name__ == "__main__":
    main()
