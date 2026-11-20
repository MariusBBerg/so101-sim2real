"""Step 4b: the real VALIDATION set (config.THROW_4B_VALIDATION): precise marks V1-V4 x 3 camera poses + empty frames.
Unlike the gate, we may score any model here and iterate on the result (it is validation, not a test).

Capture (your own terminal; the arm is held at the start pose, same safety sequence as the gate):
    .venv/bin/python -m experiments.throw.vision_validation capture
Score every head in policies/vision_4b/ (prints per-frame errors, the median, and the mean offset per camera pose):
    .venv/bin/python -m experiments.throw.vision_validation
"""

import math
import sys

import cv2
import numpy as np

import config
from experiments.throw import vision_gate
from sim.vision_model import Estimator

SPEC = config.THROW_4B_VALIDATION


def score(head_path):
    estimator = Estimator(head_path)
    rows = []
    for pose, name, mark in vision_gate.shots(SPEC):
        x, y, p = estimator(cv2.imread(str(SPEC["dir"] / f"{pose}_{name}.jpg")), order="bgr")
        rows.append((pose, name, mark, x, y, p))
    errors = [math.hypot(x - m[0], y - m[1]) for _, _, m, x, y, _ in rows if m is not None]
    print(f"\n== {head_path.name}: median {np.median(errors):.2f} cm, max {max(errors):.2f} cm, "
          f"<= 2 cm {sum(e <= 2 for e in errors)}/{len(errors)}; empty judged no bowl "
          f"{sum(p < 0.5 for _, _, m, _, _, p in rows if m is None)}/{len(SPEC['poses'])}")
    for pose, _ in SPEC["poses"]:
        d = np.array([(x - m[0], y - m[1]) for ps, _, m, x, y, _ in rows if ps == pose and m is not None])
        print(f"   {pose}: mean offset dx {d[:, 0].mean():+.2f} dy {d[:, 1].mean():+.2f} cm, "
              f"spread around it {np.median(np.linalg.norm(d - d.mean(0), axis=1)):.2f} cm")
    for pose, name, mark, x, y, p in rows:
        if mark is not None:
            print(f"   {pose} {name} truth {mark} est ({x:.1f}, {y:.1f}) error {math.hypot(x - mark[0], y - mark[1]):.2f}")


def main():
    if sys.argv[1:] == ["capture"]:
        vision_gate.main(SPEC)
        return
    for head in sorted((config.POLICY_DIR / "vision_4b").glob("*.pt")):
        score(head)


if __name__ == "__main__":
    main()
