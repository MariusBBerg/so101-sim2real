"""Step 4b, step 4: SCORE the torque-off vision gate (rule pre-registered in config.THROW_4B_GATE and LAB_NOTES).

The frozen head (sha256 checked) on every gate frame; nothing is tuned here. Writes data/throw_4b_gate/score.json
(once; refuses to overwrite) and prints the verdict.
Run: .venv/bin/python -m experiments.throw.vision_gate_score
"""

import json
import math

import cv2
import numpy as np

import config
from experiments.throw.vision_gate import GATE, HEAD, check_frozen, shots
from sim.throw_bowl import aim
from sim.vision_model import Estimator

BAND = (29.75, 37.25)      # the aim table's reach (sim/throw_bowl.policy_target_cm refuses outside)


def refused(x, y, p):
    return p < 0.5 or not BAND[0] <= aim(x, y)["line_cm"] <= BAND[1]


def interim_p1():
    """Amendment 2026-11-21 (LAB_NOTES, before any gate frame): P1 is scored alone first. FAIL is settled if P1 already
    makes a pass impossible: an in-band frame > 2.5 cm, >= 3 in-band frames > 2.0 cm, or G7 not refused. Nothing is
    written (score.json is only written by the full score)."""
    p1 = [s for s in shots() if s[0] == "P1"]
    missing = [n for _, n, _ in p1 if not (GATE["dir"] / f"P1_{n}.jpg").exists()]
    if missing:
        raise SystemExit(f"Missing P1 frames: {missing}")
    estimator = Estimator(HEAD)
    band, g7 = [], None
    for pose, name, mark in p1:
        x, y, p = estimator(cv2.imread(str(GATE["dir"] / f"{pose}_{name}.jpg")), order="bgr")
        e = None if mark is None else (math.inf if p < 0.5 else math.hypot(x - mark[0], y - mark[1]))
        print(f"P1 {name:5s} truth {str(mark):14s} estimate ({x:5.1f}, {y:5.1f}) p {p:.2f} "
              + (f"error {e:.2f} cm" if e is not None else "") + (" REFUSED" if refused(x, y, p) else ""))
        if name in ("G1", "G2", "G3", "G4", "G5", "G6"):
            band.append(e)
        if name == "G7":
            g7 = refused(x, y, p)
    band = np.array(band)
    settled = bool((band > 2.5).any() or (band > 2.0).sum() >= 3 or not g7)
    print(f"P1: in-band median {np.median(band):.2f} cm, max {band.max():.2f} cm, > 2 cm: {int((band > 2).sum())}/6, "
          f"G7 refused: {g7}.  " + ("FAIL SETTLED (stop rule)." if settled else "Not settled: take P2-P4."))


def main():
    import sys
    check_frozen()
    if sys.argv[1:] == ["p1"]:
        interim_p1()
        return
    missing = [f"{p}_{n}" for p, n, _ in shots() if not (GATE["dir"] / f"{p}_{n}.jpg").exists()]
    if missing:
        raise SystemExit(f"Missing gate frames: {missing}")
    estimator = Estimator(HEAD)
    rows = []
    for pose, name, mark in shots():
        x, y, p = estimator(cv2.imread(str(GATE["dir"] / f"{pose}_{name}.jpg")), order="bgr")
        row = {"pose": pose, "mark": name, "truth_cm": mark, "estimate_cm": [x, y], "p_visible": p,
               "refused": refused(x, y, p)}
        if mark is not None:
            row["error_cm"] = math.inf if p < 0.5 else math.hypot(x - mark[0], y - mark[1])
        rows.append(row)
        print(f"{pose} {name:5s} truth {str(mark):14s} estimate ({x:5.1f}, {y:5.1f}) p {p:.2f} "
              + (f"error {row['error_cm']:.2f} cm" if mark is not None else "") + (" REFUSED" if row["refused"] else ""))
    band = np.array([r["error_cm"] for r in rows if r["mark"] in ("G1", "G2", "G3", "G4", "G5", "G6")])
    g7 = [r["refused"] for r in rows if r["mark"] == "G7"]
    verdict = {"band_frames": len(band), "band_median_cm": float(np.median(band)), "band_max_cm": float(band.max()),
               "g7_refused": f"{sum(g7)}/{len(g7)}",
               "g8_refused": f"{sum(r['refused'] for r in rows if r['mark'] == 'G8')}/4",
               "empty_judged_no_bowl": f"{sum(r['p_visible'] < 0.5 for r in rows if r['mark'] == 'empty')}/4"}
    verdict["band_within_2cm"] = f"{int((band <= 2.0).sum())}/{len(band)}"
    # Rule revised 2026-11-21, before any gate frame (config.THROW_4B_GATE).
    verdict["PASS"] = bool(verdict["band_median_cm"] <= 1.0 and (band <= 2.0).sum() >= 22
                           and verdict["band_max_cm"] <= 2.5 and all(g7))
    for pose, _ in GATE["poses"]:
        e = [r["error_cm"] for r in rows if r["pose"] == pose and r["mark"] in ("G1", "G2", "G3", "G4", "G5", "G6")]
        verdict[f"{pose}_median_cm"] = float(np.median(e))
    print(json.dumps(verdict, indent=1))
    with open(GATE["dir"] / "score.json", "x") as f:
        json.dump({"verdict": verdict, "rows": rows, "head_sha256": GATE["head_sha256"]}, f, indent=1, default=str)


if __name__ == "__main__":
    main()
