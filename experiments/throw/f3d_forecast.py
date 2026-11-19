"""Throw F3d, step 1: freeze throw D (the best catapult throw of f3d_design.py) and its forecast.

Run from the repo root:  .venv/bin/python -m experiments.throw.f3d_forecast
Input: outputs/throw_f3d_design.json. Output: data/throw_f3d/forecast.json (refuses to
overwrite). Record the printed sha256 in LAB_NOTES and config.THROW_F3_FORECASTS before the session.
The file has the same keys as the F3-F3c forecasts (the real script reads them), plus
throw.mode = "catapult" and throw.place_depth_m. The gripper is at OPEN_GOAL_COUNT throughout.
"""

import dataclasses
import hashlib
import json

import numpy as np

import config
import sim.throw_sim as throw_sim
from experiments.throw.f3_plan import to_ruler
from sim.servo_model_v2 import FITTED
from sim.throw_model import BALL_FRICTION, BALL_MASS, BALL_RADIUS, DRAG_CD, GRIPPER_OFFSET_DEG
from sim.throw_sim import ThrowSim

DESIGN = config.ROOT / "outputs" / "throw_f3d_design.json"
PATH = config.ROOT / "data" / "throw_f3d" / "forecast.json"


def main():
    if PATH.exists():
        raise SystemExit(f"{PATH} exists: a frozen forecast is never overwritten.")
    best = json.loads(DESIGN.read_text())[0]
    c = best["candidate"]
    start = {int(k): v for k, v in c["start"].items()}
    goal = {int(k): v for k, v in c["goal"].items()}
    r = ThrowSim(calibrated=True).run_catapult(start, goal, c["depth"])
    v, p = r["release_velocity"], r["release_position"]
    open_count = throw_sim.OPEN_GOAL_COUNT
    out = {
        "throw": {"start": start, "goal": goal, "t_open": None, "roll_deg": c["roll"],
                  "mode": "catapult", "place_depth_m": c["depth"]},
        "sequence": {"grip_open_count": open_count, "squeeze_count": open_count,
                     "open_goal_count": open_count, "settle_s": throw_sim.CATAPULT_SETTLE_S,
                     "p_gain": throw_sim.P_GAIN},
        "sim": {"v2": dataclasses.asdict(FITTED), "ball_mass": BALL_MASS, "ball_radius": BALL_RADIUS,
                "ball_friction": BALL_FRICTION, "drag_cd": DRAG_CD, "gripper_offset_deg": GRIPPER_OFFSET_DEG},
        "mapping": "calibrated (sim/kinematic_mapping.py; gripper: sim/throw_model.py)",
        "straight_pan_count": config.THROW_STRAIGHT_PAN_COUNT,
        "forecast": {"landing_m": r["landing"].tolist(), "ruler_landing_m": to_ruler(r["landing"]).tolist(),
                     "release_t_s": r["release_t"], "release_position_m": p.tolist(),
                     "release_velocity_m_s": v.tolist(),
                     "release_angle_deg": float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))),
                     "landing_t_s": r["landing_t"], "lowest_gripper_m": r["lowest_gripper_m"],
                     "touched": r["touched"], "min_mount_distance_m": r["min_mount_distance_m"],
                     "rest_in_gripper_m": r["rest_in_gripper_m"].tolist()},
        "perturbation_shifts_m": best["shifts_m"],
        "worst_perturbation_m": best["worst_m"],
        "session_screen": best["screen"],
    }
    PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1)
    with open(PATH, "x") as f:
        f.write(text)
    f = out["forecast"]
    x, y = f["ruler_landing_m"]
    print(f"Throw D: lands at x {(x - config.THROW_F3_EDGE_X) * 100:.1f}, y {y * 100:+.1f} cm (ruler frame, "
          f"from the base edge); leaves at {f['release_t_s']:.3f} s, {np.linalg.norm(v):.2f} m/s, "
          f"{f['release_angle_deg']:+.0f} deg; worst perturbation {out['worst_perturbation_m'] * 100:.1f} cm")
    print(f"Wrote {PATH}\nsha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
