"""Throw F3c, step 1: freeze throw C (the best of f3c_design.py) and the sim's forecast for it.
Same as f3b_forecast.py, with the calibrated mapping, and the landing also in the ruler frame.

Run from the repo root:  .venv/bin/python -m experiments.throw.f3c_forecast
Input: outputs/throw_f3c_design.json (from f3c_design.py). Output: data/throw_f3c/forecast.json
(refuses to overwrite). Record the printed sha256 in LAB_NOTES before the real session.
"""

import dataclasses
import hashlib
import json

import numpy as np

import config
import sim.throw_sim as throw_sim
from sim.servo_model_v2 import FITTED
from sim.throw_model import BALL_FRICTION, BALL_MASS, BALL_RADIUS, DRAG_CD, GRIPPER_OFFSET_DEG
from sim.throw_sim import ThrowSim
from experiments.throw.f3_plan import to_ruler

DESIGN = config.ROOT / "outputs" / "throw_f3c_design.json"
PATH = config.ROOT / "data" / "throw_f3c" / "forecast.json"


def main():
    if PATH.exists():
        raise SystemExit(f"{PATH} exists: a frozen forecast is never overwritten.")
    best = json.loads(DESIGN.read_text())[0]
    c = best["candidate"]
    throw = {"start": {int(k): v for k, v in c["start"].items()},
             "goal": {int(k): v for k, v in c["goal"].items()},
             "t_open": c["t_open"], "roll_deg": c["roll"]}
    r = ThrowSim(calibrated=True).run(throw["start"], throw["goal"], throw["t_open"])
    v, p = r["release_velocity"], r["release_position"]
    out = {
        "throw": throw,
        "sequence": {"grip_open_count": throw_sim.GRIP_OPEN_COUNT, "squeeze_count": throw_sim.SQUEEZE_COUNT,
                     "open_goal_count": throw_sim.OPEN_GOAL_COUNT, "settle_s": throw_sim.SETTLE_S,
                     "pin_s": throw_sim.PIN_S, "p_gain": throw_sim.P_GAIN},
        "sim": {"v2": dataclasses.asdict(FITTED), "ball_mass": BALL_MASS, "ball_radius": BALL_RADIUS,
                "ball_friction": BALL_FRICTION, "drag_cd": DRAG_CD, "gripper_offset_deg": GRIPPER_OFFSET_DEG},
        "forecast": {"landing_m": r["landing"].tolist(), "release_t_s": r["release_t"],
                     "release_position_m": p.tolist(), "release_velocity_m_s": v.tolist(),
                     "release_angle_deg": float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))),
                     "landing_t_s": r["landing_t"], "lowest_gripper_m": r["lowest_gripper_m"],
                     "touched": r["touched"], "min_mount_distance_m": r["min_mount_distance_m"],
                     "ruler_landing_m": to_ruler(r["landing"]).tolist()},
        "mapping": "calibrated (sim/kinematic_mapping.py; gripper: sim/throw_model.py)",
        "straight_pan_count": config.THROW_STRAIGHT_PAN_COUNT,
        "perturbation_shifts_m": best["shifts_m"],
        "worst_perturbation_m": best["worst_m"],
        "session_screen": best["screen"],
    }
    PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1)
    with open(PATH, "x") as f:
        f.write(text)
    f = out["forecast"]
    print(f"Throw C: lands (ruler frame, sim origin; minus 6.5 cm = from the base edge) at {np.round(np.array(f['ruler_landing_m']) * 100, 1)} cm, leaves the jaws at "
          f"{f['release_t_s']:.3f} s, {np.linalg.norm(v):.2f} m/s at {f['release_angle_deg']:+.0f} deg, "
          f"worst perturbation {out['worst_perturbation_m'] * 100:.1f} cm")
    print(f"Wrote {PATH}\nsha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
