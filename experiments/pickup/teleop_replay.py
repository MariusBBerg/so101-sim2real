"""Step 5a.9 (plans/step5_pickup.md): replay real teleop pickups in the pickup sim. Sim only; reads logs, no hardware.

For each logged teleop pickup (data/throw_teleop/<name>.json: the follower's goal stream at ~30 Hz, as sent to the real
arm) the goals drive servo v2 (P 32, 1 ms, no torque clip: teleop ran at the default torque limit) in the pickup model
(sim/pickup_model.py, coarse or fine cup), with the ball placed at the start position the user measured. Reports when the
ball enters the cup (sim/pickup_env_mjx's in-cup rule, tilt gate included), its height and the cup's tilt over time, and
how closely the simulated joints track the real follower (a check that the replay itself is faithful).
A smoke test of the scoop physics, not a validation: an open-loop scoop is sensitive to the ball's start to the mm.

Run from the repo root:  .venv/bin/python -m experiments.pickup.teleop_replay
"""

import json
import math

import mujoco
import numpy as np

import config
from sim.pickup_env_mjx import IN_CUP_ABOVE_M, IN_CUP_BELOW_M, IN_CUP_MAX_TILT_DEG, IN_CUP_RADIAL_M
from sim.pickup_model import ball_rest_in_cup, build_pickup_model
from sim.servo_v2 import ArmServos
from sim.throw_cup import CUP_BODY
from sim.throw_model import BALL_RADIUS, counts_to_angles
from sim.vision_scene import cm_to_world

# The user's measured ball starts (cm from the base edge, y + = the robot's left), 2026-11-21.
SAMPLES = {"20261121_173839": (29.0, 0.0), "20261121_174102": (14.5, 0.0), "20261121_174208": (14.0, 7.0)}


def replay(name, ball_cm, cup_collision="coarse"):
    log = json.loads((config.DATA_DIR / "throw_teleop" / f"{name}.json").read_text())
    t = np.asarray(log["t"]) - log["t"][0]
    goals = [{int(k): v for k, v in g.items()} for g in log["goal"]]
    follower = [{int(k): v for k, v in f.items()} for f in log["follower"]]
    model = build_pickup_model(cup_collision=cup_collision)
    servos = ArmServos(model, range(6), 32)
    data = mujoco.MjData(model)
    cup, ball_body = model.body(CUP_BODY).id, model.body("ball").id
    ball_q = model.jnt_qposadr[model.joint("ball").id]
    rest = ball_rest_in_cup()
    q0 = counts_to_angles(follower[0], calibrated=True)
    data.qpos[:6] = q0
    data.qpos[ball_q:ball_q + 3] = [*cm_to_world(*ball_cm), BALL_RADIUS + 5e-4]
    data.qpos[ball_q + 3:ball_q + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    servos.reset(q0)
    rows, track = [], []
    k = 0
    for tick in range(int(t[-1] * 1000)):
        now = tick / 1000
        while k + 1 < len(t) and t[k + 1] <= now:
            k += 1
            sim_counts = data.qpos[:6]
            track.append(np.degrees(np.abs(sim_counts - counts_to_angles(follower[k], calibrated=True))))
        servos.update_pose(model, data)
        data.ctrl[servos.actuators] = servos.torque(counts_to_angles(goals[k], calibrated=True), data.qpos[:6],
                                                    data.qvel[:6])
        mujoco.mj_step(model, data)
        if tick % 100 == 0:
            rot = data.xmat[cup].reshape(3, 3)
            rel = rot.T @ (data.xpos[ball_body] - data.xpos[cup]) - rest
            tilt = math.degrees(math.acos(np.clip(rot[2, 2], -1, 1)))
            in_cup = (math.hypot(rel[0], rel[1]) < IN_CUP_RADIAL_M and -IN_CUP_BELOW_M < rel[2] < IN_CUP_ABOVE_M
                      and tilt < IN_CUP_MAX_TILT_DEG)
            rows.append({"t": now, "in_cup": in_cup, "height_cm": (data.xpos[ball_body][2] - BALL_RADIUS) * 100,
                         "tilt_deg": tilt, "gripper": goals[k][6], "cup_z_cm": data.xpos[cup][2] * 100})
    track = np.array(track)
    return rows, {"median_deg": np.median(track, axis=0).round(1).tolist(), "p95_deg": np.percentile(track, 95, axis=0).round(1).tolist()}


def main():
    for name, ball_cm in SAMPLES.items():
        for cup_collision in ("coarse", "fine"):
            rows, track = replay(name, ball_cm, cup_collision)
            entered = next((r for r in rows if r["in_cup"]), None)
            end = rows[-1]
            first = "never" if entered is None else f"t={entered['t']:.1f} s (tilt {entered['tilt_deg']:.0f} deg)"
            print(f"{name} ball {ball_cm} cm, {cup_collision} cup: first in cup {first}; end: in cup {end['in_cup']}, "
                  f"ball {end['height_cm']:.1f} cm up, tilt {end['tilt_deg']:.0f} deg, gripper {end['gripper']}; "
                  f"joint tracking sim vs real follower, median deg {track['median_deg']}", flush=True)

if __name__ == "__main__":
    main()
