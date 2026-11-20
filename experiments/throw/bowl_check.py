"""Step 4 feasibility (sim only): can v7a seed 2, unchanged, throw INTO a raised bowl?

Same pattern as experiments/gpu/eval_throw_v5.py: CPU env, fine cup, v7 start (wrist 2800), zone
mount rule; a few numbers per episode.
Bowl: square opening 2A = 11.5 cm (inner), rim H = 6.7 cm, rice inside (assumed: no bounce-out).
At the table contact we read the ball's position and velocity and trace its parabola back up to
z = H (drag ~1 %, ignored over the last few cm). A throw enters a bowl centred at c if:
  - near rim: the straight descent line keeps >= BALL_RADIUS from the near rim edge (c - A, H);
  - far wall: the crossing p <= c + A - BALL_RADIUS (a far-rim hit counts as a miss: conservative);
  - lateral: |y| <= A - BALL_RADIUS.
Arm: the env already fails a throw whose gripper comes within MIN_CLEARANCE_M of the flour tray's 6 cm
rim over 14.5-42 cm; the bowl's rim is 0.7 cm higher (not re-checked here).

Run: .venv/bin/python -m experiments.throw.bowl_check   -> outputs/bowl_check.json
"""

import json
import math
import multiprocessing as mp
import warnings
from pathlib import Path

import numpy as np

import config
from sim.throw_model import BALL_RADIUS

warnings.filterwarnings("ignore", message=".*coplanar face.*")
H = config.THROW_BOWL_RIM_M
A = config.THROW_BOWL_INNER_M / 2
EDGE = config.THROW_F3_EDGE_X
TARGETS_CM = list(range(27, 40))
NOISY_EPISODES = 30
POLICY = config.GPU_THROW_V7A_POLICY_DIR / "seed2.npz"
WORKERS = 4
G = 9.81


def _run(jobs, ball_noise=None):
    from experiments.gpu.numpy_policy import NumpyPolicy
    from sim.throw_env import ThrowEnv, v7_start
    from sim.throw_frame import to_ruler
    policy = NumpyPolicy(str(POLICY))
    envs, rows = {}, []
    for kind, seed, target in jobs:
        if kind not in envs:
            noise = (ball_noise or config.THROW_RL_BALL_NOISE) if kind == "gate" else None
            envs[kind] = ThrowEnv(seat="cup", randomize=(kind != "nominal"), cup_collision="fine",
                                  start=v7_start(), ball_noise=noise, mount_rule=config.THROW_RL_MOUNT_RULE_V6)
        env = envs[kind]
        # Keep the ball state from BEFORE each physics tick (one tick back only, constant memory):
        # the env ends an episode after the tick that first touches the table, so the state after it
        # already holds part of the contact impulse (review 2026-11-20: ~0.12 cm, 1.7 deg).
        sim, d = env.sim, env.data
        before = {}
        if not hasattr(sim, "_unwrapped_step"):
            sim._unwrapped_step = sim._step

            def step(*args, sim=sim, d=d, before=before):
                before["pos"] = d.xpos[sim.ball_body].copy()
                before["vel"] = d.qvel[sim.ball_v:sim.ball_v + 3].copy()
                sim._unwrapped_step(*args)
            sim._step = step
            sim._before = before
        before = sim._before
        obs, _ = env.reset(seed=seed, options={"target_x": target / 100 + EDGE})
        done, steps = False, 0
        while not done:
            obs, _, terminated, truncated, info = env.step(np.append(np.clip(policy.mean(obs), -1, 1), 0.0))
            done = terminated or truncated
            steps += 1
        row = {"kind": kind, "seed": seed, "target_cm": target, "outcome": info["outcome"], "steps": steps}
        if info["outcome"] == "landed":
            pos, v = before["pos"], before["vel"]   # one tick before the first table contact
            vx = float((env.to_ruler_rot @ v[:2])[0])
            vz = float(v[2])
            # Back in time from the contact (height pos z) to z = H on the way down.
            # t = time before contact (s, > 0): solves z0 - vz t - g t^2 / 2 = H, the latest crossing
            # (descending branch). vz < 0 at a landing.
            dz = H - float(pos[2])
            t = (-vz - math.sqrt(vz * vz - 2 * G * dz)) / G
            land = to_ruler(pos[:2])
            p = (land[0] - EDGE - vx * t) * 100
            vz_rim = vz + G * t                                   # vertical speed at the rim plane (< 0)
            row.update(landing_cm=float((land[0] - EDGE) * 100), p_cm=float(p), y_cm=float(land[1] * 100),
                       entry_deg=float(math.degrees(math.atan2(-vz_rim, vx))))
        rows.append(row)
    return rows


def enters(row, c_cm, shift_cm=0.0):
    """Does this throw enter a bowl centred at c_cm (x from the base edge)? shift_cm moves the throw
    (models a real long/short bias)."""
    if "p_cm" not in row:
        return False
    a, r = A * 100, BALL_RADIUS * 100
    p = row["p_cm"] + shift_cm
    theta = math.radians(row["entry_deg"])
    if abs(row["y_cm"]) > a - r or p > c_cm + a - r:
        return False
    return (p - (c_cm - a)) * math.sin(theta) >= r      # descent line's distance to the near rim edge


def main():
    jobs = [("nominal", 0, t) for t in TARGETS_CM]
    for kind, base in (("rand", 70_000), ("gate", 80_000)):
        jobs += [(kind, base + 100 * t + i, t) for t in TARGETS_CM for i in range(NOISY_EPISODES)]
    with mp.Pool(WORKERS) as pool:
        rows = [r for part in pool.map(_run, [jobs[i::WORKERS] for i in range(WORKERS)]) for r in part]
    out = Path(__file__).resolve().parents[2] / "outputs" / "bowl_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows))
    print("written", out)


if __name__ == "__main__":
    main()
