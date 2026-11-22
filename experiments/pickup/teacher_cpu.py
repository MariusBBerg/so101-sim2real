"""Step 5b teacher on NATIVE MuJoCo (CPU, mj_step), fine or coarse cup: the check before Step 5c. Sim only.

An independent port of the teacher episode of experiments/pickup/teacher_eval.py (which runs the MJX env): the same
episode draws (PickupMJX.sample_episode, made in the parent process), the same approach (sim/pickup_ik.py lookup on
the SEEN ball, 8 cm hover with the jaw open, straight down, close to the pre-grasp opening, 10 settle steps), the same
47-value observation and the same success / knock-away rules as sim/pickup_env_mjx.py, servo v2 on all six joints
(sim/servo_v2.ArmServos) with the torque clip and the command latency, the safety screen's pickup rule on every goal
(sim/pickup_safety.py; a refused goal is held, a gripper-only move tried). The policy runs in numpy.
Differences from the MJX env (stated, not hidden): native MuJoCo with ArmServos' PGS solver (the MJX env uses Newton),
the cup "fine" (the CAD convex pieces + the pickup table proxies / jaw pairs) unless CUP = "coarse", contacts uncapped.

Run from the repo root:  .venv/bin/python -m experiments.pickup.teacher_cpu
Output: printed summary; VIDEOS rollouts to outputs/pickup_teacher_<name>.mp4 (for Neon to watch).
"""

import math
import time
from multiprocessing import Pool

import cv2
import mujoco
import numpy as np

import config

POLICY = "policies/gpu_pickup/run8_final.pkl"
CUP = "fine"
WRIST_VIS = False      # per step: the ball's visibility in each candidate wrist camera (sim/wrist_camera.py)
BALL_OBS = "tracked"   # "frozen": the policy sees the ball only at its typed start (5c step 1b; LAB_NOTES 2026-11-22)
EPISODES = 64
SEED = 900
WORKERS = 8
POLICY_STEPS, SETTLE_STEPS, TIME_INDEX = 150, 10, 31
START = (1381, 1994, 2982, 1261, 2048, 3200)   # P2 (the env's full start); v7_start = (1381, 1168, 2507, 2800, 2048, 3200)
MAX_STEPS = POLICY_STEPS + 80
VIDEO_FPS = 10
VIDEOS = {"near": (12.0, 0.0, 0.5), "mid": (18.0, -20.0, 2.0), "far_sagged": (24.0, 25.0, 4.0)}   # x cm, angle, sag deg


# ---------------------------------------------------------------------------------------------------------------
# Parent: episode draws, the lookup table and the constants the workers need (plain numpy).

def make_job_data(seed=SEED):
    import jax
    import jax.numpy as jnp
    from sim.pickup_env_mjx import PickupMJX
    from sim.pickup_ik import pregrasp_table
    env = PickupMJX(impl="jax")
    draws = jax.device_get(jax.vmap(env.sample_episode, in_axes=(0, None))(
        jax.random.split(jax.random.PRNGKey(seed), EPISODES), 1.0))
    full = np.clip(np.array(START, float), np.asarray(env.low), np.asarray(env.high))
    episodes = []
    for i in range(EPISODES):
        d = {k: np.asarray(getattr(draws, k)[i]) for k in draws._fields}
        d["start"] = d["start"] if int(d["kind"]) == 0 else full          # always the full start
        episodes.append(d)
    const = {"low": np.asarray(env.low), "high": np.asarray(env.high), "max_delta": np.asarray(env.max_delta),
             "torque_max": env.torque_max, "rest": np.asarray(env.rest), "axis": np.asarray(env.axis),
             "rot": np.asarray(env.to_ruler_rot), "table": pregrasp_table(), "full": full}
    return episodes, const


# ---------------------------------------------------------------------------------------------------------------
# Worker: one episode on native MuJoCo.

_W = {}


def _init(const, policy_path, cup):
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_expert import PolicyMLP
    env = PickupCPU(const, cup)
    env.frozen_ball = BALL_OBS == "frozen"
    _W.update(env=env, const=const, policy=PolicyMLP(policy_path))
    if WRIST_VIS:
        from sim.wrist_camera import hide_housing
        hide_housing(env.model)             # render groups only: physics unchanged
        renderer = mujoco.Renderer(env.model, 240, 320)
        renderer.enable_segmentation_rendering()
        _W.update(wrist_renderer=renderer, wrist_data=mujoco.MjData(env.model))


def run_episode(args):
    """One teacher episode: the lookup approach (8 cm hover, jaw open, straight down, close, settle), then the RL
    policy. The physics is sim/pickup_cpu.PickupCPU (moved there verbatim, 2026-11-22)."""
    from sim.pickup_ik import lookup
    from sim.throw_model import BALL_RADIUS
    e, seed, video = args
    W, c = _W, _W["const"]
    env = W["env"]
    env.reset(e, seed)
    m = env.model
    target, hover = lookup(c["table"], env.seen0)
    target, hover = np.clip(target, c["low"], c["high"]), np.clip(hover, c["low"], c["high"])
    hover[5] = 3200.0
    stages = [hover, np.r_[target[:5], 3200.0], target]
    stage, settle, handoff, approaching = 0, 0, None, True
    frames, outcome, vis_log = [], "timeout", []
    renderer = None
    if video:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 0.55, 140, -15

    for t in range(MAX_STEPS):
        if approaching:
            diff = stages[stage] - env.goal
            if np.max(np.abs(diff)) < 1 and stage < 2:
                stage += 1
                diff = stages[stage] - env.goal
            at_target = stage == 2 and np.max(np.abs(diff)) < 1
            if at_target:
                settle += 1
                action = np.zeros(6)
                if settle > SETTLE_STEPS:
                    approaching, handoff = False, t
            else:
                action = diff / max(np.max(np.abs(diff) / c["max_delta"]), 1.0) / c["max_delta"]
        if not approaching:
            action = W["policy"](env.observe((t - handoff) / POLICY_STEPS))
        result = env.step(action)
        d = env.data
        if WRIST_VIS:                       # a separate MjData: the physics state is not touched
            from sim.wrist_camera import CANDIDATES, ball_visibility, set_wrist_camera
            view = W["wrist_data"]
            view.qpos[:] = d.qpos
            row = {"approach": approaching, "ball_z": float(d.xpos[env.ball][2])}
            for name, params in CANDIDATES.items():
                set_wrist_camera(m, params)
                mujoco.mj_kinematics(m, view)
                mujoco.mj_camlight(m, view)
                row[name] = ball_visibility(m, view, W["wrist_renderer"], env.ball_geom, BALL_RADIUS)
            vis_log.append(row)
        if renderer is not None:            # the camera follows the gripper (half-way to the ball's start, low)
            g = d.xpos[env.cup]
            cam.lookat[:] = [(g[0] + env.ball0[0]) / 2, (g[1] + env.ball0[1]) / 2, max(0.04, g[2] * 0.6)]
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
        if result == "success":
            outcome = "success"
            break
        if result == "knocked_away":
            outcome = "knocked_away" + ("_in_approach" if approaching else "")
            break
        if handoff is not None and t - handoff >= POLICY_STEPS:
            break
    ruler = env.to_ruler(env.ball0) - env.axis
    return {"outcome": outcome, "x_cm": (ruler[0] + env.axis[0] - config.THROW_F3_EDGE_X) * 100,
            "angle_deg": math.degrees(math.atan2(ruler[1], ruler[0])), "sag_deg": math.degrees(env.lift),
            "arrived": handoff is not None, "steps": t + 1, "frames": frames, "vis": vis_log}


def main():
    started = time.time()
    episodes, const = make_job_data()
    print(f"draws + lookup table: {time.time() - started:.0f} s; {EPISODES} episodes, cup {CUP}, policy {POLICY}", flush=True)
    jobs = [(e, SEED + i, False) for i, e in enumerate(episodes)]
    with Pool(WORKERS, initializer=_init, initargs=(const, POLICY, CUP)) as pool:
        rows = pool.map(run_episode, jobs)
        print(f"episodes done: {time.time() - started:.0f} s", flush=True)
        # Videos: chosen ball places and sags, nominal otherwise.
        vjobs = []
        for name, (x_cm, angle, sag) in VIDEOS.items():
            e = dict(episodes[0])
            r = x_cm / 100 + config.THROW_F3_EDGE_X - const["axis"][0]
            ruler_xy = const["axis"] + r * np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
            e.update(ball_xy=(ruler_xy - const["axis"]) @ const["rot"] + const["axis"], lift_offset=np.radians(sag),
                     ball_bias=np.zeros(2), jaw_friction=1.0, ball_slide=0.6, torque_scale=1.0, acceleration=1.0,
                     joint_friction=np.ones(6), start=const["full"])
            vjobs.append((e, 7, True))
        for name, row in zip(VIDEOS, pool.map(run_episode, vjobs)):
            path = config.ROOT / "outputs" / f"pickup_teacher_{name}{'' if BALL_OBS == 'tracked' else '_' + BALL_OBS}.mp4"
            # 10 fps playback = 1/3 speed: a 1-fps video reader (Neon) sees every ~3rd control step.
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (640, 480))
            for frame in row["frames"]:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            print(f"video {path.name}: {row['outcome']} after {row['steps']} steps ({len(row['frames'])} frames)", flush=True)
    names = np.array([r["outcome"] for r in rows])
    ok = names == "success"
    x, ang, sag = (np.array([r[k] for r in rows]) for k in ("x_cm", "angle_deg", "sag_deg"))
    print(f"\nTEACHER, native MuJoCo, cup {CUP}, ball obs {BALL_OBS}: success {ok.sum()}/{len(ok)} ({ok.mean():.0%}); "
          f"outcomes { {n: int((names == n).sum()) for n in set(names)} }; reached the pre-grasp "
          f"{sum(r['arrived'] for r in rows)}/{len(rows)}")
    for label, v, bins in (("ball cm", x, ((10, 15), (15, 20), (20, 25))), ("angle deg", ang, ((-35, -12), (-12, 12), (12, 35))),
                           ("sag deg", sag, ((-1, 1.5), (1.5, 3), (3, 4.6)))):
        print("  " + "  ".join(f"{label} {lo}..{hi}: {ok[(v >= lo) & (v < hi)].sum()}/{((v >= lo) & (v < hi)).sum()}"
                               for lo, hi in bins))
    if WRIST_VIS:
        wrist_visibility_summary(rows, ok)
    print(f"total {time.time() - started:.0f} s")


def wrist_visibility_summary(rows, ok):
    """Per candidate camera and phase: the ball's shown fraction (visible x in-frame) and how often it is lost
    (< 25 % shown). Phases: approach (lookup, hover, descent, settle); grasp (policy, ball centre < 1 cm above its
    resting height: pinch on the table); lifted (policy, ball higher). Longest lost run: policy steps only."""
    from sim.throw_model import BALL_RADIUS
    from sim.wrist_camera import CANDIDATES
    for subset, label in ((ok, "successes"), (np.ones_like(ok), "all episodes")):
        print(f"\nWrist-camera ball visibility, {label} ({subset.sum()}):")
        for cam in CANDIDATES:
            line, runs = [], []
            for phase in ("approach", "grasp", "lifted"):
                shown = []
                for r, keep in zip(rows, subset):
                    if not keep:
                        continue
                    for s in r["vis"]:
                        p = "approach" if s["approach"] else ("grasp" if s["ball_z"] < BALL_RADIUS + 0.01 else "lifted")
                        if p == phase:
                            shown.append(s[cam][0] * s[cam][1])
                shown = np.array(shown)
                if len(shown):
                    line.append(f"{phase}: median {np.median(shown):.2f}, lost {np.mean(shown < 0.25):.0%} (n {len(shown)})")
            for r, keep in zip(rows, subset):
                if not keep:
                    continue
                run, longest = 0, 0
                for s in r["vis"]:
                    if s["approach"]:
                        continue
                    run = run + 1 if s[cam][0] * s[cam][1] < 0.25 else 0
                    longest = max(longest, run)
                runs.append(longest)
            print(f"  {cam}: " + "; ".join(line) + f"; longest lost run in the policy phase: median "
                  f"{np.median(runs):.0f}, 90th percentile {np.percentile(runs, 90):.0f}, max {np.max(runs)} steps")


if __name__ == "__main__":
    main()
