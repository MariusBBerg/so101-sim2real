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
import pickle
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

def make_job_data():
    import jax
    import jax.numpy as jnp
    from sim.pickup_env_mjx import PickupMJX
    from sim.pickup_ik import pregrasp_table
    env = PickupMJX(impl="jax")
    draws = jax.device_get(jax.vmap(env.sample_episode, in_axes=(0, None))(
        jax.random.split(jax.random.PRNGKey(SEED), EPISODES), 1.0))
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
    from sim.pickup_model import pickup_spec, set_pickup_contacts, widen_to_calibration
    from sim.servo_v2 import ArmServos
    from sim.throw_cup import CUP_BODY
    model = widen_to_calibration(set_pickup_contacts(pickup_spec(0.001, cup_collision=cup).compile()))
    servos = ArmServos(model, range(6), 32)                       # sets the PGS solver, as the CPU reference envs
    model.geom_friction[model.geom("table").id] = [0.05, 0.0001, 1e-6]   # as the MJX env: the ball's row wins
    grip = {model.body(n).id for n in ("gripper", "moving_jaw_so101_v1", "camera_mount", CUP_BODY)}
    params = pickle.load(open(policy_path, "rb"))["params"]
    _W.update(model=model, base_friction=model.geom_friction.copy(), servos=servos, const=const,
              jaw_geoms=[g for g in range(model.ngeom) if model.geom_bodyid[g] in grip],
              layers=[(np.asarray(l["w"], float), np.asarray(l["b"], float)) for l in params["pi"]],
              cup=model.body(CUP_BODY).id, ball=model.body("ball").id, tip=model.geom("moving_jaw_sph_tip1").id,
              ball_q=model.jnt_qposadr[model.joint("ball").id], ball_v=model.jnt_dofadr[model.joint("ball").id],
              ball_geom=model.geom("ball").id)
    if WRIST_VIS:
        from sim.wrist_camera import hide_housing
        hide_housing(model)                 # render groups only: physics unchanged
        renderer = mujoco.Renderer(model, 240, 320)
        renderer.enable_segmentation_rendering()
        _W.update(wrist_renderer=renderer, wrist_data=mujoco.MjData(model))


def _policy(obs):
    x = obs
    for w, b in _W["layers"][:-1]:
        x = np.tanh(x @ w + b)
    w, b = _W["layers"][-1]
    return np.clip(x @ w + b, -1, 1)


def _q(counts, lift_offset):
    from sim.throw_model import counts_to_angles
    q = counts_to_angles({m + 1: float(c) for m, c in enumerate(counts)}, calibrated=True)
    q[1] += lift_offset
    return q


def _unsafe(goal):
    from sim.pickup_safety import screen_pose
    problems, _ = screen_pose({m + 1: int(round(c)) for m, c in enumerate(goal)}, "pickup")
    return bool(problems)


def _lookup(ball_xy):
    t, c = _W["const"]["table"], _W["const"]
    rel = ball_xy - t["axis"]
    r, theta = np.linalg.norm(rel), math.atan2(rel[1], rel[0])
    i = int(np.argmin(np.abs(t["ball_r"] - r) + 0.5 * np.abs(t["side"])))
    turn = math.atan2(math.sin(theta - t["ball_heading"][i]), math.cos(theta - t["ball_heading"][i]))
    pan = round(turn / t["rad_per_count"])
    return t["poses"][i] + np.r_[pan, 0, 0, 0, 0, 0], t["hovers"][i] + np.r_[pan, 0, 0, 0, 0, 0]


def run_episode(args):
    from sim.pickup_env_mjx import (BALL_NOISE_M, BALL_VEL_NOISE, IN_CUP_ABOVE_M, IN_CUP_BELOW_M, IN_CUP_MAX_TILT_DEG,
                                    IN_CUP_RADIAL_M, KNOCKED_AWAY_M, NEAR_MIN_HEIGHT_M, NEAR_SEAT_M, OBS_NOISE_COUNTS,
                                    SUCCESS_GRIPPER_MIN, SUCCESS_HEIGHT_M, SUCCESS_STEPS, SUCCESS_TILT_DEG)
    from sim.arm import COUNTS_TO_RAD
    from sim.throw_model import BALL_RADIUS
    e, seed, video = args
    W, c = _W, _W["const"]
    m, servos = W["model"], W["servos"]
    rng = np.random.default_rng(seed)
    m.geom_friction[:] = W["base_friction"]
    m.geom_friction[W["jaw_geoms"], 0] *= float(e["jaw_friction"])
    m.geom_friction[W["ball_geom"], [0, 2]] = [float(e["ball_slide"]), float(e["ball_roll"])]
    d, kin = mujoco.MjData(m), mujoco.MjData(m)
    lift = float(e["lift_offset"])
    q = _q(e["start"], lift)
    d.qpos[:6] = q
    bq, bv = W["ball_q"], W["ball_v"]
    d.qpos[bq:bq + 3] = [*e["ball_xy"], BALL_RADIUS + 5e-4]
    d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    servos.reset(q)
    servos.friction_scale = np.asarray(e["joint_friction"], float)
    servos.acceleration = servos.params.acceleration * COUNTS_TO_RAD * float(e["acceleration"])
    tau_max = c["torque_max"] * float(e["torque_scale"])
    delay = int(e["delay_ticks"])
    rot, axis = c["rot"], c["axis"]
    to_ruler = lambda xy: (xy - axis) @ rot.T + axis
    ball0 = d.xpos[W["ball"]][:2].copy()
    seen0 = (to_ruler(ball0) + e["ball_bias"] - axis) @ rot + axis           # the seen ball, world frame
    target, hover = _lookup(seen0)
    target, hover = np.clip(target, c["low"], c["high"]), np.clip(hover, c["low"], c["high"])
    hover[5] = 3200.0
    stages = [hover, np.r_[target[:5], 3200.0], target]
    goal, command, prev_action = np.asarray(e["start"], float), q.copy(), np.zeros(6)
    stage, settle, handoff, held, approaching = 0, 0, None, 0, True
    frames, outcome, vis_log = [], "timeout", []
    renderer = None
    if video:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 0.55, 140, -15

    def observe(t):
        enc = d.qpos[:6].copy()
        enc[1] -= lift
        enc += rng.normal(size=6) * OBS_NOISE_COUNTS * COUNTS_TO_RAD
        ball = d.xpos[W["ball"]]
        seen = np.r_[to_ruler(ball[:2]) - axis + e["ball_bias"], ball[2]] + rng.normal(size=3) * BALL_NOISE_M
        v = d.qvel[bv:bv + 3]
        v_seen = np.r_[v[:2] @ rot.T, v[2]] + rng.normal(size=3) * BALL_VEL_NOISE
        if BALL_OBS == "frozen":            # the typed start: what a real run without ball tracking would give
            seen = np.r_[to_ruler(ball0) - axis + e["ball_bias"], BALL_RADIUS]
            v_seen = np.zeros(3)
        kin.qpos[:] = d.qpos
        kin.qpos[:6] = enc
        mujoco.mj_kinematics(m, kin)
        cr = kin.xmat[W["cup"]].reshape(3, 3)
        seat = kin.xpos[W["cup"]] + cr @ c["rest"]
        ball_world = np.r_[(seen[:2] + axis - axis) @ rot + axis, seen[2]]
        tip = kin.geom_xpos[W["tip"]]
        clock = 0.0 if handoff is None else (t - handoff) / POLICY_STEPS
        return np.r_[enc, d.qvel[:6] * 0.1, (goal - 2048) / 1000, seen, v_seen * 0.5, prev_action, 1.0, clock,
                     cr.T @ (ball_world - seat) * 10, cr.T @ (ball_world - tip) * 10, cr[:, 2], _q(goal, 0.0) - enc]

    for t in range(MAX_STEPS):
        if approaching:
            diff = stages[stage] - goal
            if np.max(np.abs(diff)) < 1 and stage < 2:
                stage += 1
                diff = stages[stage] - goal
            at_target = stage == 2 and np.max(np.abs(diff)) < 1
            if at_target:
                settle += 1
                action = np.zeros(6)
                if settle > SETTLE_STEPS:
                    approaching, handoff = False, t
            else:
                action = diff / max(np.max(np.abs(diff) / c["max_delta"]), 1.0) / c["max_delta"]
        if not approaching:
            action = _policy(observe(t))
        proposed = np.clip(goal + action * c["max_delta"], c["low"], c["high"])
        if _unsafe(proposed):
            grip_only = goal.copy()
            grip_only[5] = proposed[5]
            if not _unsafe(grip_only):
                goal = grip_only
        else:
            goal = proposed
        new_command = _q(np.round(goal), lift)
        for k in range(33):
            cmd = command if k < delay else new_command
            servos.update_pose(m, d)
            torque = np.clip(servos.torque(cmd, d.qpos[:6], d.qvel[:6]), -tau_max, tau_max)
            d.ctrl[servos.actuators] = torque
            mujoco.mj_step(m, d)
        command, prev_action = new_command, action
        if WRIST_VIS:                       # a separate MjData: the physics state is not touched
            from sim.wrist_camera import CANDIDATES, ball_visibility, set_wrist_camera
            view = W["wrist_data"]
            view.qpos[:] = d.qpos
            row = {"approach": approaching, "ball_z": float(d.xpos[W["ball"]][2])}
            for name, params in CANDIDATES.items():
                set_wrist_camera(m, params)
                mujoco.mj_kinematics(m, view)
                mujoco.mj_camlight(m, view)
                row[name] = ball_visibility(m, view, W["wrist_renderer"], W["ball_geom"], BALL_RADIUS)
            vis_log.append(row)
        if renderer is not None:            # the camera follows the gripper (half-way to the ball's start, low)
            g = d.xpos[W["cup"]]
            cam.lookat[:] = [(g[0] + ball0[0]) / 2, (g[1] + ball0[1]) / 2, max(0.04, g[2] * 0.6)]
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
        # Outcome rules (sim/pickup_env_mjx.py).
        cr = d.xmat[W["cup"]].reshape(3, 3)
        ball = d.xpos[W["ball"]]
        rel = cr.T @ (ball - d.xpos[W["cup"]]) - c["rest"]
        tilt = math.degrees(math.acos(np.clip(cr[2, 2], -1, 1)))
        height = ball[2] - BALL_RADIUS
        in_cup = (math.hypot(rel[0], rel[1]) < IN_CUP_RADIAL_M and -IN_CUP_BELOW_M < rel[2] < IN_CUP_ABOVE_M
                  and tilt < IN_CUP_MAX_TILT_DEG)
        near = np.linalg.norm(rel) < NEAR_SEAT_M and height > NEAR_MIN_HEIGHT_M
        ok = in_cup and height >= SUCCESS_HEIGHT_M and tilt <= SUCCESS_TILT_DEG and goal[5] >= SUCCESS_GRIPPER_MIN
        held = held + 1 if ok else 0
        if held >= SUCCESS_STEPS:
            outcome = "success"
            break
        if not (in_cup or near) and np.linalg.norm(ball[:2] - ball0) > KNOCKED_AWAY_M:
            outcome = "knocked_away" + ("_in_approach" if approaching else "")
            break
        if handoff is not None and t - handoff >= POLICY_STEPS:
            break
    ruler = to_ruler(ball0) - axis
    return {"outcome": outcome, "x_cm": (ruler[0] + axis[0] - config.THROW_F3_EDGE_X) * 100,
            "angle_deg": math.degrees(math.atan2(ruler[1], ruler[0])), "sag_deg": math.degrees(lift),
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
