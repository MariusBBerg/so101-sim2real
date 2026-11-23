"""Step 5c-B: closed-loop sim gate of the end-to-end GRU student (pre-registered in LAB_NOTES 2026-11-23).

The student alone drives: wrist frames every 30 Hz step + the frozen c920.pt every C920_EVERY steps + proprio ->
sim/pickup_e2e.E2EPolicy -> 6 goal deltas. Zero privileged state, no PickupPerceptionFusion, no PickupExpert, no IK
lookup, no run8_final.pkl at test time. The privileged sim only judges: success = PickupCPU's rule (ball in the cup
by the 12 mm / 8 mm rule, >= 6 cm up, tilt <= 20 deg, jaw goal >= 2900, for 10 steps), as in the 5c-A gate.

Episodes: EVAL_SEED = 2900's 64 draws (experiments/pickup/teacher_cpu.make_job_data: the 5c-A gate's balls and
randomization), start moved to v7_start + jitter (sim/pickup_e2e.v7_episodes). Native MuJoCo FINE cup. A fresh
PickupScene per episode (seed EVAL_SEED + 777 + i: unseen textures; training used other seeds).

Conditions: clean (n=64); harsh (n=32: augment_wrist_e2e on every wrist frame incl. ceiling-bulb lens flare, flare /
white / black / blur bursts of 2-6 frames while the cup is lifted, augment_c920 on the C920 frames); nudge (n=16: the
ball moved 4 cm sideways, alternating sides, the first time the cup comes within 7 cm above / 5 cm beside it).
Also: the done head's handoff trigger (done >= 0.5 for 10 steps, the real runner's rule): when it fires, is the ball
seated by the privileged rule? And the CPU latency of one student step.

Run from the repo root:  .venv/bin/python -m experiments.pickup.eval_5cb_sim
"""

import math
import time
import warnings
from multiprocessing import get_context

import numpy as np

import config

warnings.filterwarnings("ignore", message=".*coplanar face.*")
warnings.filterwarnings("ignore", message=".*xFormers.*")

STUDENT = config.POLICY_DIR / "pickup_e2e" / "student.pt"
C920_CKPT = config.POLICY_DIR / "pickup_vision" / "c920.pt"
EVAL_SEED = 2900
C920_EVERY = 5
MAX_STEPS = 300
REAL_MAX_STEPS = 240           # the real script's attempt length (also reported)
DONE_THRESH, DONE_STEPS = 0.5, 10
POST_SUCCESS_STEPS = 30      # steps run on after a success to see whether the done trigger fires
CONDITIONS = {"clean": 64, "harsh": 32, "nudge": 16}
WORKERS = 8
_W = {}


def _init(const, student_path):
    warnings.filterwarnings("ignore", message=".*xFormers.*")
    import torch
    torch.set_num_threads(1)
    from experiments.pickup.teacher_cpu import CUP
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_e2e import E2EPolicy, Proprio
    from sim.pickup_vision import C920PickupEstimator
    env = PickupCPU(const, CUP)
    _W.update(const=const, env=env, proprio=Proprio(env.model), policy=E2EPolicy(student_path),
              c920=C920PickupEstimator(C920_CKPT, device="cpu"))


def run(args):
    import cv2
    import mujoco
    from sim.image_augment import augment_c920, augment_wrist_e2e
    from sim.pickup_e2e import c920_input, done_label
    from sim.pickup_env_mjx import SUCCESS_GRIPPER_MIN
    from sim.pickup_scene import PickupScene
    from sim.pickup_vision import WRIST_H, WRIST_W
    from sim.throw_model import BALL_RADIUS
    from sim.vision_model import HEIGHT as C920_H, WIDTH as C920_W
    draw, i, condition, seed = args
    env, proprio, policy, c920_est, const = _W["env"], _W["proprio"], _W["policy"], _W["c920"], _W["const"]
    rng = np.random.default_rng(seed + i + 50_000)
    env.reset(draw, seed + i)
    env.end_on_knock = False
    policy.reset()
    scene = PickupScene(seed=seed + 777 + i, c920_size=(C920_W, C920_H), wrist_size=(320, 240))
    scene.set_state(env.data.qpos)
    scene.randomize(rng)
    d = scene.data
    cam = scene.wrist_cam
    harsh = condition == "harsh"
    c920_out, age = None, 0
    burst, burst_left = None, 0
    nudged = False
    done_run, trigger_step, trigger_seated = 0, None, None
    outcome, t, success_t = "timeout", 0, None
    step_ms = []
    for t in range(MAX_STEPS):
        scene.set_state(env.data.qpos)
        if t % C920_EVERY == 0:
            c_rgb, w_rgb = scene.render_pair()
            if harsh:
                c_rgb = augment_c920(c_rgb, rng)
            c920_out, age = c920_est(c_rgb, order="rgb"), 0
        else:
            scene.wrist_renderer.update_scene(d, camera=cam, scene_option=scene.wrist_option)
            w_rgb = scene.wrist_renderer.render()
            age += 1
        small = cv2.resize(w_rgb, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        cup_z = float(env.data.xpos[env.cup][2])
        if harsh:
            if burst_left == 0 and cup_z > 0.08 and rng.random() < 0.03:
                burst = {"kind": ("flare", "white", "black", "blur")[int(rng.choice(4, p=[0.45, 0.2, 0.2, 0.15]))],
                         "cx": float(rng.uniform(0.15, 0.85)), "cy": float(rng.uniform(0.05, 0.7))}
                burst_left = int(rng.integers(2, 7))
            cam_up = float(-d.cam_xmat[cam].reshape(3, 3)[2, 2])
            small = augment_wrist_e2e(small, rng, cam_up=cam_up, burst=burst if burst_left > 0 else None)
            burst_left = max(0, burst_left - 1)
        t0 = time.perf_counter()
        prop = proprio(env.encoders(), env.data.qvel[:6], env.goal, env.prev_action)
        action, done_p, _ = policy.step(small, c920_input(c920_out, age), prop)
        step_ms.append((time.perf_counter() - t0) * 1000)

        in_cup, _, tilt, height = env.ball_in_cup()
        # Same rule as real_5cb_pick_and_throw.DoneTrigger: done >= thresh with the jaw goal open, DONE_STEPS in a row.
        done_run = done_run + 1 if (done_p >= DONE_THRESH and env.goal[5] >= SUCCESS_GRIPPER_MIN) else 0
        if trigger_step is None and done_run >= DONE_STEPS:
            trigger_step, trigger_seated = t, bool(done_label(in_cup, height, tilt, env.goal[5]))

        if condition == "nudge" and not nudged:
            cr = env.data.xmat[env.cup].reshape(3, 3)
            seat = env.data.xpos[env.cup] + cr @ const["rest"]
            ball = env.data.xpos[env.ball]
            if (ball[2] < BALL_RADIUS + 0.005 and 0.0 < seat[2] - ball[2] < 0.07
                    and np.linalg.norm(seat[:2] - ball[:2]) < 0.05):
                side = 1.0 if i % 2 == 0 else -1.0
                env.data.qpos[env.ball_q:env.ball_q + 2] += np.array([0.0, side * 0.04]) @ const["rot"]
                env.data.qvel[env.ball_v:env.ball_v + 6] = 0
                mujoco.mj_forward(env.model, env.data)
                env.ball0 = env.data.xpos[env.ball][:2].copy()
                nudged = True
        res = env.step(action)
        if res == "success" and outcome != "success":
            outcome, success_t = res, t
        # The success rule is unchanged (privileged, 10 held steps). The episode runs on up to POST_SUCCESS_STEPS so
        # the student's own 10-step done trigger (the real runner's handoff) can be measured.
        if outcome == "success" and (trigger_step is not None or t - success_t >= POST_SUCCESS_STEPS):
            break
    return {"i": i, "condition": condition, "outcome": outcome, "steps": (success_t if success_t is not None else t) + 1, "nudged": nudged,
            "trigger_step": trigger_step, "trigger_seated": trigger_seated, "step_ms": float(np.median(step_ms)),
            "x_cm": float(scene._cm(draw["ball_xy"])[0]), "sag_deg": math.degrees(float(draw["lift_offset"]))}


def summarize(rows, label):
    ok = np.array([r["outcome"] == "success" for r in rows])
    ok240 = np.array([r["outcome"] == "success" and r["steps"] <= REAL_MAX_STEPS for r in rows])
    trig = [r for r in rows if r["trigger_step"] is not None]
    print(f"{label:6s} n={len(rows):2d}: success {ok.sum()}/{len(ok)} ({ok.mean():.0%}); within {REAL_MAX_STEPS} steps "
          f"{ok240.sum()}/{len(ok)}; median steps {np.median([r['steps'] for r in rows]):.0f}; done trigger fired "
          f"{len(trig)} (seated at trigger {sum(bool(r['trigger_seated']) for r in trig)}); fired in successes "
          f"{sum(r['trigger_step'] is not None for r in rows if r['outcome'] == 'success')}/{ok.sum()}; "
          f"student step median {np.median([r['step_ms'] for r in rows]):.2f} ms (1 CPU thread, in-worker)", flush=True)
    if label == "nudge":
        print(f"        nudged {sum(r['nudged'] for r in rows)}/{len(rows)}")
    fails = [r for r in rows if r["outcome"] != "success"]
    if fails:
        print("        fails: " + ", ".join(f"ep{r['i']}({r['x_cm']:.0f}cm,sag{r['sag_deg']:.1f})" for r in fails))
    return ok


def latency(student_path, n=500):
    """CPU latency of one student step (proprio kinematics + wrist CNN + GRU + heads), 1 thread and default threads."""
    import torch
    from sim.pickup_e2e import E2EPolicy, Proprio
    from sim.pickup_model import build_pickup_model
    proprio = Proprio(build_pickup_model())
    policy = E2EPolicy(student_path)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    enc = np.zeros(6)
    res = {}
    for threads in (1, torch.get_num_threads()):
        torch.set_num_threads(threads)
        times = []
        for k in range(n):
            t0 = time.perf_counter()
            prop = proprio(enc, np.zeros(6), np.full(6, 2048.0), np.zeros(6))
            policy.step(img, np.zeros(5, np.float32), prop)
            times.append((time.perf_counter() - t0) * 1000)
        res[threads] = (float(np.median(times[50:])), float(np.percentile(times[50:], 99)))
        print(f"latency ({threads} threads): median {res[threads][0]:.2f} ms, p99 {res[threads][1]:.2f} ms", flush=True)
    return res


def main(student_path=STUDENT, conditions=CONDITIONS, seed=EVAL_SEED):
    from experiments.pickup.teacher_cpu import make_job_data
    from sim.pickup_e2e import v7_episodes
    t0 = time.time()
    draws, const = make_job_data(seed=seed)
    episodes = v7_episodes(draws, seed)
    print(f"5c-B sim gate: student {student_path} (seed {seed}, fine cup, v7_start)", flush=True)
    results = {}
    with get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(const, student_path)) as pool:
        for condition, n in conditions.items():
            rows = pool.map(run, [(episodes[i], i, condition, seed) for i in range(n)])
            results[condition] = summarize(rows, condition)
    latency(student_path)
    print(f"total {time.time() - t0:.0f} s")
    return results


if __name__ == "__main__":
    main()
