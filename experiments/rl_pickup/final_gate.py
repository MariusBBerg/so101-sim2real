"""Step 6 final paired gate (pre-registered in LAB_NOTES 2026-11-23, Step 6 Stage 2; run ONCE on seed 4900).

Both systems on the same episodes: seed 4900's draws (experiments/pickup/teacher_cpu.make_job_data), start at
v7_start + jitter (sim/pickup_e2e.v7_episodes), native MuJoCo FINE cup, rendered pixels through the frozen wrist.pt
(every step) and c920.pt (every C920_EVERY steps), a fresh PickupScene per episode (seed + 777 + i, randomized with
rng(seed + i + 50 000), which then also drives the augmentation): identical scenes and frames for both systems.
- PPO: policies/rl_pickup/ppo_run2.npz (sim/pickup_rl.ActorNP), driven by experiments/rl_pickup/gate1.run (pixels).
- 5c-A: PickupPerceptionFusion + PickupExpert + run8_final.pkl from rendered pixels, as experiments/pickup/
  eval_5ca_sim.py, but from v7_start, with this file's augmentation and nudge (identical to gate1.run's).
Conditions: clean n = 64; harsh n = 64 (augment_wrist_e2e + flare / white / black / blur bursts while lifted,
augment_c920); nudge n = 48 (4 cm sideways, alternating sides, the first time the cup's seat comes within 7 cm above /
5 cm beside the resting ball: eval_5cb_sim's trigger). Success = PickupCPU's privileged rule (10 held steps), max 300.
Rules: clean and harsh non-inferior (PPO >= 5c-A - 5 points); nudge better (exact McNemar on the discordant pairs,
two-sided p < 0.05, PPO ahead); CPU latency < 5 ms per step (inputs + wrist.pt + GRU, 1 thread). The user's absolute
targets (clean >= 90 %, harsh >= 85 %, nudge >= 80 %, median steps below 5c-A's) are reported against.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.final_gate
"""

import time
import warnings
from multiprocessing import get_context

import numpy as np

import config
from experiments.rl_pickup import gate1

warnings.filterwarnings("ignore", message=".*coplanar face.*")
warnings.filterwarnings("ignore", message=".*xFormers.*")

ACTOR = config.POLICY_DIR / "rl_pickup" / "ppo_run2.npz"
SEED = 4900
CONDITIONS = (("clean", "clean", 64), ("harsh", "harsh", 64), ("nudge", "clean+nudge", 48))
NONINFERIOR_POINTS = 5
ALPHA = 0.05
WORKERS = 10
_W = {}


def _init(const, actor):
    gate1._init(const, actor)
    from experiments.pickup.teacher_cpu import POLICY
    from sim.pickup_expert import PickupExpert
    from sim.pickup_vision import PickupPerceptionFusion
    env = gate1._W["env"]
    _W.update(expert=PickupExpert(POLICY, const), fusion=PickupPerceptionFusion(env.model, const))


def run_5ca(args):
    """One 5c-A episode; the scene, augmentation and nudge code are gate1.run's."""
    import cv2
    import mujoco
    from sim.image_augment import augment_c920, augment_wrist_e2e
    from sim.pickup_scene import PickupScene
    from sim.pickup_vision import WRIST_H, WRIST_W
    from sim.throw_model import BALL_RADIUS
    from sim.vision_model import HEIGHT as C920_H, WIDTH as C920_W
    draw, i, level, seed = args
    W = gate1._W
    if W["wrist"] is None:
        W["lazy"]()
    env, const = W["env"], W["const"]
    expert, fusion = _W["expert"], _W["fusion"]
    nudge, nudged = level.endswith("+nudge"), False
    level = level.replace("+nudge", "")
    rng = np.random.default_rng(seed + i + 50_000)
    env.reset(draw, seed + i)
    env.end_on_knock = False
    expert.reset()
    fusion.reset()
    scene = PickupScene(seed=seed + 777 + i, c920_size=(C920_W, C920_H), wrist_size=(320, 240))
    scene.set_state(env.data.qpos)
    scene.randomize(rng)
    burst, burst_left = None, 0
    outcome, steps = "timeout", gate1.MAX_STEPS
    for t in range(gate1.MAX_STEPS):
        d, cam = scene.data, scene.wrist_cam
        scene.set_state(env.data.qpos)
        c920_out = None
        if t % gate1.C920_EVERY == 0:
            c_rgb, w_rgb = scene.render_pair()
            if level == "harsh":
                c_rgb = augment_c920(c_rgb, rng)
            c920_out = W["c920"](c_rgb, order="rgb")
        else:
            scene.wrist_renderer.update_scene(d, camera=cam, scene_option=scene.wrist_option)
            w_rgb = scene.wrist_renderer.render()
        small = cv2.resize(w_rgb, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        if level == "harsh":
            if burst_left == 0 and env.data.xpos[env.cup][2] > 0.08 and rng.random() < 0.03:
                burst = {"kind": ("flare", "white", "black", "blur")[int(rng.choice(4, p=[0.45, 0.2, 0.2, 0.15]))],
                         "cx": float(rng.uniform(0.15, 0.85)), "cy": float(rng.uniform(0.05, 0.7))}
                burst_left = int(rng.integers(2, 7))
            cam_up = float(-d.cam_xmat[cam].reshape(3, 3)[2, 2])
            small = augment_wrist_e2e(small, rng, cam_up=cam_up, burst=burst if burst_left > 0 else None)
            burst_left = max(0, burst_left - 1)
        wrist_out = W["wrist"](small, order="rgb")
        enc = env.encoders()
        fusion.update(enc, c920_out=c920_out, wrist_out=wrist_out, in_policy=expert.in_policy)
        action, _, _ = expert.act(env, perception=fusion, enc=enc)
        if nudge and not nudged:          # gate1.run's nudge, verbatim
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
        if env.step(action) == "success":
            outcome, steps = "success", t + 1
            break
    return {"i": i, "outcome": outcome, "steps": steps, "nudged": nudged}


def latency(actor, n=500):
    """CPU ms per step of the PPO system: ActorInputs + wrist.pt + GRU (1 thread). The C920 runs asynchronously."""
    import torch
    from experiments.pickup.perception_data import build_const
    from sim.pickup_model import build_pickup_model
    from sim.pickup_rl import ActorInputs, ActorNP
    from sim.pickup_vision import WristBallEstimator
    torch.set_num_threads(1)
    const = build_const()
    inputs, policy = ActorInputs(build_pickup_model(), const["rest"]), ActorNP(str(actor))
    wrist = WristBallEstimator(gate1.WRIST_CKPT, device="cpu")
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        rel, p = wrist(img, order="rgb")
        policy.step(inputs(rel, p, np.zeros(5, np.float32), np.zeros(6), np.zeros(6), np.full(6, 2048.0)))
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times[50:])), float(np.percentile(times[50:], 99))


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans: (only a, only b, p)."""
    from scipy.stats import binomtest
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


def main(seed=SEED, actor=ACTOR, conditions=CONDITIONS):
    from experiments.pickup.teacher_cpu import make_job_data
    from sim.pickup_e2e import v7_episodes
    t0 = time.time()
    draws, const = make_job_data(seed=seed)
    episodes = v7_episodes(draws, seed)
    print(f"Step 6 final paired gate: PPO {actor} vs 5c-A (seed {seed}, fine cup, v7_start, pixels)", flush=True)
    res = {}
    with get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(const, str(actor))) as pool:
        for name, level, n in conditions:
            ppo = pool.map(gate1.run, [(episodes[i], i, "pixels", level, seed) for i in range(n)])
            five = pool.map(run_5ca, [(episodes[i], i, level, seed) for i in range(n)])
            res[name] = (ppo, five)
            for label, rows in (("PPO ", ppo), ("5c-A", five)):
                ok = [r["outcome"] == "success" for r in rows]
                extra = (f", nudged {sum(r['nudged'] for r in rows)}/{n}" if name == "nudge" else "")
                trig = ""
                if label == "PPO ":
                    fired = [r for r in rows if r.get("trigger_step") is not None]
                    trig = (f"; done trigger fired {len(fired)} (seated {sum(bool(r['trigger_seated']) for r in fired)}), "
                            f"in successes {sum(r.get('trigger_step') is not None for r in rows if r['outcome'] == 'success')}"
                            f"/{sum(ok)}")
                print(f"  {name:6s} {label}: {sum(ok)}/{n} ({np.mean(ok):.0%}), median steps "
                      f"{np.median([r['steps'] for r in rows if r['outcome'] == 'success'] or [0]):.0f}{extra}{trig}  "
                      f"[{time.time() - t0:.0f} s]", flush=True)
    print("Decision rules:")
    verdicts = []
    for name, (ppo, five) in res.items():
        a = np.array([r["outcome"] == "success" for r in ppo])
        b = np.array([r["outcome"] == "success" for r in five])
        diff = 100 * (a.mean() - b.mean())
        only_a, only_b, p = mcnemar(a, b)
        if name == "nudge":
            ok = only_a > only_b and p < ALPHA
            rule = f"PPO better, McNemar p < {ALPHA}"
        else:
            ok = diff >= -NONINFERIOR_POINTS
            rule = f"PPO >= 5c-A - {NONINFERIOR_POINTS} points"
        verdicts.append(ok)
        print(f"  {name:6s}: PPO - 5c-A = {diff:+.1f} points; paired: only PPO {only_a}, only 5c-A {only_b}, exact McNemar "
              f"p = {p:.3g}; rule: {rule} -> {'PASS' if ok else 'FAIL'}", flush=True)
    med, p99 = latency(actor)
    verdicts.append(med < 5.0)
    print(f"  latency: median {med:.2f} ms, p99 {p99:.2f} ms (rule < 5 ms) -> {'PASS' if med < 5.0 else 'FAIL'}")
    print(f"ALL RULES: {'PASS' if all(verdicts) else 'FAIL'}; total {time.time() - t0:.0f} s")
    return res


if __name__ == "__main__":
    main()
