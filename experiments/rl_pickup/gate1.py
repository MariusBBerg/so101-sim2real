"""Step 6 Gate 1 (pre-registered, LAB_NOTES 2026-11-23): the same actor, the same episodes, two input sources.

(a) sensor: simulated wrist.pt / c920.pt outputs (sim/sensor_model.py) at a fixed severity;
(b) pixels: PickupScene renders -> the frozen wrist.pt (every step) + c920.pt (every C920_EVERY steps), as
    experiments/pickup/eval_5cb_sim.py; harsh = augment_wrist_e2e + flare / white / black / blur bursts while lifted
    + augment_c920.
Episodes: seed 3900's draws (experiments/pickup/teacher_cpu.make_job_data), start at v7_start + jitter
(sim/pickup_e2e.v7_episodes), native MuJoCo FINE cup. Success = PickupCPU's privileged rule (10 held steps), max 300.
Rules: clean pair (n=64) (b) >= (a) - 8 points; harsh pair (n=32) (b) >= (a) - 10 points. Moderate (a) descriptive.
Run 3 flags: "+blind" (sensor arm only) forces the long lift-phase blindness (policies/rl_pickup/
sensor_model_run3.npz); "+drop" puts the carried ball back on the table when the cup first passes 15 cm (a handoff
after that is a false one). A level "<level>+nudge" adds eval_5cb_sim's nudge (4 cm sideways when the cup first comes within 7 cm above / 5 cm
beside the resting ball; validation only, added after PPO run 1).

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.gate1
"""

import time
import warnings
from multiprocessing import get_context

import numpy as np

import config

warnings.filterwarnings("ignore", message=".*coplanar face.*")
warnings.filterwarnings("ignore", message=".*xFormers.*")

ACTOR = config.POLICY_DIR / "rl_pickup" / "sft.npz"
C920_CKPT = config.POLICY_DIR / "pickup_vision" / "c920.pt"
WRIST_CKPT = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
SEED = 3900
C920_EVERY = 5
MAX_STEPS = 300
DONE_THRESH, DONE_STEPS = 0.5, 10       # the real runner's handoff rule (real_5cb_pick_and_throw.DoneTrigger)
POST_SUCCESS_STEPS = 30                 # after a success, run on (max) this long so the trigger can fire (eval_5cb_sim)
DROP_CUP_Z_M = 0.15                     # "+drop": the carried ball is put back on the table when the cup first passes
                                        # this height (run 3's empty-lift guardrail; with "+blind", inside the blindness)
# (name, source, severity / augmentation, n)
ARMS = (("clean_a", "sensor", "clean", 64), ("clean_b", "pixels", "clean", 64),
        ("harsh_a", "sensor", "harsh", 32), ("harsh_b", "pixels", "harsh", 32),
        ("moderate_a", "sensor", "moderate", 64))
RULES = (("clean", "clean_a", "clean_b", 8), ("harsh", "harsh_a", "harsh_b", 10))
WORKERS = 10
_W = {}


def _init(const, actor, wrist_ckpt=WRIST_CKPT):
    warnings.filterwarnings("ignore", message=".*xFormers.*")
    import torch
    torch.set_num_threads(1)
    from experiments.pickup.teacher_cpu import CUP
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_rl import ActorInputs, ActorNP
    from sim.pickup_vision import C920PickupEstimator, WristBallEstimator
    from sim.sensor_model import SensorNP
    env = PickupCPU(const, CUP)
    from sim.sensor_model import PARAMS_PATH, load_params
    run3 = PARAMS_PATH.parent / "sensor_model_run3.npz"
    _W["sensor_run3"] = SensorNP(load_params(run3)) if run3.exists() else None
    from sim.pickup_rl import SeatedRule
    _W["rule"] = SeatedRule(env.model, const["rest"])
    _W.update(const=const, env=env, inputs=ActorInputs(env.model, const["rest"]), actor=ActorNP(actor),
              sensor=SensorNP(), c920=None, wrist=None)
    _W["lazy"] = lambda: _W.update(c920=C920PickupEstimator(C920_CKPT, device="cpu"),
                                   wrist=WristBallEstimator(wrist_ckpt, device="cpu"))


def run(args):
    draw, i, source, level, seed = args
    flags = set(level.split("+")[1:])
    level = level.split("+")[0]
    nudge, nudged = "nudge" in flags, False
    blind = "blind" in flags                 # sensor arm only: run 3's long lift-phase blindness, forced
    drop, dropped = "drop" in flags, False   # the empty-lift guardrail: ball put back on the table after the lift
    from sim.pickup_e2e import c920_input
    from sim.pickup_rl import c920_vec, sensor_truth
    from sim.sensor_model import SEVERITIES
    env, const, inputs, actor = _W["env"], _W["const"], _W["inputs"], _W["actor"]
    rng = np.random.default_rng(seed + i + 50_000)
    env.reset(draw, seed + i)
    env.end_on_knock = False
    actor.reset()
    if source == "sensor":
        sensor = _W["sensor"]
        if blind or "c920" in flags:         # "+c920": run 3's carried-ball C920 mode only (no forced blindness)
            sensor = _W["sensor_run3"]
        sensor.reset(np.random.default_rng(seed + i + 60_000), sev=SEVERITIES.index(level), force_blind=blind)
    else:
        import cv2
        from sim.image_augment import augment_c920, augment_wrist_e2e
        from sim.pickup_scene import PickupScene
        from sim.pickup_vision import WRIST_H, WRIST_W
        from sim.vision_model import HEIGHT as C920_H, WIDTH as C920_W
        if _W["wrist"] is None:
            _W["lazy"]()
        scene = PickupScene(seed=seed + 777 + i, c920_size=(C920_W, C920_H), wrist_size=(320, 240))
        scene.set_state(env.data.qpos)
        scene.randomize(rng)
        burst, burst_left = None, 0
        c920_out, age = None, 0
    outcome, steps = "timeout", MAX_STEPS
    from sim.pickup_e2e import done_label
    from sim.pickup_env_mjx import SUCCESS_GRIPPER_MIN
    done_run, trigger_step, trigger_seated, success_t = 0, None, None, None
    rule, rule_step, rule_seated = _W["rule"], None, None      # the seated-ball rule (sim/pickup_rl.SeatedRule)
    rule_ball_mm = None                                        # ball-to-seat distance when the rule fired
    rule.reset()
    for t in range(MAX_STEPS):
        if source == "sensor":
            (rel, p), c = sensor.step(*sensor_truth(env, const))
            c_in = c920_vec(*c)
        else:
            d, cam = scene.data, scene.wrist_cam
            scene.set_state(env.data.qpos)
            if t % C920_EVERY == 0:
                c_rgb, w_rgb = scene.render_pair()
                if level == "harsh":
                    c_rgb = augment_c920(c_rgb, rng)
                c920_out, age = _W["c920"](c_rgb, order="rgb"), 0
            else:
                scene.wrist_renderer.update_scene(d, camera=cam, scene_option=scene.wrist_option)
                w_rgb = scene.wrist_renderer.render()
                age += 1
            small = cv2.resize(w_rgb, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
            if level == "harsh":
                if burst_left == 0 and env.data.xpos[env.cup][2] > 0.08 and rng.random() < 0.03:
                    burst = {"kind": ("flare", "white", "black", "blur")[int(rng.choice(4, p=[0.45, 0.2, 0.2, 0.15]))],
                             "cx": float(rng.uniform(0.15, 0.85)), "cy": float(rng.uniform(0.05, 0.7))}
                    burst_left = int(rng.integers(2, 7))
                cam_up = float(-d.cam_xmat[cam].reshape(3, 3)[2, 2])
                small = augment_wrist_e2e(small, rng, cam_up=cam_up, burst=burst if burst_left > 0 else None)
                burst_left = max(0, burst_left - 1)
            rel, p = _W["wrist"](small, order="rgb")
            c_in = c920_input(c920_out, age)
        enc = env.encoders()
        obs = inputs(rel, p, c_in, enc, env.data.qvel[:6], env.goal)
        action, done_p = actor.step(obs)
        done_run = done_run + 1 if (done_p >= DONE_THRESH and env.goal[5] >= SUCCESS_GRIPPER_MIN) else 0
        if trigger_step is None and done_run >= DONE_STEPS:
            in_cup, _, tilt, height = env.ball_in_cup()
            trigger_step, trigger_seated = t, bool(done_label(in_cup, height, tilt, env.goal[5]))
        if rule_step is None and rule.update(enc, np.asarray(rel), float(p), env.goal):
            in_cup, _, tilt, height = env.ball_in_cup()
            rule_step, rule_seated = t, bool(done_label(in_cup, height, tilt, env.goal[5]))
            cr = env.data.xmat[env.cup].reshape(3, 3)
            rule_ball_mm = float(np.linalg.norm(env.data.xpos[env.ball] - (env.data.xpos[env.cup] + cr @ const["rest"]))) * 1000
        if drop and not dropped and env.data.xpos[env.cup][2] > DROP_CUP_Z_M:
            import mujoco
            from sim.throw_model import BALL_RADIUS
            cr = env.data.xmat[env.cup].reshape(3, 3)
            seat = env.data.xpos[env.cup] + cr @ const["rest"]
            if np.linalg.norm(env.data.xpos[env.ball] - seat) < 0.04:      # carried: put it back on the table
                env.data.qpos[env.ball_q:env.ball_q + 3] = [*draw["ball_xy"], BALL_RADIUS + 5e-4]
                env.data.qpos[env.ball_q + 3:env.ball_q + 7] = [1, 0, 0, 0]
                env.data.qvel[env.ball_v:env.ball_v + 6] = 0
                mujoco.mj_forward(env.model, env.data)
                env.ball0 = env.data.xpos[env.ball][:2].copy()
                dropped = True
        if nudge and not nudged:          # eval_5cb_sim's trigger: 4 cm sideways, alternating sides
            import mujoco
            from sim.throw_model import BALL_RADIUS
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
        if env.step(action) == "success" and success_t is None:
            outcome, steps, success_t = "success", t + 1, t
        if success_t is not None and ((trigger_step is not None and rule_step is not None)
                                      or t - success_t >= POST_SUCCESS_STEPS):
            break
    fires = [(st, se) for st, se in ((trigger_step, trigger_seated), (rule_step, rule_seated)) if st is not None]
    or_step, or_seated = min(fires) if fires else (None, None)   # learned trigger OR seated rule: the first one
    return {"i": i, "outcome": outcome, "steps": steps, "nudged": nudged, "trigger_step": trigger_step,
            "trigger_seated": trigger_seated, "dropped": dropped, "rule_step": rule_step, "rule_seated": rule_seated,
            "or_step": or_step, "or_seated": or_seated, "rule_ball_mm": rule_ball_mm}


def _trigger_stats(rows, ok):
    """learned / rule / OR: fired, false (fired while the privileged done label was false), fired in successes."""
    parts = []
    for name, step, seated in (("learned", "trigger_step", "trigger_seated"), ("rule", "rule_step", "rule_seated"),
                               ("OR", "or_step", "or_seated")):
        fired = [r for r in rows if r[step] is not None]
        false = sum(not r[seated] for r in fired)
        in_succ = sum(r[step] is not None for r, o in zip(rows, ok) if o)
        parts.append(f"{name}: fired {len(fired)}, false {false} ({100 * false / max(len(fired), 1):.0f} %), "
                     f"in successes {in_succ}/{int(ok.sum())}")
    return " | ".join(parts)


def main(actor=ACTOR, arms=ARMS, seed=SEED, wrist_ckpt=WRIST_CKPT):
    from experiments.pickup.teacher_cpu import make_job_data
    from sim.pickup_e2e import v7_episodes
    t0 = time.time()
    draws, const = make_job_data(seed=seed)
    episodes = v7_episodes(draws, seed)
    print(f"Step 6 Gate 1: actor {actor}, wrist {wrist_ckpt} (seed {seed}, fine cup, v7_start)", flush=True)
    ok = {}
    with get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(const, str(actor), str(wrist_ckpt))) as pool:
        for name, source, level, n in arms:
            rows = pool.map(run, [(episodes[i], i, source, level, seed) for i in range(n)])
            ok[name] = np.array([r["outcome"] == "success" for r in rows])
            fired = [r for r in rows if r["trigger_step"] is not None]
            print(f"  {name:10s} ({source}, {level}, n={n}): {ok[name].sum()}/{n} ({ok[name].mean():.0%}), median steps "
                  f"{np.median([r['steps'] for r in rows if r['outcome'] == 'success'] or [0]):.0f}; done trigger fired "
                  f"{len(fired)} (seated at trigger {sum(bool(r['trigger_seated']) for r in fired)}), fired in successes "
                  f"{sum(r['trigger_step'] is not None for r in rows if r['outcome'] == 'success')}/{ok[name].sum()}"
                  f"{'; dropped ' + str(sum(r['dropped'] for r in rows)) if 'drop' in level else ''}  "
                  f"\n             {_trigger_stats(rows, ok[name])}"
                  f"[{time.time() - t0:.0f} s]", flush=True)
    for label, a, b, margin in RULES:
        if a in ok and b in ok:
            n = min(len(ok[a]), len(ok[b]))
            gap = 100 * (ok[b][:n].mean() - ok[a][:n].mean())
            both = np.sum(ok[a][:n] & ok[b][:n])
            only_a, only_b = np.sum(ok[a][:n] & ~ok[b][:n]), np.sum(~ok[a][:n] & ok[b][:n])
            print(f"{label}: (b) - (a) = {gap:+.1f} points (rule >= -{margin}) -> {'PASS' if gap >= -margin else 'FAIL'}; "
                  f"paired: both {both}, only sensor {only_a}, only pixels {only_b}"
                  + ("; model too pessimistic (> +15)" if gap > 15 else ""))
    print(f"total {time.time() - t0:.0f} s")
    return ok


if __name__ == "__main__":
    main()
