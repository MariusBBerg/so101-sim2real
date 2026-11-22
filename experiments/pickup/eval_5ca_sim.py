"""Step 5c-A.3: closed-loop sim gate on native MuJoCo (fine cup, full dynamics/sag/visual randomization).

Runs PickupExpert + run8_final.pkl strictly from trained vision models (policies/pickup_vision/c920.pt & wrist.pt)
rendering PickupScene every step (physical sagged qpos -> renderer; unsagged encoders() -> fusion/policy).
Also logs wrist/C920 perception errors and verifies that online table-z sag tracking keeps ball_z accurate at 2.0 cm
on the table under +4.5 deg hidden lift sag.

Run from repo root:  .venv/bin/python -m experiments.pickup.eval_5ca_sim
"""

import math
import time

import numpy as np

import config
from experiments.pickup.teacher_cpu import CUP, POLICY, SEED, make_job_data
from sim.image_augment import augment_c920, augment_wrist
from sim.pickup_cpu import PickupCPU
from sim.pickup_expert import PickupExpert
from sim.pickup_scene import PickupScene
from sim.pickup_vision import C920PickupEstimator, PickupPerceptionFusion, WristBallEstimator
from sim.throw_model import BALL_RADIUS
from sim.vision_model import HEIGHT as C920_H, WIDTH as C920_W

WRIST_CKPT = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
C920_CKPT = config.POLICY_DIR / "pickup_vision" / "c920.pt"
C920_EVERY = 5             # async low-rate C920 refresh (~6 Hz at 30 Hz control)
MAX_STEPS = 300
EPISODES = 64
EVAL_SEED = 2900           # disjoint from teacher/expert validation (900) and expert held-out (1900)
AUGMENT_SIM = False        # set True to stress-test with image_augment.py during closed-loop eval


def run_eval(seed=EVAL_SEED, n_episodes=EPISODES, augment=AUGMENT_SIM, hover_jitter_m=0.0, nudge=False,
             midlift_spike=False):
    t0 = time.time()
    episodes, const = make_job_data(seed=seed)
    episodes = episodes[:n_episodes]
    env = PickupCPU(const, CUP)
    scene = PickupScene(seed=seed + 777, c920_size=(C920_W, C920_H), wrist_size=(320, 240))
    expert = PickupExpert(POLICY, const)
    fusion = PickupPerceptionFusion(env.model, const)
    c920_est = C920PickupEstimator(C920_CKPT)
    wrist_est = WristBallEstimator(WRIST_CKPT, device="cpu")

    outcomes, steps_list = [], []
    z_table_errs_mm, high_sag_z_errs_mm = [], []
    wrist_rel_errs_mm, c920_errs_cm = [], []
    bowl_errs_cm, pan_drifts = [], []

    for i, draw in enumerate(episodes):
        ep_rng = np.random.default_rng(seed + i + 50_000)
        env.reset(draw, seed + i)
        expert.reset()
        fusion.reset()
        env.end_on_knock = False
        scene.set_state(env.data.qpos)
        bowl_true, *_ = scene.randomize(ep_rng)
        sag_deg = math.degrees(env.lift)
        outcome = "timeout"
        nudged = False
        pol_step_count = 0
        pan_pol_start = None

        for t in range(MAX_STEPS):
            scene.set_state(env.data.qpos)
            enc = env.encoders()

            c920_out = None
            if t % C920_EVERY == 0:
                c920_rgb, wrist_rgb = scene.render_pair()
                if augment:
                    c920_rgb = augment_c920(c920_rgb, ep_rng)
                c920_out = c920_est(c920_rgb, order="rgb")
                if c920_out["ball_vis"] >= 0.5:
                    true_bcm = scene._cm(env.data.xpos[env.ball][:2])
                    c920_errs_cm.append(math.hypot(c920_out["ball_cm"][0] - true_bcm[0],
                                                   c920_out["ball_cm"][1] - true_bcm[1]))
            else:
                scene.wrist_renderer.update_scene(scene.data, camera=scene.wrist_cam, scene_option=scene.wrist_option)
                wrist_rgb = scene.wrist_renderer.render()

            if augment:
                wrist_rgb = augment_wrist(wrist_rgb, ep_rng)
            wrist_out = wrist_est(wrist_rgb, order="rgb")
            if hover_jitter_m > 0.0 and not expert.in_policy and float(np.linalg.norm(wrist_out[0])) >= 0.050:
                wrist_out = (wrist_out[0] + ep_rng.normal(0.0, hover_jitter_m, size=3), wrist_out[1])
            if midlift_spike and expert.in_policy:
                pol_step_count += 1
                if pol_step_count == 15:
                    # Run 4 k=103 exact pattern: 1-frame +60 mm depth spike mid-curl
                    wrist_out = (wrist_out[0] + np.array([0.010, -0.015, 0.060]), 0.88)
                elif pol_step_count in (16, 17, 18):
                    # Run 4 k=104..106 exact pattern: 3-frame wrist dropout during fast curl
                    wrist_out = (wrist_out[0], 0.08)

            bw, bv, rel_est, src = fusion.update(enc, c920_out=c920_out, wrist_out=wrist_out,
                                                 in_policy=expert.in_policy)

            # Diagnostics: wrist 3D error & table-z sag cancellation accuracy
            true_ball = env.data.xpos[env.ball]
            if src == "wrist":
                cr_t = env.data.xmat[env.cup].reshape(3, 3)
                seat_t = env.data.xpos[env.cup] + cr_t @ const["rest"]
                rel_t = cr_t.T @ (true_ball - seat_t)
                wrist_rel_errs_mm.append(float(np.linalg.norm(rel_est - rel_t) * 1000.0))
                if not expert.in_policy and abs(true_ball[2] - BALL_RADIUS) < 0.002:
                    ez = abs(bw[2] - BALL_RADIUS) * 1000.0
                    z_table_errs_mm.append(ez)
                    if sag_deg >= 3.0:
                        high_sag_z_errs_mm.append(ez)

            action, phase, stage = expert.act(env, perception=fusion, enc=enc)
            if phase == "policy" and pan_pol_start is None:
                pan_pol_start = float(env.goal[0])
            if nudge and not nudged and stage == "descend":
                # Lateral 4 cm nudge in ruler frame during descent (matches dagger_expert_eval nudge stress test)
                side = 1.0 if (i % 2 == 0) else -1.0
                delta_w = np.array([0.0, side * 0.04]) @ const["rot"]
                env.data.qpos[env.ball_q:env.ball_q + 2] += delta_w
                nudged = True
            res = env.step(action)
            if res is not None:
                outcome = res
                break

        if bowl_true is not None and fusion.bowl_cm is not None:
            bowl_errs_cm.append(math.hypot(fusion.bowl_cm[0] - bowl_true[0], fusion.bowl_cm[1] - bowl_true[1]))
        if outcome == "success" and pan_pol_start is not None:
            pan_drifts.append(abs(float(env.goal[0]) - pan_pol_start))
        outcomes.append(outcome)
        steps_list.append(t + 1)
        if (i + 1) % 8 == 0 or i + 1 == len(episodes):
            ok_so_far = sum(o == "success" for o in outcomes)
            print(f"[{i+1:2d}/{len(episodes)}] success {ok_so_far}/{i+1} ({ok_so_far/(i+1):.0%})  "
                  f"elapsed {time.time()-t0:.0f}s", flush=True)

    ok = np.array([o == "success" for o in outcomes])
    print(f"\n5c-A CLOSED-LOOP SIM GATE (seed={seed}, n={len(ok)}, augment={augment}, "
          f"hover_jitter_m={hover_jitter_m}, nudge={nudge}, midlift_spike={midlift_spike}): "
          f"success {ok.sum()}/{len(ok)} ({ok.mean():.0%}); median steps {np.median(steps_list):.0f}")
    if wrist_rel_errs_mm:
        print(f"  wrist rel_cup error: median {np.median(wrist_rel_errs_mm):.1f} mm, "
              f"p90 {np.percentile(wrist_rel_errs_mm, 90):.1f} mm")
    if z_table_errs_mm:
        print(f"  table ball_z error (all): median {np.median(z_table_errs_mm):.2f} mm, "
              f"p90 {np.percentile(z_table_errs_mm, 90):.2f} mm")
    if high_sag_z_errs_mm:
        print(f"  table ball_z error (sag >= 3 deg): median {np.median(high_sag_z_errs_mm):.2f} mm, "
              f"max {np.max(high_sag_z_errs_mm):.2f} mm")
    if c920_errs_cm:
        print(f"  C920 ball error: median {np.median(c920_errs_cm):.2f} cm, p90 {np.percentile(c920_errs_cm, 90):.2f} cm")
    if bowl_errs_cm:
        print(f"  C920 bowl error: median {np.median(bowl_errs_cm):.2f} cm, max {np.max(bowl_errs_cm):.2f} cm")
    if pan_drifts:
        print(f"  post-lift |pan_end - pan_pol0|: median {np.median(pan_drifts):.0f} counts, "
              f"p90 {np.percentile(pan_drifts, 90):.0f}, max {np.max(pan_drifts):.0f}")


if __name__ == "__main__":
    run_eval()
