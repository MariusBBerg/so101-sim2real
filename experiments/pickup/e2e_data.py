"""Step 5c-B: collect episodes for the end-to-end student (round 0 = expert rollouts, rounds 1+ = DAgger). Sim only.

Every episode starts at v7_start + jitter (sim/pickup_e2e.sample_v7_draw), native MuJoCo FINE cup, the env's full
randomization (friction, servo, torque, delay, hidden lift sag -1..+4.5 deg, ball observation bias), a fresh
PickupScene draw (textures, lights, clutter, C920 pose, wrist-camera mount jitter +-4 mm / +-3 deg).

Per 30 Hz step it stores what the student sees (the wrist frame as a 160x120 JPEG, un-augmented: augmentation is
drawn again at training time; the C920 input stream from the frozen c920.pt; the proprio vector) and the labels
(PickupExpert's action for the visited state, done, ball in the physical cup frame, wrist visibility, ball cm).

Who drives:
- round 0: the expert. Modes: clean 55 %, action noise 25 % (sigma 0.1-0.3, the label stays the clean action),
  lateral nudge 20 % (the ball moved 3-5 cm sideways at the first descend step).
- round r >= 1 (DAgger): the student checkpoint STUDENT[r] acts; each step the expert's action is executed instead
  with probability BETA[r]. The student sees harshly augmented frames (augment_wrist_e2e, flare bursts while lifted)
  in HARSH_SHARE of its episodes, and its C920 input from augmented C920 frames there. The expert labels every
  visited state. Nudges as in round 0.

Seeds: rounds use SEEDS[r] (disjoint from the evaluation seeds 900 / 1900 / 2900 and their +i ranges).
Output: outputs/pickup_e2e/round<r>/shard_<k>.npz.

Run from the repo root:  .venv/bin/python -m experiments.pickup.e2e_data
(settings: ROUND below; the student checkpoint for round r >= 1 is STUDENT[r])
"""

import math
import multiprocessing as mp
import time
import warnings

import cv2
import mujoco
import numpy as np

import config
from experiments.pickup.perception_data import _ball_vis, build_const
from sim.image_augment import augment_c920, augment_wrist_e2e
from sim.pickup_e2e import PHASES, Proprio, c920_input, done_label, sample_v7_draw
from sim.pickup_vision import WRIST_H, WRIST_W

warnings.filterwarnings("ignore", message=".*coplanar face.*")
warnings.filterwarnings("ignore", message=".*xFormers.*")

ROUND = 0
EPISODES = {0: 720, 1: 400, 2: 400, 3: 500, 4: 500, 5: 500}
SEEDS = {0: 110_000, 1: 120_000, 2: 130_000, 3: 140_000, 4: 150_000, 5: 160_000}
BETA = {1: 0.3, 2: 0.1, 3: 0.3, 4: 0.1, 5: 0.1}
# Rounds 1-2: the expert's hidden hover_reached flag gave contradictory labels on student states (LAB_NOTES 2026-11-23);
# they are kept on disk but not trained on. Rounds 3-4 relabel with PickupExpert(dagger_labels=True), starting from
# student_r1b (prev_action input removed after the copycat finding).
STUDENT = {1: config.POLICY_DIR / "pickup_e2e" / "student_r0.pt", 2: config.POLICY_DIR / "pickup_e2e" / "student_r1b.pt",
           3: config.POLICY_DIR / "pickup_e2e" / "student_r1b.pt", 4: config.POLICY_DIR / "pickup_e2e" / "student_r3.pt",
           5: config.POLICY_DIR / "pickup_e2e" / "student_r4.pt"}
DAGGER_LABELS = {0: False, 1: False, 2: False, 3: True, 4: True, 5: True}
# Round 5: more and later shoves (r3 recovered from only 4/16 nudges on validation seed 3900): half the episodes,
# triggered when the cup's seat first comes within NUDGE_ABOVE_M (drawn 3-8 cm) above the ball, 3-5 cm sideways.
MODE_P = {r: (0.55, 0.25, 0.20) for r in range(5)}
MODE_P[5] = (0.35, 0.15, 0.50)
GEOMETRIC_NUDGE = {5}
HARSH_SHARE = 0.5
EPISODES_PER_SHARD = 8
MAX_STEPS = 300
WORKERS = 10
JPEG_QUALITY = 95
C920_EVERY = (3, 8)            # per-episode C920 refresh interval (steps), uniform
C920_AUG_P = 0.5               # share of episodes with augment_c920 on the C920 frames (labels unchanged)
OUT = config.ROOT / "outputs" / "pickup_e2e"
POLICY = str(config.ROOT / "policies" / "gpu_pickup" / "run8_final.pkl")
C920_CKPT = config.POLICY_DIR / "pickup_vision" / "c920.pt"

_W = {}


def _init(const, round_):
    warnings.filterwarnings("ignore", message=".*xFormers.*")
    import torch
    torch.set_num_threads(1)
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_expert import PickupExpert
    from sim.pickup_vision import C920PickupEstimator
    env = PickupCPU(const, "fine")
    _W.update(const=const, env=env, expert=PickupExpert(POLICY, const, dagger_labels=DAGGER_LABELS[round_]),
              proprio=Proprio(env.model),
              c920=C920PickupEstimator(C920_CKPT, device="cpu"), round=round_)
    if round_ >= 1:
        from sim.pickup_e2e import E2EPolicy
        _W["student"] = E2EPolicy(STUDENT[round_], device="cpu")


def _nudge_sideways(env, rng):
    """Move the resting ball 3-5 cm sideways (ruler y) and re-anchor the knock-away reference."""
    side = 1.0 if rng.random() < 0.5 else -1.0
    delta = np.array([0.0, side * rng.uniform(0.03, 0.05)]) @ env.rot
    env.data.qpos[env.ball_q:env.ball_q + 2] += delta
    env.data.qvel[env.ball_v:env.ball_v + 6] = 0
    mujoco.mj_forward(env.model, env.data)
    env.ball0 = env.data.xpos[env.ball][:2].copy()


def run_episode(scene, segs, rng, draw, seed):
    W = _W
    env, expert, proprio, c920_est, const = W["env"], W["expert"], W["proprio"], W["c920"], W["const"]
    student = W.get("student")
    round_ = W["round"]
    env.reset(draw, seed)
    expert.reset()
    env.end_on_knock = False
    scene.set_state(env.data.qpos)
    scene.randomize(rng)
    m, d = scene.model, scene.data
    wrist_cam = m.camera("wrist_cam").id
    mode = rng.choice(["clean", "noise", "nudge"], p=list(MODE_P[round_]))
    nudge_above = rng.uniform(0.03, 0.08)
    noise_sigma = rng.uniform(0.1, 0.3)
    c920_every = int(rng.integers(C920_EVERY[0], C920_EVERY[1] + 1))
    c920_aug = rng.random() < C920_AUG_P
    harsh = student is not None and rng.random() < HARSH_SHARE
    if student is not None:
        student.reset()
    burst, burst_left = None, 0
    nudged = False
    c920_out, age = None, 0
    rec = {k: [] for k in ("wrist", "c920", "prop", "action", "done", "ball_cup", "wrist_vis", "ball_cm", "cam_up",
                           "cup_z", "phase", "student")}
    outcome = "timeout"
    for t in range(MAX_STEPS):
        scene.set_state(env.data.qpos)
        if t % c920_every == 0:
            c_rgb, w_rgb = scene.render_pair()
            if c920_aug:
                c_rgb = augment_c920(c_rgb, rng)
            c920_out, age = c920_est(c_rgb, order="rgb"), 0
        else:
            scene.wrist_renderer.update_scene(d, camera=wrist_cam, scene_option=scene.wrist_option)
            w_rgb = scene.wrist_renderer.render()
            age += 1
        small = cv2.resize(w_rgb, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        cam_up = float(-d.cam_xmat[wrist_cam].reshape(3, 3)[2, 2])     # optical axis = -z of the camera frame
        c_in = c920_input(c920_out, age)
        prop = proprio(env.encoders(), env.data.qvel[:6], env.goal, env.prev_action)

        a_exp, phase, stage = expert.act(env)
        in_cup, _, tilt, height = env.ball_in_cup()
        cr = env.data.xmat[env.cup].reshape(3, 3)
        seat = env.data.xpos[env.cup] + cr @ const["rest"]
        ball = env.data.xpos[env.ball]
        cup_z = float(env.data.xpos[env.cup][2])

        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        rec["wrist"].append(jpg.ravel())
        rec["c920"].append(c_in)
        rec["prop"].append(prop)
        rec["action"].append(np.clip(a_exp, -1, 1).astype(np.float32))
        rec["done"].append(done_label(in_cup, height, tilt, env.goal[5]))
        rec["ball_cup"].append((cr.T @ (ball - seat)).astype(np.float32))
        rec["wrist_vis"].append(_ball_vis(m, d, segs, scene.ball_geom, "wrist_cam", scene.wrist_option))
        rec["ball_cm"].append(np.array(scene._cm(ball[:2]), np.float32))
        rec["cam_up"].append(cam_up)
        rec["cup_z"].append(cup_z)
        rec["phase"].append(PHASES.index(stage) if stage in PHASES else PHASES.index(phase) if phase in PHASES else 4)

        action = a_exp
        used_student = False
        if student is not None:
            s_frame = small
            if harsh:
                if burst_left == 0 and cup_z > 0.08 and rng.random() < 0.03:
                    burst = {"kind": ("flare", "white", "black", "blur")[int(rng.choice(4, p=[0.45, 0.2, 0.2, 0.15]))],
                             "cx": float(rng.uniform(0.15, 0.85)), "cy": float(rng.uniform(0.05, 0.7))}
                    burst_left = int(rng.integers(2, 7))
                s_frame = augment_wrist_e2e(small, rng, cam_up=cam_up, burst=burst if burst_left > 0 else None)
                burst_left = max(0, burst_left - 1)
            a_stu, _, _ = student.step(s_frame, c_in, prop)
            if rng.random() >= BETA[round_]:
                action, used_student = a_stu, True
        elif mode == "noise":
            action = np.clip(a_exp + rng.normal(size=6) * noise_sigma, -1, 1)
        rec["student"].append(used_student)

        if mode == "nudge" and not nudged:
            if round_ in GEOMETRIC_NUDGE:
                near = (ball[2] < 0.025 and 0.0 < seat[2] - ball[2] < nudge_above
                        and np.linalg.norm(seat[:2] - ball[:2]) < 0.05)
            else:
                near = stage == "descend"
            if near:
                _nudge_sideways(env, rng)
                nudged = True
        res = env.step(action)
        if res == "success":
            outcome = res
            break
    return rec, {"outcome": outcome, "steps": t + 1, "mode": str(mode), "harsh": bool(harsh)}


def _shard(job):
    round_, k, n_eps, out = job
    path = out / f"round{round_}" / f"shard_{k:04d}.npz"
    if path.exists():
        return str(path), []
    from sim.pickup_scene import PickupScene
    from sim.vision_model import HEIGHT as C920_H, WIDTH as C920_W
    seed = SEEDS[round_] + k * 100
    rng = np.random.default_rng(seed)
    scene = PickupScene(seed=seed, c920_size=(C920_W, C920_H), wrist_size=(320, 240))
    segs = mujoco.Renderer(scene.model, 60, 80)
    segs.enable_segmentation_rendering()
    eps, infos = [], []
    for e in range(n_eps):
        draw = sample_v7_draw(rng, _W["const"])
        rec, info = run_episode(scene, segs, rng, draw, seed + e)
        eps.append(rec)
        infos.append(info)
    lengths = [len(r["prop"]) for r in eps]
    jpegs = [j for r in eps for j in r["wrist"]]
    offsets = np.cumsum([0] + [len(j) for j in jpegs])
    arrays = {"wrist_jpeg": np.concatenate(jpegs), "wrist_offsets": offsets, "ep_lengths": np.array(lengths),
              "ep_success": np.array([i["outcome"] == "success" for i in infos])}
    for key, dtype in (("c920", np.float32), ("prop", np.float32), ("action", np.float32), ("done", np.uint8),
                       ("ball_cup", np.float32), ("wrist_vis", np.float32), ("ball_cm", np.float32),
                       ("cam_up", np.float32), ("cup_z", np.float32), ("phase", np.int8), ("student", np.uint8)):
        arrays[key] = np.concatenate([np.asarray(r[key], dtype) for r in eps])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.rename(path)
    return str(path), infos


def main(round_=ROUND, out=OUT):
    t0 = time.time()
    (out / f"round{round_}").mkdir(parents=True, exist_ok=True)
    const = build_const()
    n = EPISODES[round_]
    jobs = [(round_, k, EPISODES_PER_SHARD, out) for k in range(math.ceil(n / EPISODES_PER_SHARD))]
    print(f"Round {round_}: {len(jobs)} shards x {EPISODES_PER_SHARD} episodes "
          f"({'expert' if round_ == 0 else f'DAgger student {STUDENT[round_].name}, beta {BETA[round_]}'}), "
          f"{WORKERS} workers -> {out / f'round{round_}'}", flush=True)
    all_infos = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(WORKERS, initializer=_init, initargs=(const, round_), maxtasksperchild=4) as pool:
        for i, (path, infos) in enumerate(pool.imap_unordered(_shard, jobs), 1):
            all_infos += infos
            if i % 5 == 0 or i == len(jobs):
                ok = sum(x["outcome"] == "success" for x in all_infos)
                print(f"  {i}/{len(jobs)} shards, {time.time() - t0:.0f} s; episodes {len(all_infos)}, "
                      f"success {ok}/{len(all_infos)}, steps {sum(x['steps'] for x in all_infos)}", flush=True)
    for mode in ("clean", "noise", "nudge"):
        sub = [x for x in all_infos if x["mode"] == mode]
        if sub:
            print(f"  {mode:6s}: success {sum(x['outcome'] == 'success' for x in sub)}/{len(sub)}")
    if round_ >= 1:
        for harsh in (False, True):
            sub = [x for x in all_infos if x["harsh"] == harsh]
            if sub:
                print(f"  harsh={harsh}: success {sum(x['outcome'] == 'success' for x in sub)}/{len(sub)}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
