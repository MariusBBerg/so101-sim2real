"""Step 6.0: calibration data for the simulated sensors (sim/sensor_model.py). Sim only, read-only for the arm.

Expert episodes (PickupExpert, dagger_labels=True, privileged) from v7_start + jitter on the native MuJoCo FINE cup,
full randomization, a fresh PickupScene per shard (textures, lights, wrist-mount jitter). Modes as 5c-B round 0:
clean 55 % / action noise 25 % / lateral nudge 20 % (so off-path states are covered too).

Per 30 Hz step it stores the truth (ball in the cup seat frame, the ball's segmentation visibility, the ball in the
camera frame from sim/sensor_model.wrist_cam_frame) and the frozen wrist.pt output on (1) the clean render and (2) the
same frame through augment_wrist_e2e + flare / white / black / blur bursts while lifted (as eval_5cb_sim's harsh).
Every C920_EVERY steps: the frozen c920.pt output on the clean and the augmented C920 frame, with the truth.

Seeds: 170 000 + 100·shard (disjoint from 900 / 1900 / 2900 / 3900 / 4900 and the 5c-B rounds 110 000–160 000).
Output: outputs/rl_pickup/sensor_calib/shard_<k>.npz.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.sensor_calib_data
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

warnings.filterwarnings("ignore", message=".*coplanar face.*")
warnings.filterwarnings("ignore", message=".*xFormers.*")

SHARDS = 20
EPISODES_PER_SHARD = 8
SEED = 170_000
MAX_STEPS = 300
C920_EVERY = 5
MODE_P = (0.55, 0.25, 0.20)
WORKERS = 10
OUT = config.ROOT / "outputs" / "rl_pickup" / "sensor_calib"
POLICY = str(config.ROOT / "policies" / "gpu_pickup" / "run8_final.pkl")
WRIST_CKPT = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
C920_CKPT = config.POLICY_DIR / "pickup_vision" / "c920.pt"
BURST_KINDS = ("flare", "white", "black", "blur")
_W = {}


def _init(const):
    warnings.filterwarnings("ignore", message=".*xFormers.*")
    import torch
    torch.set_num_threads(1)
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_expert import PickupExpert
    from sim.pickup_vision import C920PickupEstimator, WristBallEstimator
    env = PickupCPU(const, "fine")
    _W.update(const=const, env=env, expert=PickupExpert(POLICY, const, dagger_labels=True),
              wrist=WristBallEstimator(WRIST_CKPT, device="cpu"), c920=C920PickupEstimator(C920_CKPT, device="cpu"))


def run_episode(scene, segs, rng, aug_rng, draw, seed):
    from experiments.pickup.e2e_data import _nudge_sideways
    from sim.image_augment import augment_c920, augment_wrist_e2e
    from sim.pickup_vision import WRIST_H, WRIST_W
    from sim.sensor_model import wrist_cam_frame
    env, expert, wrist, c920, const = _W["env"], _W["expert"], _W["wrist"], _W["c920"], _W["const"]
    env.reset(draw, seed)
    expert.reset()
    env.end_on_knock = False
    scene.set_state(env.data.qpos)
    scene.randomize(rng)
    d = scene.data
    cam = scene.wrist_cam
    mount = env.model.body("camera_mount").id
    mode = rng.choice(["clean", "noise", "nudge"], p=list(MODE_P))
    noise_sigma = rng.uniform(0.1, 0.3)
    burst, burst_left = None, 0
    nudged = False
    w, c = [], []
    for t in range(MAX_STEPS):
        scene.set_state(env.data.qpos)
        if t % C920_EVERY == 0:
            c_rgb, w_rgb = scene.render_pair()
        else:
            scene.wrist_renderer.update_scene(d, camera=cam, scene_option=scene.wrist_option)
            w_rgb = scene.wrist_renderer.render()
        small = cv2.resize(w_rgb, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        cam_up = float(-d.cam_xmat[cam].reshape(3, 3)[2, 2])
        cup_z = float(env.data.xpos[env.cup][2])
        if burst_left == 0 and cup_z > 0.08 and aug_rng.random() < 0.03:
            burst = {"kind": BURST_KINDS[int(aug_rng.choice(4, p=[0.45, 0.2, 0.2, 0.15]))],
                     "cx": float(aug_rng.uniform(0.15, 0.85)), "cy": float(aug_rng.uniform(0.05, 0.7))}
            burst_left = int(aug_rng.integers(2, 7))
        kind = BURST_KINDS.index(burst["kind"]) + 1 if burst_left > 0 else 0
        harsh = augment_wrist_e2e(small, aug_rng, cam_up=cam_up, burst=burst if burst_left > 0 else None)
        burst_left = max(0, burst_left - 1)
        rel_c, p_c = wrist(small, order="rgb")
        rel_h, p_h = wrist(harsh, order="rgb")

        a_exp, phase, stage = expert.act(env)
        cr = env.data.xmat[env.cup].reshape(3, 3)
        seat = env.data.xpos[env.cup] + cr @ const["rest"]
        ball = env.data.xpos[env.ball].copy()
        ball_cam = wrist_cam_frame(env.data.xpos[mount], env.data.xmat[mount].reshape(3, 3), ball)
        vis = _ball_vis(scene.model, d, segs, scene.ball_geom, "wrist_cam", scene.wrist_option)
        stage_i = ("hover", "descend", "close", "retreat", "policy").index(stage) if stage in (
            "hover", "descend", "close", "retreat") else 4
        w.append(np.r_[t, cr.T @ (ball - seat), vis, ball_cam, rel_c, p_c, rel_h, p_h, kind, cup_z, cam_up,
                       stage_i, ball[2]])
        if t % C920_EVERY == 0:
            o_c = c920(c_rgb, order="rgb")
            o_a = c920(augment_c920(c_rgb, aug_rng), order="rgb")
            truth = scene._cm(ball[:2])
            cup_over = float(np.linalg.norm(seat[:2] - ball[:2]))
            c.append(np.r_[t, truth, o_c["ball_cm"], o_c["ball_vis"], o_a["ball_cm"], o_a["ball_vis"], cup_over,
                           cup_z, stage_i, ball[2]])

        action = a_exp
        if mode == "noise":
            action = np.clip(a_exp + rng.normal(size=6) * noise_sigma, -1, 1)
        if mode == "nudge" and not nudged and stage == "descend":
            _nudge_sideways(env, rng)
            nudged = True
        if env.step(action) == "success":
            return np.array(w, np.float32), np.array(c, np.float32), "success", str(mode)
    return np.array(w, np.float32), np.array(c, np.float32), "timeout", str(mode)


WRIST_COLS = ("t", "bx", "by", "bz", "vis", "cx", "cy", "cz", "rx", "ry", "rz", "p", "hrx", "hry", "hrz", "hp",
              "burst", "cup_z", "cam_up", "stage", "ball_z")
C920_COLS = ("t", "tx", "ty", "ox", "oy", "op", "ax", "ay", "ap", "cup_over", "cup_z", "stage", "ball_z")


def _shard(k):
    path = OUT / f"shard_{k:04d}.npz"
    if path.exists():
        return str(path), []
    from sim.pickup_e2e import sample_v7_draw
    from sim.pickup_scene import PickupScene
    from sim.vision_model import HEIGHT as C920_H, WIDTH as C920_W
    seed = SEED + 100 * k
    rng, aug_rng = np.random.default_rng(seed), np.random.default_rng(seed + 50)
    scene = PickupScene(seed=seed, c920_size=(C920_W, C920_H), wrist_size=(320, 240))
    segs = mujoco.Renderer(scene.model, 60, 80)
    segs.enable_segmentation_rendering()
    ws, cs, infos = [], [], []
    for e in range(EPISODES_PER_SHARD):
        draw = sample_v7_draw(rng, _W["const"])
        w, c, outcome, mode = run_episode(scene, segs, rng, aug_rng, draw, seed + e)
        ws.append(np.c_[np.full(len(w), e), w])
        cs.append(np.c_[np.full(len(c), e), c])
        infos.append((outcome, mode))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, wrist=np.concatenate(ws), c920=np.concatenate(cs), wrist_cols=np.array(("ep",) + WRIST_COLS),
             c920_cols=np.array(("ep",) + C920_COLS), outcome=np.array([i[0] for i in infos]),
             mode=np.array([i[1] for i in infos]))
    tmp.rename(path)
    return str(path), infos


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    const = build_const()
    print(f"sensor calibration: {SHARDS} shards x {EPISODES_PER_SHARD} episodes, {WORKERS} workers -> {OUT}", flush=True)
    infos = []
    with mp.get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(const,), maxtasksperchild=4) as pool:
        for i, (path, inf) in enumerate(pool.imap_unordered(_shard, range(SHARDS)), 1):
            infos += inf
            print(f"  {i}/{SHARDS} shards, {time.time() - t0:.0f} s, success "
                  f"{sum(o == 'success' for o, _ in infos)}/{len(infos)}", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
