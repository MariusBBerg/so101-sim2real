"""Step 5c-A: render paired C920 + wrist perception dataset (outputs/pickup_perception_v1). Sim only.

Each shard builds one PickupScene (unique textures/bowl shape) and renders FRAMES_PER_SCENE paired frames:
  - 45% real PickupExpert rollout states (clean + noise_0.3 + nudge, full dynamics & hidden lift sag)
  - 30% near-cup / descent / pre-grasp / lifted perturbed states (ball 0-15 cm around cup or seated; 10% no ball)
  - 25% high-pose states (P2 or v7_start + jitter, ball anywhere in 6-32 cm x +-45 deg; 15% no ball)

Saves atomic shards: outputs/pickup_perception_v1/{train,val}/shard_<seed>.npz containing C920 448x252 JPEGs,
wrist 320x240 JPEGs, and exact ground-truth labels (ball_cm, ball_c920_vis, bowl_cm, bowl_c920_vis, ball_cup_m,
ball_wrist_vis, qpos_enc, lift_deg).

Run from repo root:  .venv/bin/python -m experiments.pickup.perception_data
"""

import math
import multiprocessing as mp
import time
import warnings

import cv2
import mujoco
import numpy as np

import config
from sim.pickup_cpu import PickupCPU, counts_to_q
from sim.pickup_env_mjx import (
    ACCELERATION, BALL_BIAS_M, BALL_ROLL, BALL_SLIDE, DELAY_TICKS, JAW_FRICTION, JOINT_FRICTION,
    LIFT_OFFSET_DEG, START_JITTER, START_POSE, TORQUE_SCALE, ZONE_ANGLE_DEG, ZONE_X_CM,
)
from sim.pickup_expert import PickupExpert
from sim.pickup_ik import pregrasp_table
from sim.pickup_model import ball_rest_in_cup, build_pickup_model
from sim.pickup_safety import count_ranges, torque_limit_nm
from sim.throw_cup import CUP_BODY
from sim.throw_frame import ruler_heading
from sim.throw_model import BALL_RADIUS
from sim.vision_model import HEIGHT as C920_H, WIDTH as C920_W
from sim.vision_scene import cm_to_world

warnings.filterwarnings("ignore", message=".*coplanar face.*")

POLICY = str(config.ROOT / "policies" / "gpu_pickup" / "run8_final.pkl")
WRIST_W, WRIST_H = 320, 240
FRAMES_PER_SCENE = 400
SPLITS = {"train": range(0, 120), "val": range(10_000, 10_010)}
JPEG_QUALITY = 90
WORKERS = 8
OUT = config.ROOT / "outputs" / "pickup_perception_v1"

V7_START = np.array([1381, 1168, 2507, 2800, 2048, 3200], float)

_W = {}


def build_const():
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    ranges = count_ranges()
    low = np.array([ranges[m][0] for m in range(1, 7)], float)
    high = np.array([ranges[m][1] for m in range(1, 7)], float)
    return {
        "low": low,
        "high": high,
        "max_delta": np.asarray(config.PICKUP_MAX_DELTA_COUNTS, float),
        "torque_max": float(torque_limit_nm()),
        "rest": np.asarray(ball_rest_in_cup(), float),
        "axis": np.asarray(axis, float),
        "rot": np.array([[c, s], [-s, c]]),
        "table": pregrasp_table(),
    }


def sample_draw(rng, const):
    """Pure-numpy episode draw matching PickupMJX.sample_episode (zero JAX overhead in workers)."""
    x_cm = rng.uniform(*ZONE_X_CM)
    ang = math.radians(rng.uniform(-ZONE_ANGLE_DEG, ZONE_ANGLE_DEG))
    r = x_cm / 100.0 + config.THROW_F3_EDGE_X - const["axis"][0]
    ruler_xy = const["axis"] + r * np.array([math.cos(ang), math.sin(ang)])
    ball_xy = (ruler_xy - const["axis"]) @ const["rot"] + const["axis"]
    start = np.clip(np.array(START_POSE, float) + rng.uniform(-1, 1, 6) * np.array(START_JITTER, float),
                    const["low"], const["high"])
    return {
        "start": start,
        "ball_xy": ball_xy,
        "lift_offset": math.radians(rng.uniform(*LIFT_OFFSET_DEG)),
        "jaw_friction": rng.uniform(*JAW_FRICTION),
        "ball_slide": rng.uniform(*BALL_SLIDE),
        "ball_roll": rng.uniform(*BALL_ROLL),
        "joint_friction": rng.uniform(*JOINT_FRICTION, size=6),
        "acceleration": rng.uniform(*ACCELERATION),
        "torque_scale": rng.uniform(*TORQUE_SCALE),
        "delay_ticks": int(rng.integers(DELAY_TICKS[0], DELAY_TICKS[1] + 1)),
        "ball_bias": rng.normal(0.0, BALL_BIAS_M, size=2),
    }


def _ball_vis(model, data, renderer, ball_geom, camera, scene_option):
    """Exact (visible_share = visible * in_frame) of the ball using a small segmentation renderer."""
    c = model.camera(camera).id
    h, w = renderer.height, renderer.width
    rot = data.cam_xmat[c].reshape(3, 3)
    rel = rot.T @ (data.geom_xpos[ball_geom] - data.cam_xpos[c])
    depth = -rel[2]
    if depth <= BALL_RADIUS:
        return 0.0
    f = h / 2.0 / math.tan(math.radians(model.cam_fovy[c]) / 2.0)
    u, v = w / 2.0 + f * rel[0] / depth, h / 2.0 - f * rel[1] / depth
    r = f * BALL_RADIUS / math.sqrt(max(depth ** 2 - BALL_RADIUS ** 2, 1e-12))
    if u + r < 0 or u - r >= w or v + r < 0 or v - r >= h:
        return 0.0
    yy, xx = np.mgrid[0:h, 0:w]
    disk_in = int(((xx - u) ** 2 + (yy - v) ** 2 <= r * r).sum())
    if disk_in == 0:
        return 0.0
    in_frame = min(disk_in / (math.pi * r * r), 1.0)
    renderer.update_scene(data, camera=camera, scene_option=scene_option)
    seen = int((renderer.render()[:, :, 0] == ball_geom).sum())
    return min(seen / disk_in, 1.0) * in_frame


def _init_worker(const):
    _W["const"] = const
    _W["env"] = PickupCPU(const, cup="coarse")
    _W["expert"] = PickupExpert(POLICY, const)


def _collect_rollout_states(rng, n_target):
    """Run short PickupExpert rollouts (clean, noise_0.3, nudge) to harvest realistic contact/pinch/lift qpos."""
    env, expert, const = _W["env"], _W["expert"], _W["const"]
    states = []
    attempts = 0
    while len(states) < n_target and attempts < 12:
        attempts += 1
        draw = sample_draw(rng, const)
        env.reset(draw, int(rng.integers(0, 1_000_000)))
        expert.reset()
        env.end_on_knock = False
        mode = rng.choice(["clean", "noise", "nudge"], p=[0.45, 0.30, 0.25])
        nudged = False
        ep_states = []
        for t in range(180):
            action, phase, stage = expert.act(env)
            if mode == "nudge" and phase == "policy" and not nudged:
                nudged = True
                ang = rng.uniform(0, 2 * math.pi)
                dist = rng.uniform(0.04, 0.09)
                env.data.qpos[env.ball_q:env.ball_q + 2] += dist * np.array([math.cos(ang), math.sin(ang)])
                env.data.qvel[env.ball_v:env.ball_v + 6] = 0
                mujoco.mj_forward(env.model, env.data)
                action, phase, stage = expert.act(env)
            if mode == "noise":
                action = np.clip(action + rng.normal(size=6) * 0.25, -1, 1)
            # Oversample policy/close/descend frames relative to long hover cruises
            keep_p = 0.70 if (phase == "policy" or stage in ("close", "descend", "retreat")) else 0.20
            if rng.random() < keep_p:
                q_enc = env.data.qpos[:6].copy()
                q_enc[1] -= env.lift
                ep_states.append((env.data.qpos[:env.ball_q + 7].copy(), q_enc, math.degrees(env.lift)))
            res = env.step(action)
            if res == "success":
                break
        if ep_states:
            take = min(len(ep_states), max(1, n_target - len(states)))
            idxs = rng.choice(len(ep_states), size=take, replace=False)
            for i in idxs:
                states.append(ep_states[int(i)])
    return states[:n_target]


def _sample_perturbed_near_cup(rng, const, kin_model, kin_data, cup_id, n_target):
    """Arm near pregrasp/descend/hover/lifted with random jaw & ball 0-15 cm around cup (or seated, or absent)."""
    table = const["table"]
    states = []
    for _ in range(n_target):
        idx = int(rng.integers(0, len(table["poses"])))
        pose = table["poses"][idx].copy()
        hov = table["hovers"][idx].copy()
        pan_shift = rng.uniform(-450, 450)
        pose[0] += pan_shift
        hov[0] += pan_shift
        alpha = float(rng.choice([0.0, rng.uniform(0.0, 1.0), 1.0], p=[0.40, 0.35, 0.25]))
        arm = (1.0 - alpha) * pose + alpha * hov
        arm[:5] += rng.normal(0, [35, 30, 30, 30, 60])
        arm[5] = rng.uniform(const["low"][5], const["high"][5])
        arm = np.clip(arm, const["low"], const["high"])
        lift_deg = float(rng.uniform(*LIFT_OFFSET_DEG))
        q = counts_to_q(arm, math.radians(lift_deg))
        q_enc = counts_to_q(arm, 0.0)
        kin_data.qpos[:6] = q
        mujoco.mj_kinematics(kin_model, kin_data)
        cr = kin_data.xmat[cup_id].reshape(3, 3)
        seat = kin_data.xpos[cup_id] + cr @ const["rest"]

        qpos = np.zeros(13)
        qpos[:6] = q
        qpos[9:13] = [1, 0, 0, 0]
        r_draw = rng.random()
        if r_draw < 0.10:
            # No ball (negative sample for ball_vis)
            qpos[6:9] = [0.0, 0.0, -5.0]
        elif r_draw < 0.28:
            # Ball seated or pinched in/near cup (3D around seat)
            rel = rng.normal(0, [0.012, 0.010, 0.015])
            ball_3d = seat + cr @ rel
            ball_3d[2] = max(ball_3d[2], BALL_RADIUS)
            qpos[6:9] = ball_3d
        else:
            # Ball on table around cup opening (0-16 cm)
            rad = rng.uniform(0.0, 0.16) ** 1.3 * 0.16 ** (-0.3)  # denser close to cup
            ang = rng.uniform(0, 2 * math.pi)
            xy = seat[:2] + rad * np.array([math.cos(ang), math.sin(ang)])
            qpos[6:9] = [xy[0], xy[1], BALL_RADIUS]
        states.append((qpos, q_enc, lift_deg))
    return states


def _sample_high_poses(rng, const, n_target):
    """P2 or v7_start + jitter, ball anywhere in extended pickup zone (6-32 cm x +-45 deg) or absent."""
    states = []
    for _ in range(n_target):
        base = np.array(START_POSE, float) if rng.random() < 0.65 else V7_START.copy()
        arm = np.clip(base + rng.uniform(-1, 1, 6) * np.array([150, 80, 80, 80, 150, 0]), const["low"], const["high"])
        lift_deg = float(rng.uniform(*LIFT_OFFSET_DEG))
        q = counts_to_q(arm, math.radians(lift_deg))
        q_enc = counts_to_q(arm, 0.0)
        qpos = np.zeros(13)
        qpos[:6] = q
        qpos[9:13] = [1, 0, 0, 0]
        if rng.random() < 0.15:
            qpos[6:9] = [0.0, 0.0, -5.0]
        else:
            x_cm = rng.uniform(6.0, 32.0)
            ang = math.radians(rng.uniform(-45.0, 45.0))
            r = x_cm / 100.0 + config.THROW_F3_EDGE_X - const["axis"][0]
            ruler_xy = const["axis"] + r * np.array([math.cos(ang), math.sin(ang)])
            ball_xy = (ruler_xy - const["axis"]) @ const["rot"] + const["axis"]
            qpos[6:9] = [ball_xy[0], ball_xy[1], BALL_RADIUS]
        states.append((qpos, q_enc, lift_deg))
    return states


def _shard(job):
    split, seed, out, backdrop_p = job if len(job) == 4 else (*job, OUT, 0.0)
    path = out / split / f"shard_{seed}.npz"
    if path.exists():
        return str(path)
    from sim.pickup_scene import PickupScene

    const = _W["const"]
    rng = np.random.default_rng(seed * 997 + 13)
    scene = PickupScene(seed=seed, c920_size=(C920_W, C920_H), wrist_size=(WRIST_W, WRIST_H),
                        bright_backdrop_p=backdrop_p)
    m, d = scene.model, scene.data
    cup_id = m.body(CUP_BODY).id

    c920_seg = mujoco.Renderer(m, 63, 112)
    c920_seg.enable_segmentation_rendering()
    wrist_seg = mujoco.Renderer(m, 60, 80)
    wrist_seg.enable_segmentation_rendering()

    n_roll = int(FRAMES_PER_SCENE * 0.45)
    n_near = int(FRAMES_PER_SCENE * 0.30)
    n_high = FRAMES_PER_SCENE - n_roll - n_near
    kin_data = mujoco.MjData(m)
    samples = (
        _collect_rollout_states(rng, n_roll)
        + _sample_perturbed_near_cup(rng, const, m, kin_data, cup_id, n_near)
        + _sample_high_poses(rng, const, n_high)
    )
    rng.shuffle(samples)

    c920_jpegs, wrist_jpegs = [], []
    ball_cm_arr, ball_c920_vis = [], []
    bowl_cm_arr, bowl_c920_vis = [], []
    ball_cup_m_arr, ball_wrist_vis = [], []
    qpos_enc_arr, lift_deg_arr = [], []

    for qpos, q_enc, lift_deg in samples:
        scene.set_state(qpos)
        bowl_cm, *_ = scene.randomize(rng)
        c920_rgb, wrist_rgb = scene.render_pair()

        # Exact occlusion-aware visibility for both cameras
        ball_present = qpos[8] > -1.0
        bv_c920 = _ball_vis(m, d, c920_seg, scene.ball_geom, "c920", scene.c920_option) if ball_present else 0.0
        bv_wrist = _ball_vis(m, d, wrist_seg, scene.ball_geom, "wrist_cam", scene.wrist_option) if ball_present else 0.0
        rv_c920 = float(scene.bowl_visible_share(bowl_cm)) if bowl_cm is not None else 0.0

        cr = d.xmat[cup_id].reshape(3, 3)
        seat = d.xpos[cup_id] + cr @ const["rest"]
        rel_cup = cr.T @ (d.xpos[m.body("ball").id] - seat) if ball_present else np.full(3, np.nan)
        bcm = scene._cm(d.xpos[m.body("ball").id][:2]) if ball_present else (np.nan, np.nan)

        _, c_enc = cv2.imencode(".jpg", cv2.cvtColor(c920_rgb, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        _, w_enc = cv2.imencode(".jpg", cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        c920_jpegs.append(c_enc.ravel())
        wrist_jpegs.append(w_enc.ravel())
        ball_cm_arr.append(bcm)
        ball_c920_vis.append(bv_c920)
        bowl_cm_arr.append(bowl_cm if bowl_cm is not None else (np.nan, np.nan))
        bowl_c920_vis.append(rv_c920)
        ball_cup_m_arr.append(rel_cup)
        ball_wrist_vis.append(bv_wrist)
        qpos_enc_arr.append(q_enc)
        lift_deg_arr.append(lift_deg)

    c_off = np.cumsum([0] + [len(j) for j in c920_jpegs])
    w_off = np.cumsum([0] + [len(j) for j in wrist_jpegs])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        c920_jpeg=np.concatenate(c920_jpegs), c920_offsets=c_off,
        wrist_jpeg=np.concatenate(wrist_jpegs), wrist_offsets=w_off,
        ball_cm=np.array(ball_cm_arr, np.float32),
        ball_c920_vis=np.array(ball_c920_vis, np.float32),
        bowl_cm=np.array(bowl_cm_arr, np.float32),
        bowl_c920_vis=np.array(bowl_c920_vis, np.float32),
        ball_cup_m=np.array(ball_cup_m_arr, np.float32),
        ball_wrist_vis=np.array(ball_wrist_vis, np.float32),
        qpos_enc=np.array(qpos_enc_arr, np.float32),
        lift_deg=np.array(lift_deg_arr, np.float32),
    )
    tmp.rename(path)
    return str(path)


def main(out=OUT, splits=SPLITS, backdrop_p=0.0):
    """backdrop_p > 0: sim/pickup_scene's bright backdrop panels (Step 6 wrist.pt v3, experiments/rl_pickup/
    wrist_v3_data.py); the defaults reproduce v1."""
    t0 = time.time()
    for split in splits:
        (out / split).mkdir(parents=True, exist_ok=True)
    const = build_const()
    jobs = [(split, seed, out, backdrop_p) for split, seeds in splits.items() for seed in seeds]
    print(f"Rendering {len(jobs)} shards x {FRAMES_PER_SCENE} = {len(jobs) * FRAMES_PER_SCENE} paired frames "
          f"into {out} ({WORKERS} workers, backdrop_p {backdrop_p})...", flush=True)
    with mp.Pool(WORKERS, initializer=_init_worker, initargs=(const,), maxtasksperchild=15) as pool:
        for n, path in enumerate(pool.imap_unordered(_shard, jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                elapsed = time.time() - t0
                fps = n * FRAMES_PER_SCENE / max(elapsed, 1e-6)
                print(f"{n}/{len(jobs)} shards ({elapsed:.0f} s, {fps:.0f} pairs/s) latest={path}", flush=True)


if __name__ == "__main__":
    main()
