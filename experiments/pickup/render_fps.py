"""Step 5c.2: CPU rendering throughput for the dual-camera student (the renderer's main budget risk). Sim only.

Per student step: one C920 frame (Step 4b's VisionScene: textures, clutter, bowl, lights) and one wrist-camera frame
(sim/wrist_camera.WRIST_CAMERA since 2026-11-22; the first numbers used the provisional candidate s2), housing
hidden. Each frame the arm's joints are jittered and the scene re-sampled
lightly (camera pose, no recompile), so nothing is cached. Measured: frames/s per process, then the paired
throughput of N processes in parallel (each its own OpenGL context).

Second part (added 2026-11-22): the same paired throughput with sim/pickup_scene.PickupScene (pickup model,
simplified visual meshes, near clip fixed) at the real cameras' sizes (C920 640x360, wrist 640x480), for a state from
the session-1 pre-grasp at (14, 0) with randomize() per pair.

Run from the repo root:  .venv/bin/python -m experiments.pickup.render_fps
"""

import time
from multiprocessing import Pool

import mujoco
import numpy as np

from sim.vision_scene import VisionScene
from sim.wrist_camera import WRIST_CAMERA, hide_housing, set_wrist_camera

SIZES = {"c920": ((640, 360), (224, 224)), "wrist": ((640, 480), (320, 240), (160, 120))}
FRAMES = 150
WORKERS = (1, 4, 8)
PAIR = ((224, 224), (320, 240))      # the paired setting timed in parallel (C920 for DINOv2, a small wrist CNN)


def _scene(seed):
    scene = VisionScene(seed=seed, width=640, height=360)
    m = scene.model
    set_wrist_camera(m, WRIST_CAMERA)
    option = hide_housing(m)
    return scene, option


def time_single(seed=0):
    scene, option = _scene(seed)
    m, d = scene.model, scene.data
    rng = np.random.default_rng(seed)
    q0 = d.qpos[:6].copy()
    out = {}
    for cam_label, sizes in SIZES.items():
        for w, h in sizes:
            r = mujoco.Renderer(m, h, w)
            cam = scene.cam if cam_label == "c920" else m.camera("wrist_cam").id
            t0 = time.perf_counter()
            for _ in range(FRAMES):
                d.qpos[:6] = q0 + rng.normal(size=6) * 0.03
                mujoco.mj_kinematics(m, d)
                mujoco.mj_camlight(m, d)
                r.update_scene(d, camera=cam, scene_option=option)
                r.render()
            out[f"{cam_label} {w}x{h}"] = FRAMES / (time.perf_counter() - t0)
            r.close()
    return out


def _pairs(args):
    seed, n = args
    scene, option = _scene(seed)
    m, d = scene.model, scene.data
    rng = np.random.default_rng(seed)
    q0 = d.qpos[:6].copy()
    (cw, ch), (ww, wh) = PAIR
    rc, rw = mujoco.Renderer(m, ch, cw), mujoco.Renderer(m, wh, ww)
    wrist = m.camera("wrist_cam").id
    t0 = time.perf_counter()
    for _ in range(n):
        d.qpos[:6] = q0 + rng.normal(size=6) * 0.03
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        rc.update_scene(d, camera=scene.cam, scene_option=option)
        rc.render()
        rw.update_scene(d, camera=wrist, scene_option=option)
        rw.render()
    return time.perf_counter() - t0


def _pickup_pairs(args):
    from sim.pickup_scene import PickupScene
    from sim.throw_model import BALL_RADIUS, counts_to_angles
    from sim.vision_scene import cm_to_world
    seed, n = args
    scene = PickupScene(seed=seed)
    q = np.zeros(scene.nq_state)
    q[:6] = counts_to_angles({1: 1375, 2: 1814, 3: 2615, 4: 2827, 5: 1948, 6: 2600}, calibrated=True)
    xy = cm_to_world(14.0, 0.0)
    q[scene.ball_q:scene.ball_q + 7] = [xy[0], xy[1], BALL_RADIUS, 1, 0, 0, 0]
    rng = np.random.default_rng(seed)
    t_render = 0.0
    for _ in range(n):
        q[:6] += rng.normal(size=6) * 0.002
        scene.set_state(q)
        scene.randomize(rng)                     # not timed: done once per episode in training, not per step
        t0 = time.perf_counter()
        scene.render_pair()
        t_render += time.perf_counter() - t0
    return t_render


def main():
    single = time_single()
    print("Single process, frames/s:")
    for k, v in single.items():
        print(f"  {k}: {v:.0f}")
    print(f"\nPaired (C920 {PAIR[0][0]}x{PAIR[0][1]} + wrist {PAIR[1][0]}x{PAIR[1][1]}) in parallel:")
    for workers in WORKERS:
        with Pool(workers) as pool:
            loops = pool.map(_pairs, [(s, FRAMES) for s in range(workers)])
        # Render loops only (scene builds excluded); the slowest worker bounds the throughput (loops overlap).
        print(f"  {workers} processes: {workers * FRAMES / max(loops):.0f} pairs/s (slowest loop {max(loops):.1f} s)")
    print("\nPickupScene pairs (C920 640x360 + wrist 640x480, render_pair only) in parallel:")
    for workers in WORKERS:
        with Pool(workers) as pool:
            loops = pool.map(_pickup_pairs, [(s, FRAMES) for s in range(workers)])
        print(f"  {workers} processes: {workers * FRAMES / max(loops):.0f} pairs/s (slowest render total {max(loops):.1f} s)")


if __name__ == "__main__":
    main()
