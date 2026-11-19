"""Render throws of a GPU-trained policy in the CPU env (sim/throw_env.py v4, cup, FINE cup) to mp4.

Simulation only (no arm). Deterministic policy (mean, clipped), one episode per target.
Overlays (not in the physics): red sphere = target on the table, grey boxes = tray walls and handle.
Frames every FRAME_TICKS physics ticks (1 ms each), written at FPS (default: 2x slow motion).

Run:  .venv/bin/python -m experiments.gpu.render_throw policies/gpu_throw/probe_3.3M/seed0.npz 29,33,37
Output: outputs/throw_videos/<policy name>_<target cm>cm.mp4
"""

import math
import pathlib
import subprocess
import sys
import warnings

import cv2
import mujoco
import numpy as np

import config

warnings.filterwarnings("ignore", message=".*coplanar face.*")
FRAME_TICKS = 10
FPS = 50                      # 100 frames per sim second -> 2x slow motion
SIZE = (720, 1280)
OUT = config.ROOT / "outputs" / "throw_videos"


def ruler_to_world(x, y):
    from sim.throw_frame import ruler_heading
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    p = np.array([x, y]) - axis
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]]) + axis


def add_box(scene, centre, half, rgba, heading):
    if scene.ngeom >= scene.maxgeom:
        return
    mat = np.array([[math.cos(heading), -math.sin(heading), 0], [math.sin(heading), math.cos(heading), 0], [0, 0, 1]])
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(half, float),
                        np.asarray(centre, float), mat.ravel(), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def overlays(scene, target_x):
    from sim.throw_frame import ruler_heading
    _, heading = ruler_heading()
    rim, half_w = config.THROW_F3_TRAY_RIM_M, config.THROW_F3_TRAY_HALF_WIDTH
    near, far = config.THROW_F3_TRAY_X
    handle = getattr(config, "THROW_F3_TRAY_HANDLE_X", near)
    grey = (0.6, 0.6, 0.6, 0.35)
    for x in (near, far):                                   # end walls
        add_box(scene, [*ruler_to_world(x, 0), rim / 2], [0.002, half_w, rim / 2], grey, heading)
    for y in (-half_w, half_w):                             # side walls
        add_box(scene, [*ruler_to_world((near + far) / 2, y), rim / 2], [(far - near) / 2, 0.002, rim / 2], grey, heading)
    if handle < near:
        add_box(scene, [*ruler_to_world((handle + near) / 2, 0), rim / 2], [(near - handle) / 2, half_w, rim / 2],
                (0.5, 0.5, 0.5, 0.25), heading)
    if scene.ngeom < scene.maxgeom:
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.012, 0, 0]),
                            np.array([*ruler_to_world(target_x, 0), 0.002]), np.eye(3).ravel(),
                            np.array([1, 0, 0, 0.9], np.float32))
        scene.ngeom += 1


def render(policy_path, target_cm, seed=1234):
    from experiments.gpu.numpy_policy import NumpyPolicy
    from sim.throw_env import ThrowEnv
    policy = NumpyPolicy(policy_path)
    env = ThrowEnv(seat="cup", randomize=True, cup_collision="fine")
    target_x = target_cm / 100 + config.THROW_F3_EDGE_X
    obs, _ = env.reset(seed=seed, options={"target_x": target_x})
    m, d = env.model, env.data
    m.vis.global_.offwidth, m.vis.global_.offheight = SIZE[1], SIZE[0]
    renderer = mujoco.Renderer(m, *SIZE)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [*ruler_to_world(0.28, 0), 0.12]
    camera.distance, camera.azimuth, camera.elevation = 0.75, 125, -18
    frames, ticks = [], [0]
    original = env.sim._step

    def hooked(servos, goal):
        original(servos, goal)
        ticks[0] += 1
        if ticks[0] % FRAME_TICKS == 0:
            renderer.update_scene(d, camera)
            overlays(renderer.scene, target_x)
            frames.append(renderer.render().copy())
    env.sim._step = hooked
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(np.append(np.clip(policy.mean(obs), -1, 1), 0.0))
        done = terminated or truncated
    env.sim._step = original
    for _ in range(25):                                     # hold the last frame 0.5 s
        frames.append(frames[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    name = pathlib.Path(policy_path).parent.name + "_" + pathlib.Path(policy_path).stem
    raw = OUT / f"{name}_{target_cm:g}cm_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (SIZE[1], SIZE[0]))
    landing = ""
    if "landing" in info:
        landing = f"landing {(info['landing'][0] - config.THROW_F3_EDGE_X) * 100:.1f} cm, miss {info['distance'] * 100:.1f} cm"
    for f in frames:
        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, f"target {target_cm:g} cm | outcome {info['outcome']} {landing} | 2x slow motion",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        writer.write(bgr)
    writer.release()
    out = OUT / f"{name}_{target_cm:g}cm.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                    str(out)], check=True)
    raw.unlink()
    print(f"target {target_cm} cm: {info['outcome']} {landing} -> {out}")
    return out


if __name__ == "__main__":
    for t in sys.argv[2].split(","):
        render(sys.argv[1], float(t))
