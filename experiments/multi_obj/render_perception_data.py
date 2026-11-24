"""Render paired Step 7 perception shards. Run with python -m experiments.multi_obj.render_perception_data.

Each draw yields an occupied image and the same scene with the object removed.
Both store raw RGB JPEGs, visible backdrop masks and the same augmentation seed.
Wrist COM is relative to the calibrated ball seat, in cup axes. Extents are full
object-axis lengths. C920 diameter is the longest full extent in centimetres.
"""

import multiprocessing as mp
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import config
from hardware.throw_cup.geometry import EXPONENT, RADIUS, STEEPNESS, wall
from sim.multi_object_mjx import EMPTY_CUP_POSE
from sim.multi_object_model import OPENING, SHAPES, make_object
from sim.multi_object_scene import MultiObjectScene
from sim.pickup_cpu import counts_to_q, unsafe
from sim.pickup_env_mjx import LIFT_OFFSET_DEG
from sim.pickup_model import ball_rest_in_cup
from sim.pickup_safety import count_ranges
from sim.pickup_vision import WRIST_H, WRIST_W
from sim.throw_model import BALL_RADIUS
from sim.vision_model import HEIGHT, WIDTH

OUT = config.ROOT / "outputs" / "multi_obj_perception"
SMALL = False
SPLITS = {"train": range(41000, 41002 if SMALL else 41120), "val": range(51000, 51001 if SMALL else 51010)}
FRAMES_PER_SHARD = 16 if SMALL else 400
WORKERS = 2 if SMALL else 6
JPEG_QUALITY = 92
# Session 1 measured 19 cm pre-grasp, and the v7 start.
PREGRASP = np.array([1377, 2166, 2263, 2859, 1948, 2600])
HIGH_START = np.array([1381, 1168, 2507, 2800, 2048, 3200])


def _seat_offset(obj):
    """Centre-height change from the reference sphere for an upright primitive on the CAD wall."""
    t = np.linspace(0, 1, 9)  # same radial tangent planes as MultiObjectMJX
    sine = STEEPNESS * t**EXPONENT
    slope = sine / np.sqrt(1 - sine**2)
    intercept = (wall(t)[:, 1] - slope * RADIUS * t) * 0.001
    r, _, h = np.asarray(obj.extents_xyz) / 2
    normal = np.hypot(1, slope)
    support = (r * normal, h + np.sqrt(2) * r * slope, h + r * slope, r * normal + h - r)
    return (intercept + support[int(obj.shape_id)]).max() - (intercept + BALL_RADIUS * normal).max()


def _sample_state(scene, rng, shape, lifted, limits, rest):
    extent = rng.uniform(0.018, OPENING if shape == 0 else 0.048)
    obj = make_object(shape, extent, rng.uniform(1, 1.8), rng.uniform(0.003, 0.060))
    lift = np.deg2rad(rng.uniform(*LIFT_OFFSET_DEG))
    qpos = scene.model.qpos0.copy()
    for _ in range(64):
        if lifted:
            centre = EMPTY_CUP_POSE
            jitter = [420, 145, 110, 95, 120, 260]
        else:
            centre = PREGRASP + rng.uniform() * (HIGH_START - PREGRASP)
            jitter = [470, 95, 80, 85, 120, 200]
        counts = np.clip(centre + rng.uniform(-1, 1, 6) * jitter, *limits)
        if unsafe(counts):
            continue
        qpos[:6] = counts_to_q(counts, lift)
        scene.set_state(qpos, None, present=False)
        rotation = scene.data.xmat[scene.cup_body].reshape(3, 3)
        seat = scene.data.xpos[scene.cup_body] + rotation @ rest
        if not lifted or (rotation[2, 2] > np.cos(np.deg2rad(20)) and seat[2] > 0.06):
            break
    else:
        raise RuntimeError("Could not draw a screened arm pose")

    yaw = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
    if lifted:
        xy = rng.uniform(-0.001, 0.001, 2)
        xyz = seat + rotation @ np.r_[xy, _seat_offset(obj)]
        yaw = Rotation.from_matrix(rotation) * yaw
    else:
        # Sample from near the jaw to the edge of the wrist view on the table.
        angle = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(0.025, 0.115)
        xyz = np.r_[seat[:2] + radius * np.array([np.cos(angle), np.sin(angle)]), float(obj.z0)]
    address = scene.object_qpos_adrs[shape]
    qpos[address:address + 7] = np.r_[xyz, np.roll(yaw.as_quat(), 1)]
    return qpos, obj, xyz, rotation.T @ (xyz - seat)


def _jpeg(rgb):
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("Could not encode camera image")
    return encoded.ravel()


def _render_shard(job):
    path, seed, frames = job
    rng = np.random.default_rng(seed)
    rows = defaultdict(list)
    images = {"c920": [], "wrist": []}
    ranges = count_ranges()
    limits = np.array([ranges[m] for m in range(1, 7)]).T
    rest = np.asarray(ball_rest_in_cup())
    with ExitStack() as stack:
        scene = MultiObjectScene(seed=seed, c920_size=(WIDTH, HEIGHT), wrist_size=(WRIST_W, WRIST_H))
        stack.callback(scene.close)
        cseg = stack.enter_context(mujoco.Renderer(scene.model, HEIGHT, WIDTH))
        wseg = stack.enter_context(mujoco.Renderer(scene.model, WRIST_H, WRIST_W))
        cseg.enable_segmentation_rendering()
        wseg.enable_segmentation_rendering()
        for pair in range(frames // 2):
            if pair % 4 == 0:
                shapes = rng.permutation(len(SHAPES))
            shape = int(shapes[pair % 4])
            lifted = pair % 2 == 0
            bright = pair % 4 in (0, 3)
            qpos, obj, xyz, rel = _sample_state(scene, rng, shape, lifted, limits, rest)
            scene.set_state(qpos, obj)
            # An upright bright draw must actually show the panel in the wrist image.
            for _ in range(20):
                bowl, *_ = scene.randomize(rng, bright_backdrop=bright)
                if not (bright and lifted) or scene.wrist_backdrop_mask(wseg).mean() >= 0.05:
                    break
            else:
                raise RuntimeError("Could not place a visible bright panel behind the lifted cup")
            aug_seed = rng.integers(0, 2**32, dtype=np.uint32)
            for present in (True, False):
                if not present:
                    scene.set_state(qpos, obj, present=False)
                c920, wrist = scene.render_pair()
                images["c920"].append(_jpeg(c920))
                images["wrist"].append(_jpeg(wrist))
                mask = scene.wrist_backdrop_mask(wseg)
                row = dict(
                    shape_id=shape if present else -1, present=present, lifted=lifted,
                    bright_backdrop=scene.bright_backdrop, panel_fraction=np.float32(mask.mean()),
                    pair_id=pair, augmentation_seed=aug_seed, wrist_backdrop_bits=np.packbits(mask, axis=-1),
                    extents_m=np.asarray(obj.extents_xyz) if present else np.zeros(3, np.float32),
                    obj_cup_m=np.float32(rel) if present else np.zeros(3, np.float32),
                    obj_wrist_vis=np.float32(scene.object_visibility(wseg, "wrist_cam", shape)),
                    obj_c920_vis=np.float32(scene.object_visibility(cseg, "c920", shape)),
                    obj_cm=np.float32(scene._cm(xyz[:2]) if present else (0, 0)),
                    obj_diam_cm=np.float32(np.max(obj.extents_xyz) * 100 if present else 0),
                    bowl_cm=np.float32(bowl if bowl is not None else (0, 0)),
                    bowl_c920_vis=np.float32(scene.bowl_visible_share(bowl) if bowl is not None else 0),
                )
                for key, value in row.items():
                    rows[key].append(value)
    arrays = {key: np.asarray(values) for key, values in rows.items()}
    for camera, jpegs in images.items():
        arrays[camera + "_jpeg"] = np.concatenate(jpegs)
        arrays[camera + "_offsets"] = np.cumsum([0] + [len(j) for j in jpegs])
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def generate(out=OUT, splits=SPLITS, frames_per_shard=FRAMES_PER_SHARD, workers=WORKERS):
    """Write deterministic train/validation shards, balancing presence within each draw."""
    out = Path(out)
    if workers < 1 or frames_per_shard < 2 or frames_per_shard % 2:
        raise ValueError("Need positive workers and an even number of frames per shard")
    jobs = [(out / split / f"shard_{seed}.npz", int(seed), frames_per_shard)
            for split, seeds in splits.items() for seed in seeds]
    seeds = {job[1] for job in jobs}
    if len(seeds) != len(jobs) or seeds.intersection({2900, 4900}):
        raise ValueError("Shard seeds must be distinct and outside held-out evaluation seeds")
    for path, _, _ in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
    if workers == 1:
        return [_render_shard(job) for job in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_render_shard, jobs)


if __name__ == "__main__":
    for shard in generate():
        print(shard)
