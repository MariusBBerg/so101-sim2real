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
from sim.pickup_ik import pregrasp_table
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


def _sample_state(scene, rng, shape, lifted, limits, rest, table=None, allow_mid_curl=True):
    extent = rng.uniform(0.018, OPENING if shape == 0 else 0.048)
    obj = make_object(shape, extent, rng.uniform(1, 1.8), rng.uniform(0.003, 0.060))
    lift = np.deg2rad(rng.uniform(*LIFT_OFFSET_DEG))
    qpos = scene.model.qpos0.copy()
    mid_curl = lifted and allow_mid_curl and rng.random() < 0.25
    for _ in range(64):
        if lifted and not mid_curl:
            centre = EMPTY_CUP_POSE
            jitter = [450, 160, 130, 120, 140, 260]
        elif mid_curl:
            centre = np.array([1381, 1650, 2400, 2400, 2048, 2550], float)
            jitter = [450, 220, 220, 350, 180, 350]
        elif table is not None and rng.random() < 0.75:
            # Sample realistic pre-grasp / descent / hover / high-start poses across the full pickup zone.
            k = int(rng.integers(0, len(table["poses"])))
            p_pre = table["poses"][k].copy()
            p_pre[0] = np.clip(p_pre[0] + rng.uniform(-420, 420), limits[0, 0], limits[1, 0])
            u = rng.random()
            if u < 0.45:
                frac = rng.uniform(0.0, 0.35)  # pre-grasp / low descent
            elif u < 0.80:
                frac = rng.uniform(0.35, 0.85)  # mid descent / hover
            else:
                frac = rng.uniform(0.85, 1.0)  # high-start (k000)
            centre = p_pre + frac * (HIGH_START - p_pre)
            jitter = [80, 90, 90, 110, 120, 320]
        else:
            centre = PREGRASP + rng.uniform() * (HIGH_START - PREGRASP)
            jitter = [470, 95, 80, 85, 120, 250]
        counts = np.clip(centre + rng.uniform(-1, 1, 6) * jitter, *limits)
        if unsafe(counts):
            continue
        qpos[:6] = counts_to_q(counts, lift)
        scene.set_state(qpos, None, present=False)
        rotation = scene.data.xmat[scene.cup_body].reshape(3, 3)
        seat = scene.data.xpos[scene.cup_body] + rotation @ rest
        if not lifted or mid_curl or (rotation[2, 2] > np.cos(np.deg2rad(25)) and seat[2] > 0.06):
            break
    else:
        raise RuntimeError("Could not draw a screened arm pose")

    yaw = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
    if lifted:
        xy = rng.uniform(-0.014, 0.014, 2) if mid_curl else rng.uniform(-0.008, 0.008, 2)
        dz_jit = rng.uniform(-0.004, 0.015) if mid_curl else rng.uniform(-0.004, 0.006)
        xyz = seat + rotation @ np.r_[xy, _seat_offset(obj) + dz_jit]
        yaw = Rotation.from_matrix(rotation) * yaw
    else:
        # Place the object primarily in front of the cup opening / under the cup so near-cup grasp (0-5 cm)
        # and hover/descent (5-18 cm) views match real pickup geometry.
        cup_fwd = rotation[:2, 2]
        fwd_norm = float(np.linalg.norm(cup_fwd))
        fwd = cup_fwd / fwd_norm if fwd_norm > 0.15 else np.array([1.0, 0.0])
        side = np.array([-fwd[1], fwd[0]])
        if rng.random() < 0.50:
            # Near-cup / pinch / close-descent zone (0..6 cm ahead, +-3.5 cm sideways)
            ahead = rng.uniform(-0.010, 0.060)
            lat = rng.uniform(-0.035, 0.035)
            xy = seat[:2] + ahead * fwd + lat * side
        else:
            # Mid/hover/high approach zone (3..20 cm ahead/around cup, matching real k000/k060 approach depths)
            ahead = rng.uniform(-0.03, 0.20)
            lat = rng.uniform(-0.09, 0.09)
            xy = seat[:2] + ahead * fwd + lat * side
        xyz = np.r_[xy, float(obj.z0)]
    address = scene.object_qpos_adrs[shape]
    qpos[address:address + 7] = np.r_[xyz, np.roll(yaw.as_quat(), 1)]
    return qpos, obj, xyz, rotation.T @ (xyz - seat), (lifted and not mid_curl)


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
    table = pregrasp_table()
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
            lifted = pair % 3 == 0
            bright = pair % 6 in (0, 1, 4)
            qpos, obj, xyz, rel, upright = _sample_state(
                scene, rng, shape, lifted, limits, rest, table=table, allow_mid_curl=(pair > 0),
            )
            scene.set_state(qpos, obj)
            # An upright bright draw must actually show the panel in the wrist image.
            for _ in range(20 if (bright and upright) else 1):
                bowl, *_ = scene.randomize(rng, bright_backdrop=bright)
                if not (bright and upright) or scene.wrist_backdrop_mask(wseg).mean() >= 0.05:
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
        for i, shard in enumerate(pool.imap_unordered(_render_shard, jobs), 1):
            if i == 1 or i % 10 == 0 or i == len(jobs):
                print(f"rendered {i}/{len(jobs)} shards ({shard.parent.name}/{shard.name})", flush=True)
    return [job[0] for job in jobs]


if __name__ == "__main__":
    shards = generate()
    print(f"done: {len(shards)} shards in {OUT}", flush=True)
