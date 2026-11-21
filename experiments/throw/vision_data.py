"""Step 4b, step 3: render the training / validation frames (sim/vision_scene.py). Sim only, no real frames.

Each worker builds one VisionScene per scene seed (its own textures) and renders FRAMES_PER_SCENE randomized frames.
Train scenes and validation scenes have disjoint seeds, so validation also tests unseen textures.
Output: outputs/vision_data/<split>/shard_<seed>.npz: JPEG bytes (concatenated + offsets), bowl (x, y) cm (NaN = no
bowl visible), visible share, camera draw. Written one shard at a time (a crash keeps the finished shards).
Run: .venv/bin/python -m experiments.throw.vision_data    (~60k frames, ~15 min, 4 workers, ~0.6 GB each)
"""

import multiprocessing as mp
import warnings

import cv2
import numpy as np

import config

warnings.filterwarnings("ignore", message=".*coplanar face.*")
WIDTH, HEIGHT = 448, 252          # DINOv2 patches of 14 px: 32 x 18
FRAMES_PER_SCENE = 400
SPLITS = {"train": range(0, 150), "val": range(10_000, 10_010)}
JPEG_QUALITY = 88
WORKERS = 4
# v2 (2026-11-20): table on a mocap body (v1's table never moved), mount hidden/varied, wider yaw/roll.
# v3 (2026-11-21): bowl size / height / taper / corner radius per scene, field of view 68-82 deg.
VERSION = "v3"
OUT = config.ROOT / "outputs" / f"vision_data_{VERSION}"


def _shard(job):
    split, seed = job
    path = OUT / split / f"shard_{seed}.npz"
    if path.exists():
        return str(path)
    from sim.vision_scene import VisionScene
    scene = VisionScene(seed=seed, width=WIDTH, height=HEIGHT)
    rng = np.random.default_rng(seed + 1)
    jpegs, xy, visible, cams = [], [], [], []
    for _ in range(FRAMES_PER_SCENE):
        image, label = scene.sample(rng)
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        jpegs.append(data.ravel())
        xy.append(label["bowl_cm"] if label["bowl_cm"] is not None else (np.nan, np.nan))
        visible.append(label["visible_share"])
        cams.append([*label["camera_cm"], *label["look_cm"], label["roll_deg"], label["fov_diag_deg"]])
    offsets = np.cumsum([0] + [len(j) for j in jpegs])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, jpeg=np.concatenate(jpegs), offsets=offsets, xy_cm=np.array(xy, np.float32),
             visible_share=np.array(visible, np.float32), camera=np.array(cams, np.float32))
    tmp.rename(path)
    return str(path)


def main():
    for split in SPLITS:
        (OUT / split).mkdir(parents=True, exist_ok=True)
    jobs = [(split, seed) for split, seeds in SPLITS.items() for seed in seeds]
    with mp.Pool(WORKERS, maxtasksperchild=10) as pool:
        for n, path in enumerate(pool.imap_unordered(_shard, jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} shards ({path})", flush=True)


if __name__ == "__main__":
    main()
