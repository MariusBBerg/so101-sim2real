"""Step 4b: rendered vs real at the nominal camera (sim/vision_scene.py), for an eyeball / Neon check.

Real snapshots are only LOOKED at (plans/throw.md data rule), never fitted. The bowl is placed where it really
stood (the left/right snapshots were placed on swapped sides: near_left stood at y = -18.5).
Run: .venv/bin/python -m experiments.throw.vision_preview  -> outputs/vision/compare_<name>.jpg, randomized_<k>.jpg
"""

import cv2
import numpy as np

import config
from sim.vision_scene import VisionScene

SNAPSHOT_RUN = config.THROW_4B_SNAPSHOT_DIR / "20261120_215441"
# (snapshot file, bowl where it really stood (cm), ball)
COMPARE = (("mid_33_0", (33.0, 0.0), "bowl"), ("out_far_45", (45.0, 0.0), "bowl"),
           ("near_left", (24.0, -18.5), "bowl"), ("empty", None, None))
OUT = config.ROOT / "outputs" / "vision"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scene = VisionScene(seed=0, width=640, height=360)
    scene.nominal_camera()
    for name, bowl, ball in COMPARE:
        scene.place(bowl, 0.0, 2.0, ball)
        render = cv2.cvtColor(scene.render(), cv2.COLOR_RGB2BGR)
        real = cv2.resize(cv2.imread(str(SNAPSHOT_RUN / f"{name}.jpg")), (640, 360))
        cv2.imwrite(str(OUT / f"compare_{name}.jpg"), np.hstack([real, render]))
    rng = np.random.default_rng(1)
    tiles = []
    for seed in range(3):
        scene = VisionScene(seed=seed, width=640, height=360)
        for _ in range(3):
            image, label = scene.sample(rng)
            tile = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            text = "none" if label["bowl_cm"] is None else f"{label['bowl_cm'][0]:.0f},{label['bowl_cm'][1]:.0f}"
            cv2.putText(tile, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, 9, 3)])
    cv2.imwrite(str(OUT / "randomized_grid.jpg"), grid)
    print("written", OUT)


if __name__ == "__main__":
    main()
