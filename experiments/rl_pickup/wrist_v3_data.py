"""Step 6 wrist.pt v3: render the bright-backdrop perception dataset (LAB_NOTES Step 6 wrist v3 pre-registration).

experiments/pickup/perception_data.py unchanged otherwise (same frame mix, labels and JPEGs), with sim/pickup_scene's
bright backdrop panels on 60 % of the frames, into outputs/pickup_perception_v3; scene seeds disjoint from v1's
(train 0-119, val 10000-10009).

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.wrist_v3_data
"""

import config
from experiments.pickup import perception_data

OUT = config.ROOT / "outputs" / "pickup_perception_v3"
SPLITS = {"train": range(20_000, 20_120), "val": range(30_000, 30_010)}
BACKDROP_P = 0.6

if __name__ == "__main__":
    perception_data.main(out=OUT, splits=SPLITS, backdrop_p=BACKDROP_P)
