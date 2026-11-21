"""Step 4b option 2: the frozen per-target plan for camera-guided throws (experiments/throw/vision_throw.py).

The camera decides the bowl's place at throw time, so every policy target of the aim table can come up. Per target:
the nominal CPU-sim throw (goals, for the safety screen) and the policy steps (90th percentile of the landed steps in
randomized episodes, as in bowl_plan.py). Same policy, start pose and env as Step 4a.
Write (refuses to overwrite):  .venv/bin/python -m experiments.throw.vision_throw_plan
then put the printed sha256 in config.THROW_4B_THROWS["plan_sha256"].
"""

import json
import math
import multiprocessing as mp

import numpy as np

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.bowl_plan import POLICY, _predict, make_env, sha256
from experiments.throw.rl_real_plan import nominal_throw, ruler_x

PLAN = config.DATA_DIR / "throw_4b_throws" / "plan.json"


def main():
    targets = sorted({int(t) for _, t in config.THROW_BOWL_AIM_TABLE})
    with mp.Pool(min(4, len(targets))) as pool:      # ~0.6 GB per process
        rows = dict(pool.map(_predict, targets))
    env, policy = make_env(), NumpyPolicy(POLICY)
    plan = {}
    for t in targets:
        nominal = nominal_throw(env, policy, ruler_x(t))
        landed = [r["steps"] for r in rows[t] if r["outcome"] == "landed"]
        plan[str(t)] = {"goals": nominal["goals"], "nominal_outcome": nominal["outcome"],
                        "policy_steps": min(env.steps, int(math.ceil(np.percentile(landed, 90))))}
        print(f"target {t}: nominal {nominal['outcome']}, policy steps {plan[str(t)]['policy_steps']}")
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    with open(PLAN, "x") as f:
        json.dump({"policy": str(POLICY.relative_to(config.ROOT)), "policy_sha256": sha256(POLICY),
                   "start": env.start, "aim_table": config.THROW_BOWL_AIM_TABLE, "targets": plan}, f, indent=1)
    print(f"Wrote {PLAN}\nsha256 {sha256(PLAN)}")


if __name__ == "__main__":
    main()
