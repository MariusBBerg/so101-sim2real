"""Step 6 seated-ball rule, check 1 (pre-registered): when would sim/pickup_rl.SeatedRule have fired on the real
traces (sessions 1-3, every attempt, logged inputs)? Prints per attempt the rule's first firing step, the learned
trigger's, and the user's outcome, plus the wrist snapshot nearest the firing step (for the empty-lift check by eye).

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.rule_replay
"""

import glob
import json
import pathlib

import numpy as np

import config

SESSIONS = ("20261123_160515", "20261123_165716", "20261123_171532")


def main():
    from experiments.pickup.perception_data import build_const
    from sim.pickup_model import build_pickup_model
    from sim.pickup_rl import SeatedRule
    from sim.throw_model import counts_to_angles
    const = build_const()
    rule = SeatedRule(build_pickup_model(), const["rest"])
    for run in SESSIONS:
        folder = config.DATA_DIR / "pickup_step6_real" / run
        for f in sorted(glob.glob(str(folder / "trial*_a?.json"))):
            a = json.load(open(f))
            trial = json.load(open(folder / (pathlib.Path(f).stem.rsplit("_", 1)[0] + ".json")))
            rule.reset()
            fire = None
            for s in a["trace"]:
                enc = counts_to_angles({m + 1: float(s["pos"][m]) for m in range(6)}, calibrated=True)
                if rule.update(enc, np.asarray(s["wrist_rel_mm"]) / 1000, s["wrist_p"], np.asarray(s["goal"], float)):
                    fire = s["k"]
                    break
            learned = next((s["k"] for s in a["trace"] if s["done_run"] >= 10), None)
            snaps = sorted(folder.glob(f"{a['tag']}_wrist*_k*.jpg"),
                           key=lambda p: abs(int(p.stem.split("_k")[-1]) - (fire or 0)))
            print(f"{run[-6:]} {a['tag']:18s} rule {str(fire):>4s} learned {str(learned):>4s} pickup "
                  f"{int(trial['outcomes']['pickup'])} | nearest snapshot "
                  f"{snaps[0].name if (fire is not None and snaps) else '-'}", flush=True)


if __name__ == "__main__":
    main()
