"""Where can the RL env's throws land? Sets config.THROW_RL_TARGET_X (RL run 1's targets were
mostly unreachable: LAB_NOTES "Throw RL run 1").

Run from the repo root:  .venv/bin/python -m experiments.throw.rl_reach_sweep
Throws a family of simple scripted controllers in the nominal env (no randomization): a constant
action per joint (each in -1..1, random) and an open step (grip mode). Reports the landings of
real throws (outcome "landed": upward, >= 10 cm of flight, only the jaws touched) in the ruler
frame. Suggested target range = 10th to 90th percentile of x, inside the tray (config.THROW_F3_TRAY_X
with 6 cm margins). A policy can do more than these simple controllers, so this is a floor.
"""

import multiprocessing as mp
import sys

import numpy as np

import config
from sim.throw_env import ThrowEnv

TRIES = 2200
SEAT = "cup"   # grip: 2026-11-19 first sweep (31 real throws of 2200)
TRAY_MARGIN_M = 0.06


def chunk(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    env = ThrowEnv(randomize=False, seat=SEAT)
    landings, outcomes = [], {}
    for _ in range(n):
        gains = rng.uniform(-1, 1, 3)
        open_step = int(rng.integers(0, 12))
        env.reset(seed=0)
        done = False
        while not done:
            act = np.append(gains, 1.0 if env.step_count >= open_step else -1.0)
            _, _, done, _, info = env.step(act)
        outcomes[info["outcome"]] = outcomes.get(info["outcome"], 0) + 1
        if info["outcome"] == "landed":
            landings.append(info["landing"])
    return landings, outcomes


def main():
    workers = max(1, mp.cpu_count() - 1)
    with mp.Pool(workers) as pool:
        parts = pool.map(chunk, [(i, TRIES // workers) for i in range(workers)])
    landings = np.array([p for part, _ in parts for p in part]).reshape(-1, 2)
    outcomes = {}
    for _, o in parts:
        for k, v in o.items():
            outcomes[k] = outcomes.get(k, 0) + v
    print(f"seat {SEAT}: outcomes {outcomes}")
    if not len(landings):
        sys.exit("No real throws: nothing to set.")
    x, y = landings[:, 0], landings[:, 1]
    edge = config.THROW_F3_EDGE_X
    print("landing x (ruler, from the base edge, cm): "
          + ", ".join(f"p{q} {np.percentile(x, q) * 100 - edge * 100:.1f}" for q in (0, 10, 50, 90, 100)))
    print(f"landing |y| median {np.median(np.abs(y)) * 100:.1f} cm, p90 {np.percentile(np.abs(y), 90) * 100:.1f} cm")
    lo = max(np.percentile(x, 10), config.THROW_F3_TRAY_X[0] + TRAY_MARGIN_M)
    hi = min(np.percentile(x, 90), config.THROW_F3_TRAY_X[1] - TRAY_MARGIN_M)
    print(f"suggested THROW_RL_TARGET_X = ({lo:.3f}, {hi:.3f})  (ruler frame, sim origin)"
          if lo < hi else "reachable range and tray do not overlap: no target range")


if __name__ == "__main__":
    main()
