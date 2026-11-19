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
    forward = landings[:, 0] > config.THROW_F3_EDGE_X  # backward throws (over the base) do not count
    print(f"{len(landings)} real throws, {forward.sum()} forward")
    if not forward.any():
        sys.exit("No forward real throws: nothing to set.")
    x, y = landings[forward, 0], landings[forward, 1]
    edge = config.THROW_F3_EDGE_X
    print("landing x (ruler, from the base edge, cm): "
          + ", ".join(f"p{q} {np.percentile(x, q) * 100 - edge * 100:.1f}" for q in (0, 10, 50, 90, 100)))
    print(f"landing |y| median {np.median(np.abs(y)) * 100:.1f} cm, p90 {np.percentile(np.abs(y), 90) * 100:.1f} cm")
    # Reachable band = p10..p90 of forward real throws. Report it as it is; only then intersect
    # with the tray. (Until 2026-11-19 this clamped p10/p90 to the tray and printed the tray's middle
    # even when the throws landed beyond it: RL run 2's targets were mostly unreachable.)
    lo, hi = np.percentile(x, 10), np.percentile(x, 90)
    print(f"reachable band (ruler, sim origin): ({lo:.3f}, {hi:.3f})")
    t_lo, t_hi = config.THROW_F3_TRAY_X[0] + TRAY_MARGIN_M, config.THROW_F3_TRAY_X[1] - TRAY_MARGIN_M
    o_lo, o_hi = max(lo, t_lo), min(hi, t_hi)
    if o_hi - o_lo < 0.03:
        print(f"band and tray ({t_lo:.3f}, {t_hi:.3f}) overlap by < 3 cm: move the tray or the start, "
              "do not set targets from this")
    else:
        print(f"suggested THROW_RL_TARGET_X = ({o_lo:.3f}, {o_hi:.3f})  (overlap with the tray)")

if __name__ == "__main__":
    main()
