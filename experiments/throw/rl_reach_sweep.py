"""Where can the RL env's throws land? Sets config.THROW_RL_TARGET_X.

Run from the repo root:  .venv/bin/python -m experiments.throw.rl_reach_sweep
History: RL run 1 and run 2 trained on mostly unreachable targets; the first version of this
sweep clamped percentiles to the tray and printed a range with no hits in it (LAB_NOTES RL run 2;
Astra's audit, notes/throw_env_audit.md, finding 2).

Controllers (nominal env, config.THROW_RL_SEAT): two phases, each a constant action per joint
(random in -1..1) held for a random number of control steps, so the arm can reposition before
it accelerates (the audit's short throw needed that). Grip mode: plus a random open step.
Only outcome "landed" counts: the env already rejects rim hits, backward throws, drops, recatches
and clearance / tray / mount violations. A hit = landing inside the tray with the ball clear of the
walls (centre >= BALL_RADIUS + HIT_MARGIN_M inside every wall).
Suggestion: the longest contiguous run of BIN_M bins (along the ruler) with >= MIN_HITS_PER_BIN
hits each, at least MIN_BINS bins long. Otherwise the sweep refuses to suggest a range. The hits
come from simple controllers: a policy can do more, so a refusal means "not shown", not "impossible".
"""

import multiprocessing as mp
import sys

import numpy as np

import config
from sim.throw_env import ThrowEnv
from sim.throw_model import BALL_RADIUS

TRIES_PER_WORKER = 300
WORKERS = 11
SEAT = config.THROW_RL_SEAT
BIN_M = 0.02
MIN_HITS_PER_BIN = 3
MIN_BINS = 2
HIT_MARGIN_M = 0.01
# Tray variants to compare (ruler frame, sim origin; rim height m). "measured" = config as is.
# Table edge ~42 cm from the base edge (user: ~45 cm from the base middle).
TRAYS = {
    "measured": None,
    "low_rim": {"x": None, "rim": 0.015},
    "moved_out": {"x": (0.255, 0.485), "rim": None},
    "moved_out_low_rim": {"x": (0.255, 0.485), "rim": 0.015},
}


def use_tray(tray):
    """Apply a tray variant to config in this process (sweep only; config.py is not changed)."""
    if tray and tray["x"] is not None:
        config.THROW_F3_TRAY_X = tray["x"]
    if tray and tray["rim"] is not None:
        config.THROW_F3_TRAY_RIM_M = tray["rim"]


def chunk(args):
    """(landings [[x, y], ...] of outcome "landed", outcome counts) for one worker's episodes."""
    seed, n = args[:2]
    if len(args) > 2:
        use_tray(args[2])
    rng = np.random.default_rng(seed)
    env = ThrowEnv(randomize=False, seat=SEAT)
    landings, outcomes = [], {}
    for _ in range(n):
        first, second = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        switch = int(rng.integers(0, env.steps))
        open_step = int(rng.integers(0, 12))
        env.reset(seed=0)
        done = False
        while not done:
            gains = first if env.step_count < switch else second
            act = np.append(gains, 1.0 if env.step_count >= open_step else -1.0)
            _, _, terminated, truncated, info = env.step(act)
            done = terminated or truncated
        outcomes[info["outcome"]] = outcomes.get(info["outcome"], 0) + 1
        if info["outcome"] == "landed":
            landings.append(list(info["landing"]))
    return landings, outcomes


def tray_hits(landings):
    near, far = config.THROW_F3_TRAY_X
    inset = BALL_RADIUS + HIT_MARGIN_M
    x, y = landings[:, 0], landings[:, 1]
    inside = (x > near + inset) & (x < far - inset) & (abs(y) < config.THROW_F3_TRAY_HALF_WIDTH - inset)
    return landings[inside]


def supported_range(hits):
    """(bin counts, bin edges, (lo, hi) of the longest contiguous run of bins with
    >= MIN_HITS_PER_BIN hits, or None)."""
    near, far = config.THROW_F3_TRAY_X
    edges = np.arange(near, far + 1e-9, BIN_M)
    counts = np.histogram(hits[:, 0], edges)[0] if len(hits) else np.zeros(len(edges) - 1, int)
    best, run_start = None, None
    for i, c in enumerate(list(counts) + [0]):
        if c >= MIN_HITS_PER_BIN and run_start is None:
            run_start = i
        if c < MIN_HITS_PER_BIN and run_start is not None:
            if i - run_start >= MIN_BINS and (best is None or i - run_start > best[1] - best[0]):
                best = (run_start, i)
            run_start = None
    return counts, edges, (None if best is None else (edges[best[0]], edges[best[1]]))


def main(tray_name="measured", tries_per_worker=TRIES_PER_WORKER):
    tray = TRAYS[tray_name]
    use_tray(tray)
    near, far = config.THROW_F3_TRAY_X
    print(f"tray {tray_name}: {(near - config.THROW_F3_EDGE_X) * 100:.1f}-{(far - config.THROW_F3_EDGE_X) * 100:.1f} cm "
          f"from the base edge, rim {config.THROW_F3_TRAY_RIM_M * 100:.1f} cm")
    with mp.Pool(WORKERS) as pool:
        parts = pool.map(chunk, [(i, tries_per_worker, tray) for i in range(WORKERS)])
    landings = np.array([p for part, _ in parts for p in part], float).reshape(-1, 2)
    outcomes = {}
    for _, o in parts:
        for k, v in o.items():
            outcomes[k] = outcomes.get(k, 0) + v
    print(f"seat {SEAT}: {sum(outcomes.values())} episodes, outcomes {outcomes}")
    hits = tray_hits(landings)
    edge = config.THROW_F3_EDGE_X
    print(f"{len(landings)} real throws, {len(hits)} inside the tray (ball clear of the walls)")
    counts, edges, best = supported_range(hits)
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        print(f"  {(lo - edge) * 100:5.1f}-{(hi - edge) * 100:5.1f} cm from the base edge: {c} hits")
    if best is None:
        sys.exit(f"No contiguous run of {MIN_BINS}+ bins with {MIN_HITS_PER_BIN}+ hits: no target range suggested.")
    print(f"suggested THROW_RL_TARGET_X = ({best[0]:.3f}, {best[1]:.3f})  (ruler frame, sim origin; "
          f"{(best[0] - edge) * 100:.1f}-{(best[1] - edge) * 100:.1f} cm from the base edge)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "measured",
         int(sys.argv[2]) if len(sys.argv) > 2 else TRIES_PER_WORKER)
