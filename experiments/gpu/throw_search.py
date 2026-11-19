"""GPU port stage B1: find two-phase controllers that make REAL throws in the CPU env, for the
equivalence episodes (experiments/gpu/throw_equivalence.py, LAB_NOTES "GPU port stage B1").

Controllers as experiments/throw/rl_reach_sweep.py's chunk(): two phases, each a constant action
per joint (uniform in -1..1), switching once at a random control step; cup seat, so no open step.
Unlike the sweep, the env is RANDOMIZED (ThrowEnv(seat="cup", randomize=True, cup_collision=
"coarse")) and each episode has its own reset seed, so every episode is reproducible from
(seed, first, second, switch) alone. Deterministic: the same SEARCH_SEEDS give the same file.

Run:  .venv/bin/python -m experiments.gpu.throw_search
Writes notes/gpu_throw_episodes.json: outcome counts, the outcome of every episode by seed list
(the controller of a seed is controller(seed)), and the landings of the real throws.
"""

import json
import multiprocessing as mp
import time

import numpy as np

import config

WORKERS = 11
SEARCH_SEEDS = range(900_000, 917_600)   # 17,600 episodes (8,800 gave 16 real throws: 0.18 %)
OUT = config.ROOT / "notes" / "gpu_throw_episodes.json"


def controller(seed, steps):
    """(first, second, switch) of episode `seed`: rl_reach_sweep.chunk's draws, own rng per seed."""
    rng = np.random.default_rng(seed)
    first, second = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
    switch = int(rng.integers(0, steps))
    return first, second, switch


def actions(first, second, switch, n):
    """The action sequence (n, 4); the 4th action is ignored in cup mode (0 here)."""
    return np.array([np.append(first if k < switch else second, 0.0) for k in range(n)])


def run(seeds):
    from sim.throw_env import ThrowEnv
    env = ThrowEnv(seat="cup", randomize=True, cup_collision="coarse")
    rows = []
    for seed in seeds:
        first, second, switch = controller(seed, env.steps)
        env.reset(seed=seed)
        done = False
        while not done:
            a = np.append(first if env.step_count < switch else second, 0.0)
            _, _, terminated, truncated, info = env.step(a)
            done = terminated or truncated
        rows.append({"seed": seed, "first": first.tolist(), "second": second.tolist(), "switch": switch,
                     "outcome": info["outcome"], "steps": env.step_count,
                     "landing": None if "landing" not in info else [float(x) for x in info["landing"]]})
    return rows


def main():
    seeds = list(SEARCH_SEEDS)
    parts = [seeds[i::WORKERS] for i in range(WORKERS)]
    start = time.time()
    with mp.Pool(WORKERS) as pool:
        rows = sorted((r for part in pool.map(run, parts) for r in part), key=lambda r: r["seed"])
    outcomes = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    by_outcome = {name: [r["seed"] for r in rows if r["outcome"] == name] for name in sorted(outcomes)}
    landings = {r["seed"]: r["landing"] for r in rows if r["outcome"] == "landed"}
    OUT.write_text(json.dumps({"search_seeds": [seeds[0], seeds[-1] + 1], "outcomes": outcomes,
                               "seeds_by_outcome": by_outcome, "throw_landings": landings}, indent=1))
    print(f"{len(rows)} episodes in {time.time() - start:.0f} s: {outcomes}")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
