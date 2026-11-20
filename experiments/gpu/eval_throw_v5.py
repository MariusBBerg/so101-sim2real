"""Env v5 GATE: GPU-trained throw policies in the CPU env, FINE cup, randomized, level start
(config.THROW_RL_START_WRIST) and the CALIBRATED ball noise (config.THROW_RL_BALL_NOISE, 0.125 g:
the policy that failed on the real arm lands only 44-50 % within 3 cm under it).
Same 300 fixed targets and episode seeds as the B2 gate (notes/gpu_throw_gate_targets.json).
Pre-registered in LAB_NOTES "Throw RL env v5 PRE-REGISTRATION". Criteria (a)-(d) are B2's
(eval_throw_cpu.criteria), plus
  (e) >= 80 % of ALL episodes land within 3 cm, under the calibrated noise.
GO (sim) if >= 2 of 3 seeds pass (a)-(e). Descriptive only: the same episodes without noise and at
the strongest training noise (0.2 g).

Run:  .venv/bin/python -m experiments.gpu.eval_throw_v5 [seeds]
Policies: config.GPU_THROW_V5_POLICY_DIR/seed<N>.npz. Results: gate.json there.
"""

import json
import multiprocessing as mp
import sys
import warnings

import config
from experiments.gpu.eval_throw_cpu import WORKERS, criteria, gate_episodes

warnings.filterwarnings("ignore", message=".*coplanar face.*")
NOISE = {"gate": config.THROW_RL_BALL_NOISE,
         "none": None,
         "strong": {**config.THROW_RL_BALL_NOISE, "push_g": 0.2}}


def _run(args):
    import numpy as np
    from experiments.gpu.numpy_policy import NumpyPolicy
    from sim.throw_env import ThrowEnv, v5_start
    path, noise, episodes = args
    policy = NumpyPolicy(path)
    env = ThrowEnv(seat="cup", randomize=True, cup_collision="fine", start=v5_start(), ball_noise=NOISE[noise])
    rows = []
    for seed, target in episodes:
        obs, _ = env.reset(seed=seed, options={"target_x": target})
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(np.append(np.clip(policy.mean(obs), -1, 1), 0.0))
            done = terminated or truncated
        rows.append({"seed": seed, "target_x": target, "outcome": info["outcome"],
                     "distance": float(info["distance"]) if "distance" in info else None,
                     "landing_x": float(info["landing"][0]) if "landing" in info else None})
    return rows


def evaluate(path, noise):
    episodes = gate_episodes()
    parts = [(str(path), noise, episodes[i::WORKERS]) for i in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        rows = sorted((r for part in pool.map(_run, parts) for r in part), key=lambda r: r["seed"])
    c = criteria(rows)
    c["e"] = c["within_3cm_all"] >= 0.80
    c["pass"] = bool(c["pass"] and c["e"])
    return rows, c


def main(seeds=config.GPU_THROW_SEEDS):
    results = {}
    for seed in seeds:
        path = config.GPU_THROW_V5_POLICY_DIR / f"seed{seed}.npz"
        results[seed] = {}
        for noise in NOISE:
            rows, c = evaluate(path, noise)
            results[seed][noise] = {"criteria": c, "episodes": rows}
            print(seed, noise, json.dumps({k: v for k, v in c.items() if k != "bins"}, default=float), flush=True)
    passed = sum(results[s]["gate"]["criteria"]["pass"] for s in seeds)
    verdict = {"seeds_passing": passed, "GO": passed >= 2}
    print(verdict)
    out = config.GPU_THROW_V5_POLICY_DIR / "gate.json"
    out.write_text(json.dumps({"verdict": verdict, **{str(k): v for k, v in results.items()}}, indent=1, default=float))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(tuple(int(s) for s in sys.argv[1].split(",")) if len(sys.argv) > 1 else config.GPU_THROW_SEEDS)
