"""Env v5 GATE: GPU-trained throw policies in the CPU env, FINE cup, randomized, level start
(config.THROW_RL_START_WRIST) and the CALIBRATED ball noise (config.THROW_RL_BALL_NOISE, 0.125 g:
the policy that failed on the real arm lands only 44-50 % within 3 cm under it).
Same 300 fixed targets and episode seeds as the B2 gate (notes/gpu_throw_gate_targets.json).
Pre-registered in LAB_NOTES "Throw RL env v5 PRE-REGISTRATION". Criteria (a)-(d) are B2's
(eval_throw_cpu.criteria), plus
  (e) >= 80 % of ALL episodes land within 3 cm, under the calibrated noise.
GO (sim) if >= 2 of 3 seeds pass (a)-(e). Descriptive only: the same episodes without noise and at
the strongest training noise (0.2 g).

Run:  .venv/bin/python -m experiments.gpu.eval_throw_v5 [seeds] [v6]
Policies: config.GPU_THROW_V5_POLICY_DIR/seed<N>.npz. Results: gate.json there.
Env v6 (last argument "v6"): the same gate, criteria and calibrated noise, on
config.GPU_THROW_V6_POLICY_DIR, with the fixed in-cup mount margin (mount_rule "zone").
"""

import json
import multiprocessing as mp
import sys
import warnings

import config
from experiments.gpu.eval_throw_cpu import WORKERS, criteria, gate_episodes

warnings.filterwarnings("ignore", message=".*coplanar face.*")
# version: (policy dir, mount rule, start pose: "v5" = wrist 2600, "v7" = THROW_RL_START_WRIST_V7)
VERSIONS = {"v5": (config.GPU_THROW_V5_POLICY_DIR, "contact", "v5"),
            "v6": (config.GPU_THROW_V6_POLICY_DIR, config.THROW_RL_MOUNT_RULE_V6, "v5"),
            "v7a": (config.GPU_THROW_V7A_POLICY_DIR, config.THROW_RL_MOUNT_RULE_V6, "v7"),
            "v7b": (config.GPU_THROW_V7B_POLICY_DIR, config.THROW_RL_MOUNT_RULE_V6, "v7")}
NOISE = {"gate": config.THROW_RL_BALL_NOISE,
         "none": None,
         "strong": {**config.THROW_RL_BALL_NOISE, "push_g": 0.2}}


def _run(args):
    import numpy as np
    from experiments.gpu.numpy_policy import NumpyPolicy
    from sim.throw_env import ThrowEnv, v5_start, v7_start
    path, noise, rule, start, episodes = args
    policy = NumpyPolicy(path)
    env = ThrowEnv(seat="cup", randomize=True, cup_collision="fine", start={"v5": v5_start, "v7": v7_start}[start](),
                   ball_noise=NOISE[noise], mount_rule=rule)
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


def evaluate(path, noise, rule="contact", start="v5"):
    episodes = gate_episodes()
    parts = [(str(path), noise, rule, start, episodes[i::WORKERS]) for i in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        rows = sorted((r for part in pool.map(_run, parts) for r in part), key=lambda r: r["seed"])
    c = criteria(rows)
    c["e"] = c["within_3cm_all"] >= 0.80
    c["pass"] = bool(c["pass"] and c["e"])
    return rows, c


def main(seeds=config.GPU_THROW_SEEDS, version="v5"):
    policy_dir, rule, start = VERSIONS[version]
    results = {}
    for seed in seeds:
        path = policy_dir / f"seed{seed}.npz"
        results[seed] = {}
        for noise in NOISE:
            rows, c = evaluate(path, noise, rule, start)
            results[seed][noise] = {"criteria": c, "episodes": rows}
            print(seed, noise, json.dumps({k: v for k, v in c.items() if k != "bins"}, default=float), flush=True)
    passed = sum(results[s]["gate"]["criteria"]["pass"] for s in seeds)
    verdict = {"seeds_passing": passed, "GO": passed >= 2}
    print(verdict)
    out = policy_dir / "gate.json"
    out.write_text(json.dumps({"verdict": verdict, **{str(k): v for k, v in results.items()}}, indent=1, default=float))
    print(f"Wrote {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    version = args.pop() if args and args[-1] in VERSIONS else "v5"
    main(tuple(int(s) for s in args[0].split(",")) if args else config.GPU_THROW_SEEDS, version)
