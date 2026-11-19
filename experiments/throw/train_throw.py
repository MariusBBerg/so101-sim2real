"""Throw RL, first run: PPO on sim/throw_env.py, several seeds, then evaluation.

Run from the repo root:  .venv/bin/python -m experiments.throw.train_throw
Output: policies/throw/seed<N>.zip (+ checkpoints), policies/throw/results.json, and a
progress log in policies/throw/train.log.
Evaluation per seed, deterministic, THROW_RL_EVAL_EPISODES fixed targets, in the nominal sim
(no randomization) and the randomized one: outcome counts, median landing error, share of
throws within 2 / 5 cm. Baseline in the same sim: the best of a 5 x 5 grid of simple scripts
per target (constant goal speed along throw A's direction x open step), chosen with
hindsight, so an upper bound for that family of simple controllers.
"""

import json
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import config
from sim.throw_env import TARGET_X, ThrowEnv

GAINS = (0.2, 0.4, 0.6, 0.8, 1.0)
OPEN_STEPS = (0, 1, 2, 3, 4)


def log(message):
    print(message, flush=True)
    with open(config.THROW_RL_DIR / "train.log", "a") as f:
        f.write(time.strftime("%H:%M:%S ") + message + "\n")


def episode(env, seed, act):
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs, env))
        done = terminated or truncated
    info["target"] = env.target.copy()
    return info


def coverage(infos, bin_m=0.02):
    """Per target bin (ruler x, cm from the base edge): attempts and hits within 3 cm. A policy
    that ignores the target shows hits in one bin only (the slope alone can hide that)."""
    edges = np.arange(TARGET_X[0], TARGET_X[1] + 1e-9, bin_m)  # (v3: + bin_m gave an empty extra bin)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = [i for i in infos if "target" in i and lo <= i["target"][0] < hi]
        label = f"{(lo - config.THROW_F3_EDGE_X) * 100:.0f}-{(hi - config.THROW_F3_EDGE_X) * 100:.0f} cm"
        out[label] = {"attempts": len(inside),
                      "hits_3cm": sum(i["outcome"] == "landed" and i["distance"] <= 0.03 for i in inside)}
    return out


def summarize(infos):
    """Outcome counts, errors, and the slope of landing x vs target x over real throws (~1 if
    the policy follows the target; ~0 = it ignores it, as RL run 1 did)."""
    outcomes = {}
    for i in infos:
        outcomes[i["outcome"]] = outcomes.get(i["outcome"], 0) + 1
    landed = [i for i in infos if i["outcome"] == "landed"]
    thrown = [i["distance"] for i in landed]
    n = len(infos)
    slope = None
    if len(landed) >= 5:
        tx = np.array([i["target"][0] for i in landed])
        lx = np.array([i["landing"][0] for i in landed])
        slope = float(np.polyfit(tx, lx, 1)[0]) if np.ptp(tx) > 0 else None
    return {"outcomes": outcomes,
            "median_error_cm": float(np.median(thrown) * 100) if thrown else None,
            "within_2cm": sum(d <= 0.02 for d in thrown) / n,
            "within_3cm": sum(d <= 0.03 for d in thrown) / n,
            "within_5cm": sum(d <= 0.05 for d in thrown) / n,
            "landed_for_slope": len(landed),
            "coverage_by_target_bin": coverage(infos),
            "landing_vs_target_slope": slope}


def evaluate_policy(policy, randomize):
    env = ThrowEnv(randomize=randomize, seat=config.THROW_RL_SEAT)
    act = lambda obs, env: policy.predict(obs, deterministic=True)[0]
    seeds = range(config.THROW_RL_EVAL_SEED, config.THROW_RL_EVAL_SEED + config.THROW_RL_EVAL_EPISODES)
    return summarize([episode(env, s, act) for s in seeds])


def evaluate_baseline(randomize):
    env = ThrowEnv(randomize=randomize, seat=config.THROW_RL_SEAT)
    infos = []
    for s in range(config.THROW_RL_EVAL_SEED, config.THROW_RL_EVAL_SEED + config.THROW_RL_EVAL_EPISODES):
        best = None
        for gain in GAINS:
            for open_step in OPEN_STEPS:
                act = lambda obs, env, g=gain, o=open_step: np.array(
                    [g, -g, -g, 1.0 if env.step_count >= o else -1.0])
                info = episode(env, s, act)
                score = info["distance"] if info["outcome"] == "landed" else np.inf
                if best is None or score < best[0]:
                    best = (score, info)
        infos.append(best[1])
    return summarize(infos)


def main():
    out = config.THROW_RL_DIR
    out.mkdir(parents=True, exist_ok=True)
    results = {"steps": config.THROW_RL_STEPS, "seeds": {}}
    log(f"Baseline (scripted grid, best per target with hindsight) ...")
    results["baseline"] = {"nominal": evaluate_baseline(False), "randomized": evaluate_baseline(True)}
    log(f"Baseline: {json.dumps(results['baseline'])}")
    for seed in config.THROW_RL_SEEDS:
        envs = make_vec_env(ThrowEnv, n_envs=config.THROW_RL_ENVS, seed=seed, vec_env_cls=SubprocVecEnv,
                            env_kwargs={"seat": config.THROW_RL_SEAT})
        policy = PPO("MlpPolicy", envs, seed=seed, device="cpu", verbose=1)
        start = time.time()
        log(f"Seed {seed}: training {config.THROW_RL_STEPS:,} steps")
        policy.learn(total_timesteps=config.THROW_RL_STEPS,
                     callback=CheckpointCallback(1_000_000 // config.THROW_RL_ENVS, str(out / f"checkpoints_seed{seed}")))
        envs.close()
        policy.save(out / f"seed{seed}.zip")
        scores = {"nominal": evaluate_policy(policy, False), "randomized": evaluate_policy(policy, True),
                  "train_minutes": round((time.time() - start) / 60, 1)}
        results["seeds"][seed] = scores
        log(f"Seed {seed}: {json.dumps(scores)}")
        (out / "results.json").write_text(json.dumps(results, indent=2))
    log("Done.")


if __name__ == "__main__":
    main()
