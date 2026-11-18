"""Stage 3 (LAB_NOTES exp 9): train PPO on the reach env, one variant, several seeds.

Settings in config.py: TRAIN_VARIANT, TRAIN_SEEDS, TRAIN_STEPS, TRAIN_ENVS.
After training, each seed is scored on TRAIN_EVAL_EPISODES fresh targets in its OWN sim.
Among seeds that pass the chatter gate (REACH_CHATTER_GATE_DEG), the one with the lowest mean
tip distance over 1-2 s is selected (pre-registered, threshold-free). Success at 1 cm and 2 cm
and the 80% gate are reported too.

Run from the repo root:  .venv/bin/python -m experiments.train_reach
Output: policies/<variant>/seed<N>.zip, policies/<variant>/results.json
"""

import json
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import config
from sim.reach_env import ReachEnv

TABLE_DISTANCE = 1.0  # m, counted for a safety stop (table or clearance rule; pre-registered)


def evaluate(policy, variant, episodes=config.TRAIN_EVAL_EPISODES):
    """Deterministic policy on fresh targets. Returns per-episode window distances and flags."""
    env = ReachEnv(**config.REACH_VARIANTS[variant])
    window_mean, window_max, touched, chatter = [], [], [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=config.TRAIN_EVAL_SEED_OFFSET + episode)
        window, goals = [], []
        while True:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if env.step_count >= env.success_from_step:
                window.append(info["distance"])
                goals.append(env.goal.copy())
            if terminated or truncated:
                break
        touched.append(bool(info["safety_stop"]))  # table contact or clearance rule broken
        if len(goals) > 1:  # chatter: largest per-joint std of the goal over 1-2 s, in degrees
            chatter.append(float(np.degrees(np.std(goals, axis=0)).max()))
        if touched[-1]:
            window_mean.append(TABLE_DISTANCE)
            window_max.append(TABLE_DISTANCE)
        else:
            window_mean.append(float(np.mean(window)))
            window_max.append(float(np.max(window)))
    window_max = np.array(window_max)
    return {
        "mean_window_distance_m": float(np.mean(window_mean)),
        "success_1cm": float(np.mean(window_max <= 0.01)),
        "success_2cm": float(np.mean(window_max <= 0.02)),
        "safety_stops": int(sum(touched)),
        "chatter_deg": float(np.mean(chatter)) if chatter else float("nan"),
        "episodes": episodes,
    }


def main():
    variant = config.TRAIN_VARIANT
    out_dir = config.POLICY_DIR / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Variant {variant}: {config.REACH_VARIANTS[variant]}, {config.TRAIN_STEPS:,} steps, "
          f"seeds {config.TRAIN_SEEDS}", flush=True)

    results = {"variant": variant, "settings": config.REACH_VARIANTS[variant],
               "steps": config.TRAIN_STEPS, "seeds": {}}
    for seed in config.TRAIN_SEEDS:
        envs = make_vec_env(ReachEnv, n_envs=config.TRAIN_ENVS, seed=seed,
                            env_kwargs=config.REACH_VARIANTS[variant], vec_env_cls=SubprocVecEnv)
        policy = PPO("MlpPolicy", envs, seed=seed, device="cpu", verbose=1)
        start = time.time()
        policy.learn(total_timesteps=config.TRAIN_STEPS)
        envs.close()
        path = out_dir / f"seed{seed}.zip"
        policy.save(path)
        scores = evaluate(policy, variant)
        scores["train_minutes"] = round((time.time() - start) / 60, 1)
        results["seeds"][seed] = scores
        print(f"\nSeed {seed}: {scores}\nSaved {path}\n", flush=True)

    # Pre-registered (exp 9 change 5): select among seeds that pass the chatter gate.
    calm = [s for s, r in results["seeds"].items() if r["chatter_deg"] <= config.REACH_CHATTER_GATE_DEG]
    if not calm:
        results["selected_seed"] = None
        print(f"No seed passes the chatter gate ({config.REACH_CHATTER_GATE_DEG} deg).")
    else:
        best = min(calm, key=lambda s: results["seeds"][s]["mean_window_distance_m"])
        results["selected_seed"] = best
        own = results["seeds"][best]["success_1cm"]
        print(f"Selected seed {best} (lowest mean distance over 1-2 s among calm seeds): "
              f"{results['seeds'][best]}. 80% gate at 1 cm: {'PASS' if own >= 0.8 else 'FAIL'}")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
