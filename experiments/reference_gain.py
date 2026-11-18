"""Exp 9 changes 2 and 4: choose the closed-loop reference gain in the v2 sim, then apply the
threshold rule. Both rules were fixed before this ran:
  gain:      highest 1 cm success over GAINS (200 targets, fitted_delta = v2 + randomization);
             ties -> lowest mean tip distance over 1-2 s.
  threshold: if that reference reaches >= 80% at 1 cm, the primary threshold stays 1 cm,
             otherwise it becomes 2 cm.

Run from the repo root:  .venv/bin/python -m experiments.reference_gain
"""

import numpy as np

import config
from sim.reach_env import ReachEnv
from sim.reach_reference import Reference

GAINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
EPISODES = 200
VARIANT = "fitted_delta"


def run(gain):
    env = ReachEnv(**config.REACH_VARIANTS[VARIANT])
    reference = Reference(env, gain)
    window_max, window_mean, stops = [], [], 0
    for episode in range(EPISODES):
        obs, info = env.reset(seed=config.TRAIN_EVAL_SEED_OFFSET + episode)
        reference.reset(info["target"], obs[:4])
        window = []
        while True:
            obs, _, terminated, truncated, info = env.step(reference.act(obs[:4]))
            if env.step_count >= env.success_from_step:
                window.append(info["distance"])
            if terminated or truncated:
                break
        if info["safety_stop"]:
            stops += 1
            window_max.append(1.0)
            window_mean.append(1.0)
        else:
            window_max.append(max(window))
            window_mean.append(float(np.mean(window)))
    window_max = np.array(window_max)
    return {"gain": gain, "success_1cm": float(np.mean(window_max <= 0.01)),
            "success_2cm": float(np.mean(window_max <= 0.02)),
            "mean_window_distance_m": float(np.mean(window_mean)), "safety_stops": stops}


def main():
    results = []
    for gain in GAINS:
        r = run(gain)
        results.append(r)
        print(f"gain {gain:.2f}: 1 cm {r['success_1cm']:.1%}, 2 cm {r['success_2cm']:.1%}, "
              f"mean dist 1-2 s {r['mean_window_distance_m'] * 100:.2f} cm, safety stops {r['safety_stops']}",
              flush=True)
    best = max(results, key=lambda r: (r["success_1cm"], -r["mean_window_distance_m"]))
    threshold = 0.01 if best["success_1cm"] >= 0.8 else 0.02
    print(f"\nChosen gain: {best['gain']} ({best['success_1cm']:.1%} at 1 cm). "
          f"Primary threshold by the rule: {threshold * 100:.0f} cm")


if __name__ == "__main__":
    main()
