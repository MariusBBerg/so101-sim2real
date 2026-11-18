"""Exp 9 sim-to-sim cross-check (pre-registered): each selected policy scored in BOTH sims.

(a) stock_delta in the fitted sim, (b) fitted_delta in the stock sim, plus each in its own
sim (should reproduce results.json exactly: same eval episodes, deterministic policy).
Same scoring as training: experiments.train_reach.evaluate, 200 episodes, seeds 100000+.

Run from the repo root:  .venv/bin/python -m experiments.cross_sim
Output: policies/cross_sim.json
"""

import json

from stable_baselines3 import PPO

import config
from experiments.train_reach import evaluate

POLICIES = ("stock_delta", "fitted_delta")
SIMS = ("stock_delta", "fitted_delta")  # env settings of each variant (fitted: with randomization)


def main():
    out = {}
    for name in POLICIES:
        results = json.loads((config.POLICY_DIR / name / "results.json").read_text())
        seed = results["selected_seed"]
        policy = PPO.load(config.POLICY_DIR / name / f"seed{seed}.zip", device="cpu")
        out[name] = {"seed": seed}
        for sim in SIMS:
            scores = evaluate(policy, sim)
            out[name][sim] = scores
            print(f"policy {name} seed {seed} in sim {sim}: 1 cm {scores['success_1cm']:.1%}, "
                  f"2 cm {scores['success_2cm']:.1%}, mean dist {scores['mean_window_distance_m'] * 100:.2f} cm, "
                  f"safety stops {scores['safety_stops']}, chatter {scores['chatter_deg']:.2f} deg", flush=True)
    (config.POLICY_DIR / "cross_sim.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
