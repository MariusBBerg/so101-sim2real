"""Step 6 Stage 2: local smoke test of experiments/rl_pickup/ppo_rnn.py (MJX "jax" impl on the CPU; not a run).

Tiny: 4 envs, 12-step episodes, 2 critic warm-up iterations then 3 PPO iterations, eval on 4 seed-3900 draws.
Checks: the actor and log std unchanged through the warm-up; changed after PPO; KL to SFT ~0 at the first PPO update
(the actor IS the SFT actor then); all losses finite; a checkpoint round-trips.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.ppo_smoke
"""

import pickle

import jax
import jax.numpy as jnp
import numpy as np

import config


def main():
    from experiments.rl_pickup import ppo_rnn
    from sim.pickup_rl import load_actor
    from sim.pickup_rl_mjx import PickupRLMJX, episodes_from_draws
    T = config.RL_PICKUP_PPO
    T.update(minibatch_episodes=2, epochs=2, critic_warmup_max=2, critic_warmup_ev=2.0, eval_every=4,
             checkpoint_every=5)
    n, steps = 4, 12
    sft = load_actor(config.POLICY_DIR / "rl_pickup" / "sft.npz")
    data = np.load(config.ROOT / "outputs" / "rl_pickup" / "val3900_draws.npz", allow_pickle=True)
    draws = list(data["draws"])[:n]
    env = PickupRLMJX(impl="jax", steps=steps)
    blobs = []
    params, fixed, norm, history = ppo_rnn.train(
        env, sft, seed=0, iterations=5, n_envs=n, steps=steps, eval_episodes=episodes_from_draws(draws),
        eval_sev=jnp.array([0, 0, 1, 1]), checkpoint=lambda b, i, h: blobs.append(b))
    warm = [h for h in history if h["phase"] == "warmup"]
    ppo = [h for h in history if h["phase"] == "ppo"]
    print(f"warm-up iterations {len(warm)}, ppo iterations {len(ppo)}")
    final = ppo_rnn.export_actor(params, fixed)
    moved = max(float(np.abs(final[k] - sft[k]).max()) for k in final)
    print(f"actor max |change| vs SFT after PPO: {moved:.2e} (must be > 0)")
    print(f"first PPO update: logp replay error {ppo[0]['logp_replay_error']:.2e} (must be ~0), kl_sft "
          f"{ppo[0]['kl_sft']:.2e}, approx_kl {ppo[0]['approx_kl']:.2e}, clipfrac {ppo[0]['clipfrac']:.3f}")
    finite = all(np.isfinite(v) for h in history for k, v in h.items()
                 if isinstance(v, float) and not k.endswith("steps_median"))     # NaN there = no success yet
    print(f"all metrics finite: {finite}; val keys: {[k for k in history[-1] if k.startswith('val_')]}")
    saved = pickle.loads(blobs[-1])
    print(f"checkpoint: iteration {saved['iteration']}, phase {saved['phase']}, actor keys {len(saved['actor'])}")
    # Run 2's path: start from the checkpoint, nudge ramp, validation with nudge quarters.
    T.update(nudge_cfg_start=(1.0, 1.0, 0.03, 0.10, 0.015, 0.04), nudge_cfg=(1.0, 1.0, 0.03, 0.10, 0.03, 0.06),
             nudge_ramp_iterations=2, eval_every=2)
    _, _, _, h3 = ppo_rnn.train(env, sft, seed=2, iterations=2, n_envs=n, steps=steps,
                                eval_episodes=episodes_from_draws(draws), eval_sev=jnp.array([0, 0, 1, 1]),
                                eval_nudge=jnp.array([False, True, False, True]), init=blobs[-1])
    print(f"init run: phases {[h['phase'] for h in h3]} (must be ppo only), nudge_dist_hi "
          f"{[round(h['nudge_dist_hi'], 3) for h in h3]} (ramping), val keys with nudge: "
          f"{[k for k in h3[-1] if 'nudge' in k]}")
    for k in ("nudge_cfg_start", "nudge_cfg", "nudge_ramp_iterations"):
        T.pop(k)
    # Warm-up must not move the actor: re-run 2 warm-up iterations only and compare.
    T.update(critic_warmup_max=10)
    p2, f2, _, h2 = ppo_rnn.train(env, sft, seed=1, iterations=2, n_envs=n, steps=steps)
    same = max(float(np.abs(ppo_rnn.export_actor(p2, f2)[k] - sft[k]).max()) for k in sft)
    print(f"after 2 warm-up-only iterations: actor max |change| {same:.1e} (must be 0), log std "
          f"{np.asarray(p2['pi']['log_std']).round(2)}")


if __name__ == "__main__":
    main()
