"""Step 6 Gate 0 (pre-registered, LAB_NOTES 2026-11-23): MJX-coarse vs CPU-fine parity of the SFT actor.

The SFT GRU (policies/rl_pickup/sft.npz, JAX forward of sim/pickup_rl.actor_step) drives sim/pickup_rl_mjx.PickupRLMJX
(coarse cup, simulated sensors) on seed 3900's 64 draws from v7_start + jitter, max 300 steps, deterministic (the
action means). Compared with Gate 1's sensor arms on the native MuJoCo fine cup (same actor, same draws,
experiments/rl_pickup/gate1.py, outputs/rl_pickup/gate1_sft.log): clean 45 / 64, moderate 32 / 64.
Rule: |MJX - CPU| <= 10 points on clean; moderate descriptive. The sensor noise draws differ (JAX vs numpy RNG).
IMPL = "jax" runs on the Mac CPU; training uses Warp on the GPU (its jax / warp equivalence: LAB_NOTES 5a.8 / 4b).

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.mjx_parity
"""

import time

import numpy as np

import config

ACTOR = config.POLICY_DIR / "rl_pickup" / "sft.npz"
SEED = 3900
N = 64
MAX_STEPS = 300
IMPL = "jax"
CPU_RESULT = {"clean": 45, "moderate": 32}          # Gate 1 (a) arms, outputs/rl_pickup/gate1_sft.log
SEVERITIES = ("clean", "moderate")
MARGIN = 10


def run(env, W, episodes, sev, key):
    import jax
    import jax.numpy as jnp
    from sim.pickup_rl import HIDDEN, actor_step
    from sim.pickup_rl_mjx import CODE
    n = episodes.start.shape[0]
    states = jax.vmap(lambda ep, k: env.reset_from(ep, k, sev))(episodes, jax.random.split(key, n))

    def body(carry, k):
        states, h, outcome, steps = carry
        a, _, h = jax.vmap(lambda hh, o: actor_step(jnp, W, hh, o))(h, states.obs)
        new, _, done, info = jax.vmap(env.step)(states, a, jax.random.split(k, n))
        first = (outcome == 0) & done
        outcome = jnp.where(first, info["outcome"], outcome)
        steps = jnp.where(first, new.env.step_count, steps)
        return (new, h, outcome, steps), None

    step = jax.jit(lambda c, k: body(c, k))
    carry = (states, jnp.zeros((n, HIDDEN)), jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.int32))
    t0 = time.time()
    for i, k in enumerate(jax.random.split(jax.random.fold_in(key, 1), MAX_STEPS)):
        carry, _ = step(carry, k)
        if i == 0:
            print(f"    compiled + first step {time.time() - t0:.0f} s", flush=True)
    outcome, steps = np.asarray(carry[2]), np.asarray(carry[3])
    return outcome == CODE["success"], steps, outcome


def main():
    import jax
    import jax.numpy as jnp
    from experiments.pickup.teacher_cpu import make_job_data
    from sim.pickup_e2e import v7_episodes
    from sim.pickup_rl import load_actor
    from sim.pickup_rl_mjx import OUTCOMES, PickupRLMJX, episodes_from_draws
    from sim.sensor_model import SEVERITIES as ALL
    t0 = time.time()
    draws, _ = make_job_data(seed=SEED)
    episodes = episodes_from_draws(v7_episodes(draws, SEED)[:N])
    # No nudges: the CPU arms are unnudged. (The first run of this check left the env's training default, NUDGE_P =
    # 0.5, on: half the MJX episodes were shoved mid-episode. Own bug, LAB_NOTES Step 6 Gate 0.)
    env = PickupRLMJX(impl=IMPL, steps=MAX_STEPS, nudge_p=0.0)
    W = {k: jnp.asarray(v) for k, v in load_actor(ACTOR).items()}
    print(f"Gate 0 MJX parity: actor {ACTOR}, seed {SEED}, n={N}, impl {IMPL}, coarse cup", flush=True)
    for name in SEVERITIES:
        ok, steps, outcome = run(env, W, episodes, ALL.index(name), jax.random.PRNGKey(SEED))
        gap = 100 * (ok.sum() - CPU_RESULT[name]) / N
        verdict = ("PASS" if abs(gap) <= MARGIN else "FAIL") if name == "clean" else "descriptive"
        print(f"  {name:8s}: MJX {ok.sum()}/{N} ({ok.mean():.0%}), median steps {np.median(steps[ok]) if ok.any() else 0:.0f}, "
              f"outcomes {dict(zip(OUTCOMES[1:], [int((outcome == c).sum()) for c in range(1, 4)]))}; CPU fine "
              f"{CPU_RESULT[name]}/{N}; MJX - CPU = {gap:+.1f} points -> {verdict}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
