"""Step 5b run 8: the "approached" start pool: real post-approach states. Sim only.

Full-start episodes with the env's full randomization (hidden lift sag, frictions, torque, latency, ball-observation
bias) run the teacher's scripted approach (sim/pickup_ik.py lookup on the SEEN ball: hover 8 cm above the pre-grasp
with the jaw open, straight down, close the jaw to the pre-grasp opening in place, SETTLE_STEPS at rest). The state at
the handoff is kept with its hidden lift offset, ball-observation bias and the ball's original start: run 8 trains the
grasp policy on exactly what the teacher hands it (sag not cancelled, balls nudged as the approach nudges them).
Episodes where the approach did not arrive or the ball was knocked away are dropped.

Run from the repo root:  .venv/bin/python -m experiments.pickup.approached_pool
Output: config.PICKUP_APPROACHED_POOL (outputs/, shipped to Modal by experiments/gpu/modal_pickup.py).
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import config
from sim.pickup_env_mjx import PickupMJX
from sim.pickup_ik import PregraspLookup

EPISODES = 512                 # ~10 min per batch of 256 on the Mac CPU (2048 would take ~80 min)
BATCH = 256
SETTLE_STEPS = 10
MAX_STEPS = 140
SEED = 4242


def main():
    env = PickupMJX(impl="jax")
    lookup = PregraspLookup()

    def episode(key):
        e = env.sample_episode(key, 1.0)
        full = jnp.clip(jnp.asarray((1381, 1994, 2982, 1261, 2048, 3200), jnp.float32), env.low, env.high)
        e = e._replace(kind=jnp.array(0), start=jnp.where(e.kind == 0, e.start, full))   # always the full start
        state, _ = env.reset_from(e, jax.random.fold_in(key, 1))
        ball0 = state.data.xpos[env.ball_body][:2]
        seen = env.from_ruler(env.to_ruler(ball0) + e.ball_bias)
        target, hover, _ = lookup(seen)
        target, hover = jnp.clip(target, env.low, env.high), jnp.clip(hover, env.low, env.high).at[5].set(3200.0)
        stages = jnp.stack([hover, target.at[5].set(3200.0), target])

        def body(c, t):
            state, stage, settle, done, failed = c
            diff = stages[stage] - state.goal_counts
            stage = jnp.where((jnp.max(jnp.abs(diff)) < 1) & (stage < 2), stage + 1, stage)
            diff = stages[stage] - state.goal_counts
            at_target = (stage == 2) & (jnp.max(jnp.abs(diff)) < 1)
            action = jnp.where(at_target, 0.0, diff / jnp.maximum(jnp.max(jnp.abs(diff) / env.max_delta), 1.0) / env.max_delta)
            new, _, _, term, _, info = env.step(state, action, jax.random.fold_in(key, t + 10))
            keep_going = ~done
            state = jax.tree.map(lambda a, b: jnp.where(keep_going, a, b), new, state)
            settle = settle + (keep_going & at_target)
            failed = failed | (keep_going & term)
            done = done | (settle >= SETTLE_STEPS) | failed
            return (state, stage, settle, done, failed), None

        init = (state, jnp.array(0), jnp.array(0), jnp.array(False), jnp.array(False))
        (state, stage, settle, done, failed), _ = jax.lax.scan(body, init, jnp.arange(MAX_STEPS))
        keep = (settle >= SETTLE_STEPS) & ~failed
        return keep, state.data.qpos, state.data.qvel, state.goal_counts, e.lift_offset, e.ball_bias, ball0

    run = jax.jit(jax.vmap(episode))
    keys = jax.random.split(jax.random.PRNGKey(SEED), EPISODES)
    parts, started = [], time.time()
    for first in range(0, EPISODES, BATCH):
        keep, *rest = jax.device_get(run(keys[first:first + BATCH]))
        parts.append([np.asarray(a)[np.asarray(keep)] for a in rest])
        print(f"episodes {first}-{first + BATCH - 1}: kept {int(np.sum(keep))}, {time.time() - started:.0f} s", flush=True)
        qpos, qvel, goal, lift, bias, ball0 = (np.concatenate([p[i] for p in parts]) for i in range(6))
        np.savez(config.PICKUP_APPROACHED_POOL, qpos=qpos, qvel=qvel, goal=goal, lift_offset=lift, ball_bias=bias,
                 ball_start=ball0)                                  # saved after every batch
    print(f"{len(qpos)} approached states of {EPISODES} -> {config.PICKUP_APPROACHED_POOL}")


if __name__ == "__main__":
    main()
