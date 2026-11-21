"""Step 5b run 4: build the "pinched" start pool (a reverse curriculum step). Sim only.

From every claw start (sim/pickup_env_mjx.start_pools()["scoop"]) a scripted claw runs in the pickup env with nominal
physics (no lift offset, nominal friction / torque / acceleration): close the jaw to CLOSE_COUNT (pinch the ball
against the rim), then move toward the high start pose with the jaw held. Every SNAPSHOT_EVERY steps of the lift, a
state where the ball is carried (near or in the cup) more than MIN_HEIGHT_M up is kept: the full physics state
(qpos, qvel) and the goal counts. The env starts some episodes there ("pinched"), so the policy first learns
pinched -> carry -> release, and the grasp only has to reach a state it already knows how to finish.
(Scripted check on the claw pool: 9 / 40 balls lifted > 3 cm, 1 / 40 full successes.)

Run from the repo root:  .venv/bin/python -m experiments.pickup.pinched_pool
Output: config.PICKUP_PINCHED_POOL (outputs/, shipped to Modal by experiments/gpu/modal_pickup.py).
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import config
from sim.pickup_env_mjx import START_POSE, PickupMJX

CLOSE_COUNT = 2380
CLOSE_STEPS = 14
LIFT_STEPS = 30
SNAPSHOT_EVERY = 3
MIN_HEIGHT_M = 0.015
BATCH = 128


def main():
    env = PickupMJX(impl="jax")
    n = env.scoop_poses.shape[0]
    up = jnp.asarray(START_POSE, jnp.float32).at[5].set(float(CLOSE_COUNT))

    def episode(i):
        e = env.sample_episode(jax.random.PRNGKey(0), 0.0)
        e = e._replace(kind=jnp.array(1), pool_index=i, start=env.scoop_poses[i], target=env.scoop_poses[i],
                       lift_offset=jnp.array(0.0),
                       torque_scale=jnp.array(1.0), jaw_friction=jnp.array(1.0), ball_slide=jnp.array(0.6),
                       ball_roll=jnp.array(1e-4), acceleration=jnp.array(1.0), joint_friction=jnp.ones(6),
                       delay_ticks=jnp.array(15), ball_bias=jnp.zeros(2))
        state, _ = env.reset_from(e, jax.random.PRNGKey(1))
        close = state.goal_counts.at[5].set(float(CLOSE_COUNT))

        def body(state, t):
            target = jnp.where(t < CLOSE_STEPS, close, up)
            action = jnp.clip((target - state.goal_counts) / env.max_delta, -1, 1)
            state, _, _, done, _, info = env.step(state, action, jax.random.PRNGKey(2))
            keep = (info["carried"] & (info["height"] > MIN_HEIGHT_M) & (info["outcome"] == 0)
                    & (t >= CLOSE_STEPS) & ((t - CLOSE_STEPS) % SNAPSHOT_EVERY == 0))
            return state, (keep, state.data.qpos, state.data.qvel, state.goal_counts)

        _, out = jax.lax.scan(body, state, jnp.arange(CLOSE_STEPS + LIFT_STEPS))
        return out

    run = jax.jit(jax.vmap(episode))
    keep_all, qpos_all, qvel_all, goal_all, source = [], [], [], [], []
    started = time.time()
    for first in range(0, n, BATCH):
        idx = jnp.arange(first, min(first + BATCH, n))
        keep, qpos, qvel, goal = jax.device_get(run(idx))
        rows = np.argwhere(keep)
        keep_all.append(len(rows))
        qpos_all.append(qpos[rows[:, 0], rows[:, 1]])
        qvel_all.append(qvel[rows[:, 0], rows[:, 1]])
        goal_all.append(goal[rows[:, 0], rows[:, 1]])
        source.append(np.asarray(idx)[rows[:, 0]])
        print(f"claw starts {first}-{first + len(idx) - 1}: {len(rows)} pinched states, "
              f"{len(set(np.asarray(idx)[rows[:, 0]].tolist()))} starts pinched, {time.time() - started:.0f} s", flush=True)
    out = {"qpos": np.concatenate(qpos_all), "qvel": np.concatenate(qvel_all), "goal": np.concatenate(goal_all),
           "source": np.concatenate(source)}
    config.PICKUP_PINCHED_POOL.parent.mkdir(exist_ok=True)
    np.savez(config.PICKUP_PINCHED_POOL, **out)
    print(f"{len(out['qpos'])} pinched states from {len(set(out['source'].tolist()))} of {n} claw starts -> "
          f"{config.PICKUP_PINCHED_POOL}")


if __name__ == "__main__":
    main()
