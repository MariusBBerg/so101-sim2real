"""GPU port stage A: train PPO (experiments/gpu/ppo.py) on the batched MJX reach env.

Normally runs on Modal (experiments/gpu/modal_reach.py, impl="warp"). Locally, for a short check
on the Mac (impl="jax", slow):  .venv/bin/python -m experiments.gpu.train_reach_gpu
Settings: config.GPU_REACH_*. Writes seed<N>.npz (numpy_policy format) and seed<N>.json.

After training, each seed is scored in its OWN sim (the MJX env, 200 fresh episodes,
deterministic), with the same metrics as experiments/train_reach.evaluate. The key test, the
same policy in the CPU env, is experiments/gpu/eval_reach_cpu.py.
"""

import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

import config
from experiments.gpu import numpy_policy, ppo
from sim.reach_env_mjx import ReachMJX

TABLE_DISTANCE = 1.0  # as experiments/train_reach.py


def make_env(impl, n_envs):
    if impl == "warp":
        return ReachMJX("warp", naconmax=config.GPU_WARP_CONTACTS_PER_ENV * n_envs,
                        njmax=config.GPU_WARP_NJMAX)
    return ReachMJX(impl)


def evaluate_own_sim(env, params, episodes=config.TRAIN_EVAL_EPISODES, seed=config.TRAIN_EVAL_SEED_OFFSET):
    """Deterministic policy on fresh episodes in the MJX env (train_reach.evaluate's metrics)."""
    keys = jax.random.split(jax.random.PRNGKey(seed), episodes)
    state, obs = jax.jit(jax.vmap(env.reset))(keys)
    step = jax.jit(jax.vmap(env.step))
    alive = np.ones(episodes, bool)
    stopped = np.zeros(episodes, bool)
    window = [[] for _ in range(episodes)]
    goals = [[] for _ in range(episodes)]
    for t in range(env.steps_per_episode):
        action = jnp.clip(ppo.mlp(params["pi"], obs), -1, 1)
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), t), episodes)
        state, obs, _, terminated, _, info = step(state, action, keys)
        distance, terminated, goal = map(np.asarray, (info["distance"], terminated, state.goal))
        for i in np.flatnonzero(alive):
            if t + 1 >= env.success_from_step:
                window[i].append(distance[i])
                goals[i].append(goal[i])
            if terminated[i]:
                stopped[i] = True
                alive[i] = False
    window_mean, window_max, chatter = [], [], []
    for i in range(episodes):
        if len(goals[i]) > 1:
            chatter.append(float(np.degrees(np.std(goals[i], axis=0)).max()))
        if stopped[i]:
            window_mean.append(TABLE_DISTANCE)
            window_max.append(TABLE_DISTANCE)
        else:
            window_mean.append(float(np.mean(window[i])))
            window_max.append(float(np.max(window[i])))
    window_max = np.array(window_max)
    return {"mean_window_distance_m": float(np.mean(window_mean)),
            "success_1cm": float(np.mean(window_max <= 0.01)),
            "success_2cm": float(np.mean(window_max <= 0.02)),
            "safety_stops": int(stopped.sum()),
            "chatter_deg": float(np.mean(chatter)) if chatter else float("nan"),
            "episodes": episodes}


def train_and_save(seed, steps, impl, out_dir, log=print):
    out_dir = pathlib.Path(out_dir)
    n_envs, n_steps = config.GPU_REACH_ENVS, config.GPU_REACH_ROLLOUT
    env = make_env(impl, n_envs)
    log(f"impl {impl}, devices {jax.devices()}, {steps:,} steps, {n_envs} envs x {n_steps} steps")
    params, history, timing = ppo.train(env, seed, steps, n_envs, n_steps, log)
    numpy_policy.save(out_dir / f"seed{seed}.npz", params)
    start = time.time()
    own = evaluate_own_sim(make_env(impl, config.TRAIN_EVAL_EPISODES), params)
    timing["own_sim_eval_s"] = round(time.time() - start, 1)
    result = {"seed": seed, "impl": impl, "timing": timing, "own_sim": own, "history": history}
    (out_dir / f"seed{seed}.json").write_text(json.dumps(result, indent=2))
    log(f"done: {json.dumps({'timing': timing, 'own_sim': own})}")
    return {"timing": timing, "own_sim": own}


def benchmark(impl, batch_sizes, seconds=20):
    """Env steps/s with random actions (reset excluded), and reset time, per batch size."""
    out = {"devices": str(jax.devices())}
    for n in batch_sizes:
        env = make_env(impl, n)
        reset = jax.jit(jax.vmap(env.reset))
        step = jax.jit(jax.vmap(env.step))
        keys = jax.random.split(jax.random.PRNGKey(0), n)
        t0 = time.time()
        state, obs = reset(keys)
        jax.block_until_ready(obs)
        compile_reset = time.time() - t0
        t0 = time.time()
        state, obs = reset(keys)
        jax.block_until_ready(obs)
        reset_s = time.time() - t0
        actions = jax.random.uniform(keys[0], (n, 4), minval=-1, maxval=1)
        jax.block_until_ready(step(state, actions, keys))
        t0, count = time.time(), 0
        while time.time() - t0 < seconds:
            state, obs, *_ = step(state, actions * 0.1, keys)
            count += 1
        jax.block_until_ready(obs)
        elapsed = time.time() - t0
        out[n] = {"env_steps_per_s": round(count * n / elapsed),
                  "physics_ticks_per_s": round(count * n * config.REACH_PHYSICS_STEPS / elapsed),
                  "reset_s": round(reset_s, 3), "compile_reset_s": round(compile_reset, 1)}
        print(n, out[n], flush=True)
    return out


def main():
    out = config.ROOT / "outputs" / "gpu_reach_local"
    out.mkdir(parents=True, exist_ok=True)
    print(train_and_save(0, config.GPU_REACH_LOCAL_STEPS, "jax", out))


if __name__ == "__main__":
    main()
