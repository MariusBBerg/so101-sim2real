"""GPU port stage B2: train PPO (experiments/gpu/ppo_throw.py) on the MJX throw env (env v4).

Normally on Modal (experiments/gpu/modal_throw.py::train, Warp). Local smoke run (impl="jax", tiny):
    .venv/bin/python -m experiments.gpu.train_throw_gpu smoke
Writes seed<N>.npz (numpy_policy format: pi_w0.., vf_w0.., log_std) and seed<N>.json (history).
The gate is the CPU env with the fine cup: experiments/gpu/eval_throw_cpu.py.
"""

import json
import pathlib
import sys
import time

import jax
import numpy as np

import config
from experiments.gpu import numpy_policy, ppo_throw
from experiments.gpu.throw_gpu import make_env


def train_and_save(seed, steps, impl, constants, out_dir, log=print, params0=None, n_envs=None, n_steps=None):
    out_dir = pathlib.Path(out_dir)
    n_envs = n_envs or config.GPU_THROW_ENVS
    n_steps = n_steps or config.GPU_THROW_ROLLOUT
    env = make_env(impl, n_envs, constants)
    log(f"impl {impl}, devices {jax.devices()}, {steps:,} steps, {n_envs} envs x {n_steps} steps, "
        f"warm start {params0 is not None}")

    def checkpoint(i, params, history):
        numpy_policy.save(out_dir / f"seed{seed}.npz", params)
        (out_dir / f"seed{seed}.json").write_text(json.dumps({"seed": seed, "history": history}))

    params, history, timing = ppo_throw.train(env, seed, steps, n_envs, n_steps, log,
                                              params0=params0, checkpoint=checkpoint)
    numpy_policy.save(out_dir / f"seed{seed}.npz", params)
    result = {"seed": seed, "impl": impl, "warm_start": params0 is not None, "timing": timing,
              "history": history}
    (out_dir / f"seed{seed}.json").write_text(json.dumps(result))
    log(f"done: {json.dumps(timing)}")
    return {"timing": timing, "last": history[-1]}


def evaluate_gpu(env, params, episodes, seed=0):
    """The gate's 300 targets in the GPU env (description only, not the gate): deterministic policy
    (mean, clipped), randomization drawn by JAX (other draws than the CPU episodes), same targets.
    Returns rows in eval_throw_cpu's format."""
    import jax.numpy as jnp

    from experiments.gpu.ppo import mlp
    from sim.throw_env_mjx import OUTCOMES
    n = len(episodes)
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    draws = jax.vmap(env.sample_episode)(keys)
    draws = draws._replace(target_x=jnp.asarray([t for _, t in episodes], draws.target_x.dtype))
    state, obs = jax.jit(jax.vmap(env.reset_from))(draws, jnp.zeros((n, 6)))
    step = jax.jit(jax.vmap(env.step))
    params = jax.tree.map(jnp.asarray, params)
    rows = [None] * n
    for k in range(80):
        action = jnp.clip(mlp(params["pi"], obs), -1, 1)
        action = jnp.concatenate([action, jnp.zeros((n, 1), action.dtype)], axis=1)
        state, obs, _, terminated, _, info = step(state, action, jax.random.split(jax.random.fold_in(keys[0], k), n))
        terminated = np.asarray(terminated)
        info = {key: np.asarray(v) for key, v in info.items()}
        for i in np.flatnonzero(terminated):
            if rows[i] is None:
                rows[i] = {"seed": i, "target_x": episodes[i][1], "outcome": OUTCOMES[int(info["outcome"][i])],
                           "distance": float(info["distance"][i]), "landing_x": float(info["landing"][i][0])}
        if all(r is not None for r in rows):
            break
    return rows


def smoke():
    from sim.throw_env_mjx import cpu_constants
    out = config.ROOT / "outputs" / "gpu_throw_local"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    print(ppo_throw.cold_start(make_env("jax", 8, cpu_constants()), 8, 16, 1))
    print(train_and_save(0, 2 * 8 * 16, "jax", cpu_constants(), out, n_envs=8, n_steps=16))
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    {"smoke": smoke}[sys.argv[1]]()
