"""PPO in JAX for the batched pickup teacher env (sim/pickup_env_mjx.py), Step 5b. Settings: config.PICKUP_TRAIN.

Adapted from experiments/gpu/ppo_throw.py (unchanged). Differences: 6 actions; every step is a decision (no flight
steps, plain GAE); success = outcome "success"; checkpoints carry the optimizer state and the iteration so a
preempted Modal run resumes where it stopped (a resumed run draws other random numbers than an uninterrupted one).
Truncation never happens (the env ends with "timeout" as a terminal outcome; t / T is in the observation).
"""

import gc
import math
import pickle
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import config
from experiments.gpu.ppo import Adam, adam_init, init_mlp, mlp
from sim.pickup_env_mjx import CODE

T = config.PICKUP_TRAIN
N_ACT = 6
BUFFER_OVERFLOW_BITS = 1 | 2 | 4 | 8 | 16    # mujoco_warp OverflowType (as ppo_throw)
ITERATION_BITS = 512


def init_params(key, n_obs):
    k_pi, k_vf = jax.random.split(key)
    return {"pi": init_mlp(k_pi, (n_obs, *T["hidden"], N_ACT), 0.01),
            "vf": init_mlp(k_vf, (n_obs, *T["hidden"], 1), 1.0),
            "log_std": jnp.full(N_ACT, T["log_std_init"], jnp.float32)}


def log_std_of(params):
    return jnp.clip(params["log_std"], *T["log_std_range"])


def log_prob(params, obs, action):
    mean = mlp(params["pi"], obs)
    log_std = log_std_of(params)
    return jnp.sum(-0.5 * ((action - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi), axis=-1)


def entropy(params):
    return jnp.sum(log_std_of(params) + 0.5 * math.log(2 * math.pi * math.e))


def value(params, obs):
    return mlp(params["vf"], obs)[..., 0]


def _clip(tree):
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree.leaves(tree)))
    return jax.tree.map(lambda g: g * jnp.minimum(1.0, T["max_grad_norm"] / (norm + 1e-6)), tree)


def adam_step(params, grads, opt, lr):
    # Policy (pi + log_std) and value gradients clipped separately (run 4, fresh-eyes audit: one global norm let the
    # value loss shrink the policy's step).
    grads = {"pi": _clip({"pi": grads["pi"], "log_std": grads["log_std"]})["pi"],
             "log_std": _clip({"pi": grads["pi"], "log_std": grads["log_std"]})["log_std"],
             "vf": _clip(grads["vf"])}
    t = opt.t + 1
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, opt.m, grads)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g ** 2, opt.v, grads)
    c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
    params = jax.tree.map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + 1e-5), params, m, v)
    return params, Adam(m, v, t)


def loss_fn(params, batch):
    obs, action, old_logp, advantage, returns = batch
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    ratio = jnp.exp(log_prob(params, obs, action) - old_logp)
    pg_loss = -jnp.mean(jnp.minimum(advantage * ratio, advantage * jnp.clip(ratio, 1 - T["clip"], 1 + T["clip"])))
    value_loss = jnp.mean((returns - value(params, obs)) ** 2)
    return pg_loss + T["vf_coef"] * value_loss - T["ent_coef"] * entropy(params), (pg_loss, value_loss)


def update(params, opt, batch, key, lr):
    n = batch[0].shape[0]
    size = min(T["minibatch"], n)
    n_mb = n // size

    def epoch(carry, key):
        def minibatch(carry, idx):
            params, opt = carry
            mb = jax.tree.map(lambda x: x[idx], batch)
            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
            params, opt = adam_step(params, grads, opt, lr)
            return (params, opt), aux
        order = jax.random.permutation(key, n)[:n_mb * size].reshape(n_mb, size)
        return jax.lax.scan(minibatch, carry, order)

    (params, opt), (pg, vl) = jax.lax.scan(epoch, (params, opt), jax.random.split(key, T["epochs"]))
    return params, opt, {"pg_loss": pg.mean(), "value_loss": vl.mean()}


def gae(rewards, values, dones, last_value):
    def body(carry, xs):
        next_value, next_adv = carry
        reward, val, done = xs
        not_done = 1.0 - done.astype(jnp.float32)
        delta = reward + T["gamma"] * next_value * not_done - val
        adv = delta + T["gamma"] * T["gae_lambda"] * not_done * next_adv
        return (val, adv), adv
    _, advantages = jax.lax.scan(body, (last_value, jnp.zeros_like(last_value)), (rewards, values, dones), reverse=True)
    return advantages, advantages + values


def where_done(done, new, old):
    """Per-env merge; Warp's shared buffers (no env dimension) keep the old ones (as experiments/gpu/throw_gpu.py)."""
    def pick(n, o):
        if n.ndim == 0 or n.shape[0] != done.shape[0]:
            return o
        return jnp.where(done.reshape(done.shape + (1,) * (n.ndim - 1)), n, o)
    return jax.tree.map(pick, new, old)


def overflow_counts(data):
    impl = getattr(data, "_impl", None)
    if impl is None or not hasattr(impl, "overflow"):
        return jnp.zeros(()), jnp.zeros(())
    flags = jnp.asarray(impl.overflow)
    return ((flags & BUFFER_OVERFLOW_BITS) != 0).sum(), ((flags & ITERATION_BITS) != 0).sum()


class Runner(NamedTuple):
    params: dict
    opt: Adam
    env_state: object
    obs: jax.Array
    episode_return: jax.Array
    key: jax.Array
    iteration: jax.Array


def make_train(env, n_envs, n_steps, iterations):
    reset = jax.vmap(env.reset, in_axes=(0, None))
    step = jax.vmap(env.step)

    def init(key):
        k_params, k_env, key = jax.random.split(key, 3)
        env_state, obs = reset(jax.random.split(k_env, n_envs), 0.0)
        params = init_params(k_params, obs.shape[-1])
        return Runner(params, adam_init(params), env_state, obs, jnp.zeros(n_envs), key, jnp.array(0, jnp.int32))

    def rollout(params, env_state, obs, episode_return, key, deterministic=False, level=1.0):
        def env_step(carry, key):
            env_state, obs, episode_return = carry
            k_act, k_env, k_reset = jax.random.split(key, 3)
            mean = mlp(params["pi"], obs)
            action = mean if deterministic else mean + jnp.exp(log_std_of(params)) * jax.random.normal(k_act, mean.shape)
            logp, val = log_prob(params, obs, action), value(params, obs)
            env_state, next_obs, reward, terminated, truncated, info = step(env_state, action,
                                                                            jax.random.split(k_env, n_envs))
            done = terminated | truncated
            episode_return = episode_return + reward
            fresh, fresh_obs = reset(jax.random.split(k_reset, n_envs), level)
            env_state = where_done(done, fresh, env_state)
            next_obs = jnp.where(done[:, None], fresh_obs, next_obs)
            out = (obs, action, logp, val, reward, done, jnp.where(done, info["outcome"], 0),
                   jnp.where(done, episode_return, 0.0), info["in_cup"], info["saturated"], info["refused"], info["kind"], info["carried"],
                   info["milestone_paid"])
            return (env_state, next_obs, jnp.where(done, 0.0, episode_return)), out
        return jax.lax.scan(env_step, (env_state, obs, episode_return), jax.random.split(key, n_steps))

    def iteration(runner):
        params, opt, env_state, obs, episode_return, key, it = runner
        key, k_roll, k_update = jax.random.split(key, 3)
        level = jnp.clip((it * n_envs * n_steps - T.get("curriculum_start_steps", 0)) / T["curriculum_steps"], 0.0, 1.0)
        (env_state, obs, episode_return), traj = rollout(params, env_state, obs, episode_return, k_roll, level=level)
        b_obs, b_act, b_logp, b_val, b_rew, b_done, b_outcome, b_return, b_in_cup, b_sat, b_refused, b_kind, b_carried, b_milestone = traj
        advantages, returns = gae(b_rew, b_val, b_done, value(params, obs))
        flat = lambda x: x.reshape((n_steps * n_envs,) + x.shape[2:])
        batch = tuple(map(flat, (b_obs, b_act, b_logp, advantages, returns)))
        lr0, lr1 = T["lr"]
        lr = lr0 + (lr1 - lr0) * jnp.minimum(it / max(iterations - 1, 1), 1.0)
        params, opt, losses = update(params, opt, batch, k_update, lr)
        episodes = b_done.sum()
        per = jnp.maximum(episodes, 1)
        overflow, iteration_limit = overflow_counts(env_state.data)
        metrics = {"episodes": episodes, "mean_return": b_return.sum() / per, "in_cup_share": b_in_cup.mean(),
                   "saturated_share": b_sat.mean(), "refused_share": b_refused.mean(), "lr": lr, "std": jnp.exp(log_std_of(params)).mean(),
                   "worlds_buffer_overflow": overflow, "worlds_iteration_limit": iteration_limit,
                   **{f"out_{name}": (b_done & (b_outcome == code)).sum() / per for name, code in CODE.items() if name},
                   # The real goal: success from the full start (kind 0), not the easy curriculum starts.
                   "success_full": (b_done & (b_kind == 0) & (b_outcome == CODE["success"])).sum()
                   / jnp.maximum((b_done & (b_kind == 0)).sum(), 1),
                   "success_scoop": (b_done & (b_kind == 1) & (b_outcome == CODE["success"])).sum()
                   / jnp.maximum((b_done & (b_kind == 1)).sum(), 1),
                   "success_seated": (b_done & (b_kind == 2) & (b_outcome == CODE["success"])).sum()
                   / jnp.maximum((b_done & (b_kind == 2)).sum(), 1), "level": level,
                   "carried_share": b_carried.mean(),
                   "success_pinched": (b_done & (b_kind == 3) & (b_outcome == CODE["success"])).sum()
                   / jnp.maximum((b_done & (b_kind == 3)).sum(), 1),
                   # First carried lift > 3 cm, per ended episode: the grasp working before full successes appear.
                   "milestone_claw": (b_done & (b_kind == 1) & b_milestone).sum() / jnp.maximum((b_done & (b_kind == 1)).sum(), 1),
                   "milestone_full": (b_done & (b_kind == 0) & b_milestone).sum() / jnp.maximum((b_done & (b_kind == 0)).sum(), 1),
                   "success_approach": (b_done & (b_kind == 4) & (b_outcome == CODE["success"])).sum()
                   / jnp.maximum((b_done & (b_kind == 4)).sum(), 1),
                   "milestone_approach": (b_done & (b_kind == 4) & b_milestone).sum() / jnp.maximum((b_done & (b_kind == 4)).sum(), 1),
                   "success_approached": (b_done & (b_kind == 5) & (b_outcome == CODE["success"])).sum()
                   / jnp.maximum((b_done & (b_kind == 5)).sum(), 1),
                   "milestone_approached": (b_done & (b_kind == 5) & b_milestone).sum() / jnp.maximum((b_done & (b_kind == 5)).sum(), 1),
                   **losses}
        return Runner(params, opt, env_state, obs, episode_return, key, it + 1), metrics

    return jax.jit(init), jax.jit(iteration), rollout


def train(env, seed, total_steps, log=print, checkpoint=None, resume=None, n_envs=None, n_steps=None):
    """Train one seed. checkpoint(blob: bytes, iteration, history) is called every T["checkpoint_every"] iterations;
    resume: a blob from checkpoint (params, optimizer, iteration, history) to continue from.
    n_envs, n_steps: override config.PICKUP_TRAIN (smoke tests only)."""
    n_envs, n_steps = n_envs or T["envs"], n_steps or T["rollout"]
    iterations = math.ceil(total_steps / (n_envs * n_steps))
    init, iteration, _ = make_train(env, n_envs, n_steps, iterations)
    start = time.time()
    runner = init(jax.random.PRNGKey(seed))
    history, first = [], 0
    if resume is not None:
        saved = pickle.loads(resume)
        params = jax.tree.map(jnp.asarray, saved["params"])
        if T.get("resume_log_std_floor") is not None:      # more exploration for a new task stage (run 7: approach)
            params["log_std"] = jnp.maximum(params["log_std"], T["resume_log_std_floor"])
        opt = jax.tree.map(jnp.asarray, saved["opt"])
        first, history = saved["iteration"], saved["history"]
        runner = runner._replace(params=params, opt=Adam(*opt), iteration=jnp.array(first, jnp.int32),
                                 key=jax.random.fold_in(runner.key, first))
        log(f"resumed at iteration {first}")
    jax.block_until_ready(runner.obs)
    for i in range(first, iterations):
        runner, metrics = iteration(runner)
        metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
        gc.collect()   # Warp's per-call scratch arrays (ppo_throw: run 1/2 ran out of memory without this)
        stats = jax.devices()[0].memory_stats() or {}
        metrics.update(gpu_bytes_in_use=float(stats.get("bytes_in_use", 0)), steps=(i + 1) * n_envs * n_steps,
                       wall_s=round(time.time() - start, 1), iteration=i + 1)
        history.append(metrics)
        if i % 5 == 0 or i == iterations - 1 or i < first + 10:
            log(f"iter {i + 1}/{iterations}: {metrics['steps']:,} steps, return {metrics['mean_return']:.2f}, "
                f"success full {metrics['success_full']:.3f} claw {metrics['success_scoop']:.3f} pinched {metrics['success_pinched']:.3f} "
                f"APPROACHED {metrics['success_approached']:.3f} (lift1st {metrics['milestone_approached']:.3f}), "
                f"approach {metrics['success_approach']:.3f}, lift1st claw {metrics['milestone_claw']:.3f} "
                f"approach {metrics['milestone_approach']:.3f} full {metrics['milestone_full']:.3f}, "
                f"level {metrics['level']:.2f}, carried {metrics['carried_share']:.3f}, refused {metrics['refused_share']:.3f} "
                f"knocked {metrics['out_knocked_away']:.3f} timeout {metrics['out_timeout']:.3f}, "
                f"in_cup {metrics['in_cup_share']:.3f}, sat {metrics['saturated_share']:.3f}, std {metrics['std']:.3f}, "
                f"ovf {metrics['worlds_buffer_overflow']:.0f} itlim {metrics['worlds_iteration_limit']:.0f}, "
                f"mem {metrics['gpu_bytes_in_use'] / 1e9:.2f} GB, {metrics['wall_s']:.0f} s")
        if checkpoint is not None and ((i + 1) % T["checkpoint_every"] == 0 or i == iterations - 1):
            host = jax.device_get
            blob = pickle.dumps({"params": jax.tree.map(np.asarray, host(runner.params)),
                                 "opt": tuple(jax.tree.map(np.asarray, host(tuple(runner.opt)))),
                                 "iteration": i + 1, "history": history})
            checkpoint(blob, i + 1, history)
    return jax.tree.map(np.asarray, jax.device_get(runner.params)), history
