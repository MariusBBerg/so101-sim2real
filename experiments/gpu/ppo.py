"""PPO in JAX for the batched MJX reach env, written to match stable-baselines3's PPO defaults
(the CPU reference, experiments/train_reach.py), so that a GPU-vs-CPU comparison changes the
simulator and the batch layout, not the learning algorithm.

Why not Brax PPO: Brax's auto-reset restores each env's first state, so every env lane would
replay one target and one randomization draw for the whole run; the CPU env draws a new target
and new randomization every episode. Brax PPO also squashes actions with tanh and normalizes
observations, which changes the policy class. This file is ~200 lines and the trained network
is exactly SB3's MlpPolicy, so a numpy forward pass (numpy_policy.py) runs it in the CPU env.

Matched to SB3 PPO defaults: separate 64-64 tanh MLPs for policy and value, orthogonal init
(gains sqrt 2 / 0.01 / 1), state-independent log std (init 0), Gaussian actions (clipped only
by the env), 16,384 samples per update, 10 epochs, minibatch 64, Adam lr 3e-4 eps 1e-5,
gamma 0.99, GAE 0.95, clip 0.2, value coef 0.5, no entropy bonus, grad-norm clip 0.5,
advantage normalized per minibatch, value bootstrap on time-limit truncation.
Different from SB3 (deliberate): n_envs x n_steps = 256 x 64 instead of 8 x 2048 (same samples
per update, shorter GAE segments; episodes are 60 steps). Resets come from a pool drawn at the
start of each rollout: an env that ends two episodes in one rollout replays its pool episode
(counted in the log as "reused resets").
"""

import math
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP = 0.2
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
LR = 3e-4
ADAM_EPS = 1e-5
EPOCHS = 10
MINIBATCH = 64
HIDDEN = (64, 64)


# ---- network ----

def init_mlp(key, sizes, out_gain):
    layers = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        gain = out_gain if i == len(sizes) - 2 else math.sqrt(2)
        w = jax.nn.initializers.orthogonal(scale=gain)(keys[i], (n_in, n_out), jnp.float32)
        layers.append({"w": w, "b": jnp.zeros(n_out, jnp.float32)})
    return layers


def mlp(layers, x):
    for layer in layers[:-1]:
        x = jnp.tanh(x @ layer["w"] + layer["b"])
    return x @ layers[-1]["w"] + layers[-1]["b"]


def init_params(key, n_obs, n_act):
    k_pi, k_vf = jax.random.split(key)
    return {"pi": init_mlp(k_pi, (n_obs, *HIDDEN, n_act), 0.01),
            "vf": init_mlp(k_vf, (n_obs, *HIDDEN, 1), 1.0),
            "log_std": jnp.zeros(n_act, jnp.float32)}


def log_prob(params, obs, action):
    mean = mlp(params["pi"], obs)
    log_std = params["log_std"]
    return jnp.sum(-0.5 * ((action - mean) / jnp.exp(log_std)) ** 2 - log_std
                   - 0.5 * math.log(2 * math.pi), axis=-1)


def value(params, obs):
    return mlp(params["vf"], obs)[..., 0]


# ---- Adam with global-norm clipping (torch semantics) ----

class Adam(NamedTuple):
    m: dict
    v: dict
    t: jax.Array


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return Adam(zeros, zeros, jnp.array(0, jnp.int32))


def adam_step(params, grads, opt):
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree.leaves(grads)))
    scale = jnp.minimum(1.0, MAX_GRAD_NORM / (norm + 1e-6))   # torch clip_grad_norm_
    grads = jax.tree.map(lambda g: g * scale, grads)
    t = opt.t + 1
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, opt.m, grads)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g ** 2, opt.v, grads)
    correction1 = 1 - 0.9 ** t
    correction2 = 1 - 0.999 ** t
    params = jax.tree.map(lambda p, m, v: p - LR * (m / correction1) / (jnp.sqrt(v / correction2) + ADAM_EPS),
                          params, m, v)
    return params, Adam(m, v, t)


# ---- PPO loss and update ----

def loss_fn(params, batch):
    obs, action, old_logp, advantage, returns = batch
    advantage = (advantage - advantage.mean()) / (advantage.std(ddof=1) + 1e-8)
    ratio = jnp.exp(log_prob(params, obs, action) - old_logp)
    pg_loss = -jnp.mean(jnp.minimum(advantage * ratio, advantage * jnp.clip(ratio, 1 - CLIP, 1 + CLIP)))
    value_loss = jnp.mean((returns - value(params, obs)) ** 2)
    return pg_loss + VF_COEF * value_loss, (pg_loss, value_loss)


def update(params, opt, batch, key):
    n = batch[0].shape[0]
    n_mb = n // MINIBATCH

    def epoch(carry, key):
        params, opt = carry
        order = jax.random.permutation(key, n)[:n_mb * MINIBATCH].reshape(n_mb, MINIBATCH)

        def minibatch(carry, idx):
            params, opt = carry
            mb = jax.tree.map(lambda x: x[idx], batch)
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
            params, opt = adam_step(params, grads, opt)
            return (params, opt), aux

        return jax.lax.scan(minibatch, (params, opt), order)

    (params, opt), (pg, vl) = jax.lax.scan(epoch, (params, opt), jax.random.split(key, EPOCHS))
    return params, opt, {"pg_loss": pg.mean(), "value_loss": vl.mean()}


def gae(rewards, values, dones, last_value):
    """SB3 compute_returns_and_advantage. dones[t]: the episode ended at step t."""
    def body(next_adv_value, xs):
        next_adv, next_value = next_adv_value
        reward, val, done = xs
        not_done = 1.0 - done
        delta = reward + GAMMA * next_value * not_done - val
        adv = delta + GAMMA * GAE_LAMBDA * not_done * next_adv
        return (adv, val), adv

    _, advantages = jax.lax.scan(body, (jnp.zeros_like(last_value), last_value),
                                 (rewards, values, dones), reverse=True)
    return advantages, advantages + values


# ---- training ----

class Runner(NamedTuple):
    params: dict
    opt: Adam
    env_state: object
    obs: jax.Array
    key: jax.Array


def make_train(env, n_envs, n_steps):
    """Returns (init(key) -> Runner, iteration(runner) -> (runner, metrics)), both jitted."""
    reset = jax.vmap(env.reset)
    step = jax.vmap(env.step)

    def where_done(done, new, old):
        # Warp's Data holds some buffers shared by all worlds (contacts, constraint pools; no
        # env dimension). They are recomputed every tick, so keep the old ones.
        def pick(n, o):
            if n.ndim == 0 or n.shape[0] != done.shape[0]:
                return o
            mask = done.reshape(done.shape + (1,) * (n.ndim - 1))
            return jnp.where(mask, n, o)
        return jax.tree.map(pick, new, old)

    def init(key):
        k_params, k_env, key = jax.random.split(key, 3)
        env_state, obs = reset(jax.random.split(k_env, n_envs))
        params = init_params(k_params, obs.shape[-1], 4)
        return Runner(params, adam_init(params), env_state, obs, key)

    def iteration(runner):
        params, opt, env_state, obs, key = runner
        key, k_pool, k_roll, k_update = jax.random.split(key, 4)
        pool_state, pool_obs = reset(jax.random.split(k_pool, n_envs))

        def env_step(carry, key):
            env_state, obs, resets = carry
            k_act, k_env = jax.random.split(key)
            mean = mlp(params["pi"], obs)
            action = mean + jnp.exp(params["log_std"]) * jax.random.normal(k_act, mean.shape)
            logp = log_prob(params, obs, action)
            val = value(params, obs)
            env_state, next_obs, reward, terminated, truncated, info = step(
                env_state, action, jax.random.split(k_env, n_envs))
            # SB3: on a time-limit truncation, bootstrap with the value of the final observation.
            reward = reward + GAMMA * value(params, next_obs) * (truncated & ~terminated)
            done = terminated | truncated
            env_state = where_done(done, pool_state, env_state)
            next_obs = jnp.where(done[:, None], pool_obs, next_obs)
            out = (obs, action, logp, val, reward, done.astype(jnp.float32),
                   info["is_success"] & done, terminated, done)
            return (env_state, next_obs, resets + done), out

        (env_state, obs, resets), traj = jax.lax.scan(
            env_step, (env_state, obs, jnp.zeros(n_envs, jnp.int32)), jax.random.split(k_roll, n_steps))
        b_obs, b_act, b_logp, b_val, b_rew, b_done, success, terminated, done = traj
        advantages, returns = gae(b_rew, b_val, b_done, value(params, obs))
        flat = lambda x: x.reshape((n_steps * n_envs,) + x.shape[2:])
        batch = tuple(map(flat, (b_obs, b_act, b_logp, advantages, returns)))
        params, opt, losses = update(params, opt, batch, k_update)
        episodes = done.sum()
        metrics = {"episodes": episodes,
                   "success": success.sum() / jnp.maximum(episodes, 1),
                   "safety_stops": terminated.sum() / jnp.maximum(episodes, 1),
                   "mean_step_reward": b_rew.mean(),
                   "reused_resets": jnp.maximum(resets - 1, 0).sum(),
                   "std": jnp.exp(params["log_std"]).mean(), **losses}
        return Runner(params, opt, env_state, obs, key), metrics

    return jax.jit(init), jax.jit(iteration)


def train(env, seed, total_steps, n_envs, n_steps, log=print):
    """Train one seed. Returns (params as numpy, per-iteration log, timing)."""
    init, iteration = make_train(env, n_envs, n_steps)
    iterations = math.ceil(total_steps / (n_envs * n_steps))
    start = time.time()
    runner = init(jax.random.PRNGKey(seed))
    jax.block_until_ready(runner.obs)
    history = []
    compile_s = None
    for i in range(iterations):
        runner, metrics = iteration(runner)
        metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
        if compile_s is None:
            compile_s = time.time() - start   # init + first iteration incl. compilation
            loop_start = time.time()
        metrics["steps"] = (i + 1) * n_envs * n_steps
        metrics["wall_s"] = round(time.time() - start, 1)
        history.append(metrics)
        if i % 10 == 0 or i == iterations - 1:
            log(f"iter {i + 1}/{iterations}: {metrics['steps']:,} steps, success {metrics['success']:.3f}, "
                f"stops {metrics['safety_stops']:.3f}, step reward {metrics['mean_step_reward']:.3f}, "
                f"std {metrics['std']:.3f}, {metrics['wall_s']:.0f} s")
    loop_s = time.time() - loop_start if iterations > 1 else float("nan")
    timing = {"iterations": iterations, "steps": iterations * n_envs * n_steps,
              "compile_and_first_iter_s": round(compile_s, 1), "wall_s": round(time.time() - start, 1),
              "steps_per_s_after_compile": ((iterations - 1) * n_envs * n_steps / loop_s
                                            if iterations > 1 else float("nan"))}
    params = jax.tree.map(np.asarray, jax.device_get(runner.params))
    return params, history, timing
