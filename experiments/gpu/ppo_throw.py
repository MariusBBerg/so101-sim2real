"""PPO in JAX for the batched MJX throw env (sim/throw_env_mjx.py, env v4), stage B2.

Settings: LAB_NOTES "Throw RL on the GPU (stage B2) PRE-REGISTRATION + env v4" (config.GPU_THROW_*).
Adapted from experiments/gpu/ppo.py (stage A, unchanged). Differences:
- 3 actions (lift, elbow, wrist); the env's ignored 4th action is padded with 0.
- Only control steps are decisions. Flight steps (step_count >= CONTROL_STEPS: the action is ignored)
  are masked out of the policy, value and entropy losses; their rewards (the terminal reward) are
  credited, undiscounted, to the last control step of the episode (reverse scan in gae()).
  Known bias: a rollout that ends mid-flight bootstraps from V(flight observation), a state the value
  net is not trained on (at most one segment per env per rollout).
- A fresh episode (new target, randomization, seat) for every reset: a new reset is drawn every step
  for the envs that ended (no reused pool).
- 128-128 tanh MLPs, log std clamped to [-2, 0.5], entropy bonus, linear lr decay, gamma 0.995,
  minibatch 2048 (counted over all samples; flight samples carry weight 0), 5 epochs.
- Success = outcome "landed" (a real throw) and distance <= 3 cm.
- Warp's overflow flags (buffer overflows and solver iteration limits) are counted per iteration.
"""

import gc
import math
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import config
from experiments.gpu.ppo import Adam, adam_init, init_mlp, mlp
from experiments.gpu.throw_gpu import where_done
from sim.throw_env_mjx import CODE, CONTROL_STEPS, OUTCOMES

GAMMA = config.GPU_THROW_GAMMA
GAE_LAMBDA = config.GPU_THROW_GAE_LAMBDA
CLIP = 0.2
VF_COEF = 0.5
ENT_COEF = config.GPU_THROW_ENT_COEF
MAX_GRAD_NORM = 0.5
LR_START, LR_END = config.GPU_THROW_LR
ADAM_EPS = 1e-5
EPOCHS = config.GPU_THROW_EPOCHS
MINIBATCH = config.GPU_THROW_MINIBATCH   # smoke runs with fewer samples use min(MINIBATCH, samples)
HIDDEN = config.GPU_THROW_HIDDEN
LOG_STD_RANGE = config.GPU_THROW_LOG_STD_RANGE
N_ACT = 3
SUCCESS_M = 0.03
BUFFER_OVERFLOW_BITS = 1 | 2 | 4 | 8 | 16  # NEFC, NJMAX_NNZ, BROADPHASE, NARROWPHASE, CCD (mujoco_warp OverflowType)
ITERATION_BITS = 512                     # solver iteration limit


def init_params(key, n_obs):
    k_pi, k_vf = jax.random.split(key)
    return {"pi": init_mlp(k_pi, (n_obs, *HIDDEN, N_ACT), 0.01),
            "vf": init_mlp(k_vf, (n_obs, *HIDDEN, 1), 1.0),
            "log_std": jnp.zeros(N_ACT, jnp.float32)}


def log_std_of(params):
    return jnp.clip(params["log_std"], *LOG_STD_RANGE)


def log_prob(params, obs, action):
    mean = mlp(params["pi"], obs)
    log_std = log_std_of(params)
    return jnp.sum(-0.5 * ((action - mean) / jnp.exp(log_std)) ** 2 - log_std
                   - 0.5 * math.log(2 * math.pi), axis=-1)


def entropy(params):
    return jnp.sum(log_std_of(params) + 0.5 * math.log(2 * math.pi * math.e))


def value(params, obs):
    return mlp(params["vf"], obs)[..., 0]


def adam_step(params, grads, opt, lr):
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree.leaves(grads)))
    scale = jnp.minimum(1.0, MAX_GRAD_NORM / (norm + 1e-6))
    grads = jax.tree.map(lambda g: g * scale, grads)
    t = opt.t + 1
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, opt.m, grads)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g ** 2, opt.v, grads)
    c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
    params = jax.tree.map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + ADAM_EPS), params, m, v)
    return params, Adam(m, v, t)


def loss_fn(params, batch, ent_coef=ENT_COEF):
    obs, action, old_logp, advantage, returns, mask = batch
    n = jnp.maximum(mask.sum(), 1.0)
    mean_adv = jnp.sum(advantage * mask) / n
    std_adv = jnp.sqrt(jnp.sum(mask * (advantage - mean_adv) ** 2) / jnp.maximum(n - 1, 1.0))
    advantage = (advantage - mean_adv) / (std_adv + 1e-8)
    ratio = jnp.exp(log_prob(params, obs, action) - old_logp)
    pg = -jnp.minimum(advantage * ratio, advantage * jnp.clip(ratio, 1 - CLIP, 1 + CLIP))
    pg_loss = jnp.sum(pg * mask) / n
    value_loss = jnp.sum(mask * (returns - value(params, obs)) ** 2) / n
    ent = entropy(params)
    return pg_loss + VF_COEF * value_loss - ent_coef * ent, (pg_loss, value_loss)


def update(params, opt, batch, key, lr, ent_coef=ENT_COEF):
    n = batch[0].shape[0]
    size = min(MINIBATCH, n)
    n_mb = n // size

    def epoch(carry, key):
        params, opt = carry
        order = jax.random.permutation(key, n)[:n_mb * size].reshape(n_mb, size)

        def minibatch(carry, idx):
            params, opt = carry
            mb = jax.tree.map(lambda x: x[idx], batch)
            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb, ent_coef)
            params, opt = adam_step(params, grads, opt, lr)
            return (params, opt), aux

        return jax.lax.scan(minibatch, (params, opt), order)

    (params, opt), (pg, vl) = jax.lax.scan(epoch, (params, opt), jax.random.split(key, EPOCHS))
    return params, opt, {"pg_loss": pg.mean(), "value_loss": vl.mean()}


def gae(rewards, values, dones, control, last_value):
    """GAE over control steps only. Flight-step rewards go to the episode's last control step,
    undiscounted; flight steps get advantage 0 (they are masked out of the losses).
    rewards, values, dones, control: (T, n). dones[t]: the episode ended at step t."""
    def body(carry, xs):
        acc, ended, next_value, next_adv = carry
        reward, val, done, is_control = xs
        # Walking backwards: a done at t means everything later belongs to the next episode.
        acc = jnp.where(done, 0.0, acc) + reward
        ended = ended | done
        not_end = 1.0 - ended.astype(jnp.float32)
        delta = acc + GAMMA * next_value * not_end - val
        adv = delta + GAMMA * GAE_LAMBDA * not_end * next_adv
        adv_out = jnp.where(is_control, adv, 0.0)
        acc = jnp.where(is_control, 0.0, acc)
        new_ended = jnp.where(is_control, False, ended)
        next_value = jnp.where(is_control, val, jnp.where(done, 0.0, next_value))
        next_adv = jnp.where(is_control, adv, jnp.where(done, 0.0, next_adv))
        return (acc, new_ended, next_value, next_adv), adv_out

    zeros = jnp.zeros_like(last_value)
    init = (zeros, jnp.zeros(last_value.shape, bool), last_value, zeros)
    _, advantages = jax.lax.scan(body, init, (rewards, values, dones, control), reverse=True)
    return advantages, advantages + values


class Runner(NamedTuple):
    params: dict
    opt: Adam
    env_state: object
    obs: jax.Array
    episode_return: jax.Array
    key: jax.Array
    iteration: jax.Array


def env_action(action):
    return jnp.concatenate([action, jnp.zeros(action.shape[:-1] + (1,), action.dtype)], axis=-1)


def overflow_counts(data):
    impl = getattr(data, "_impl", None)
    if impl is None or not hasattr(impl, "overflow"):
        return jnp.zeros(()), jnp.zeros(())
    flags = jnp.asarray(impl.overflow)
    return ((flags & BUFFER_OVERFLOW_BITS) != 0).sum(), ((flags & ITERATION_BITS) != 0).sum()


def schedule_at(schedule, it, n_envs, n_steps, iterations):
    """(ball-noise level 0..1, entropy coefficient) at iteration it. schedule None = (1, ENT_COEF).
    schedule: {"clean_steps", "ramp_steps"} (level 0 until clean_steps, then linear to 1 over
    ramp_steps) and optional "ent": (start, end), linear over the run (as the learning rate)."""
    if schedule is None:
        return 1.0, ENT_COEF
    steps = it * n_envs * n_steps
    level = jnp.clip((steps - schedule["clean_steps"]) / schedule["ramp_steps"], 0.0, 1.0)
    ent = ENT_COEF
    if "ent" in schedule:
        e0, e1 = schedule["ent"]
        ent = e0 + (e1 - e0) * jnp.minimum(it / max(iterations - 1, 1), 1.0)
    return level, ent


def make_train(env, n_envs, n_steps, iterations):
    reset = jax.vmap(env.reset, in_axes=(0, None))
    step = jax.vmap(env.step)
    schedule = getattr(env, "schedule", None)

    def init(key):
        k_params, k_env, key = jax.random.split(key, 3)
        env_state, obs = reset(jax.random.split(k_env, n_envs), schedule_at(schedule, 0, n_envs, n_steps, iterations)[0])
        params = init_params(k_params, obs.shape[-1])
        return Runner(params, adam_init(params), env_state, obs, jnp.zeros(n_envs), key,
                      jnp.array(0, jnp.int32))

    def rollout(params, env_state, obs, episode_return, key, deterministic=False, level=1.0):
        def env_step(carry, key):
            env_state, obs, episode_return = carry
            k_act, k_env, k_reset = jax.random.split(key, 3)
            control = env_state.step_count < CONTROL_STEPS
            mean = mlp(params["pi"], obs)
            noise = jax.random.normal(k_act, mean.shape)
            action = mean if deterministic else mean + jnp.exp(log_std_of(params)) * noise
            logp = log_prob(params, obs, action)
            val = value(params, obs)
            env_state, next_obs, reward, terminated, truncated, info = step(
                env_state, env_action(action), jax.random.split(k_env, n_envs))
            done = terminated | truncated
            episode_return = episode_return + reward
            ended_return = jnp.where(done, episode_return, 0.0)
            fresh, fresh_obs = reset(jax.random.split(k_reset, n_envs), level)
            env_state = where_done(done, fresh, env_state)
            next_obs = jnp.where(done[:, None], fresh_obs, next_obs)
            outcome = jnp.where(done, info["outcome"], 0)
            success = done & (info["outcome"] == CODE["landed"]) & (info["distance"] <= SUCCESS_M)
            out = (obs, action, logp, val, reward, done, control, outcome, success, ended_return,
                   jnp.where(done, info["distance"], 0.0))
            return (env_state, next_obs, jnp.where(done, 0.0, episode_return)), out
        return jax.lax.scan(env_step, (env_state, obs, episode_return), jax.random.split(key, n_steps))

    def iteration(runner):
        params, opt, env_state, obs, episode_return, key, it = runner
        key, k_roll, k_update = jax.random.split(key, 3)
        level, ent_coef = schedule_at(schedule, it, n_envs, n_steps, iterations)
        (env_state, obs, episode_return), traj = rollout(params, env_state, obs, episode_return, k_roll,
                                                         level=level)
        b_obs, b_act, b_logp, b_val, b_rew, b_done, b_control, b_outcome, b_success, b_return, b_dist = traj
        advantages, returns = gae(b_rew, b_val, b_done, b_control, value(params, obs))
        flat = lambda x: x.reshape((n_steps * n_envs,) + x.shape[2:])
        mask = b_control.astype(jnp.float32)
        batch = tuple(map(flat, (b_obs, b_act, b_logp, advantages, returns, mask)))
        lr = LR_START + (LR_END - LR_START) * jnp.minimum(it / max(iterations - 1, 1), 1.0)
        params, opt, losses = update(params, opt, batch, k_update, lr, ent_coef)
        episodes = b_done.sum()
        per = jnp.maximum(episodes, 1)
        landed = b_done & (b_outcome == CODE["landed"])
        overflow, iteration_limit = overflow_counts(env_state.data)
        metrics = {"episodes": episodes, "success": b_success.sum() / per,
                   "throw_rate": landed.sum() / per,
                   "mean_return": b_return.sum() / per,
                   "throw_distance_mean": jnp.sum(b_dist * landed) / jnp.maximum(landed.sum(), 1),
                   "control_share": mask.mean(), "lr": lr, "noise_level": level, "ent_coef": ent_coef,
                   "std": jnp.exp(log_std_of(params)).mean(),
                   "worlds_buffer_overflow": overflow, "worlds_iteration_limit": iteration_limit,
                   **{f"out_{name}": (b_done & (b_outcome == code)).sum() / per
                      for name, code in CODE.items() if name}, **losses}
        return Runner(params, opt, env_state, obs, episode_return, key, it + 1), metrics

    return jax.jit(init), jax.jit(iteration), rollout


def train(env, seed, total_steps, n_envs, n_steps, log=print, params0=None, checkpoint=None):
    """Train one seed. params0: optional warm-start parameters (behaviour cloning).
    checkpoint(i, params, history): called every 10 iterations. Returns (params, history, timing)."""
    iterations = math.ceil(total_steps / (n_envs * n_steps))
    init, iteration, _ = make_train(env, n_envs, n_steps, iterations)
    start = time.time()
    runner = init(jax.random.PRNGKey(seed))
    if params0 is not None:
        params = jax.tree.map(jnp.asarray, params0)
        runner = runner._replace(params=params, opt=adam_init(params))
    jax.block_until_ready(runner.obs)
    history, compile_s, loop_start = [], None, None
    for i in range(iterations):
        runner, metrics = iteration(runner)
        metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
        gc.collect()   # Warp's per-call scratch arrays are freed when Python collects them (run 1/2 OOM)
        stats = jax.devices()[0].memory_stats() or {}
        metrics["gpu_bytes_in_use"] = float(stats.get("bytes_in_use", 0))
        if compile_s is None:
            compile_s = time.time() - start
            loop_start = time.time()
        metrics["steps"] = (i + 1) * n_envs * n_steps
        metrics["wall_s"] = round(time.time() - start, 1)
        history.append(metrics)
        if i % 10 == 0 or i == iterations - 1 or i < 25:
            log(f"iter {i + 1}/{iterations}: {metrics['steps']:,} steps, return {metrics['mean_return']:.3f}, "
                f"throws {metrics['throw_rate']:.3f}, success {metrics['success']:.3f}, "
                f"near_mount {metrics['out_near_mount']:.2f} clear {metrics['out_clearance']:.2f} "
                f"tray {metrics['out_tray_clearance']:.2f} hit_tray {metrics['out_hit_tray']:.2f} "
                f"drop {metrics['out_drop']:.2f}, std {metrics['std']:.3f}, ovf {metrics['worlds_buffer_overflow']:.0f}, "
                f"mem {metrics['gpu_bytes_in_use'] / 1e9:.2f} GB, noise {metrics['noise_level']:.2f}, "
                f"ent {metrics['ent_coef']:.4f}, "
                f"{metrics['wall_s']:.0f} s")
            if checkpoint is not None:
                checkpoint(i, jax.tree.map(np.asarray, jax.device_get(runner.params)), history)
    loop_s = time.time() - loop_start if iterations > 1 else float("nan")
    timing = {"iterations": iterations, "steps": iterations * n_envs * n_steps,
              "compile_and_first_iter_s": round(compile_s, 1), "wall_s": round(time.time() - start, 1),
              "steps_per_s_after_compile": ((iterations - 1) * n_envs * n_steps / loop_s
                                            if iterations > 1 else float("nan"))}
    return jax.tree.map(np.asarray, jax.device_get(runner.params)), history, timing


def cold_start(env, n_envs, n_steps, rounds, seed=0, params=None):
    """Valid-throw rate of a policy (default: the untrained one) over rounds x n_envs x n_steps steps."""
    _, _, rollout = make_train(env, n_envs, n_steps, 1)
    key = jax.random.PRNGKey(seed)
    k_env, k_params, key = jax.random.split(key, 3)
    env_state, obs = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(k_env, n_envs), 1.0)
    if params is None:
        params = init_params(k_params, obs.shape[-1])
    roll = jax.jit(lambda p, s, o, r, k: rollout(p, s, o, r, k))
    episode_return = jnp.zeros(n_envs)
    counts = np.zeros(len(OUTCOMES), int)
    for _ in range(rounds):
        key, sub = jax.random.split(key)
        (env_state, obs, episode_return), traj = roll(params, env_state, obs, episode_return, sub)
        done, outcome = np.asarray(traj[5]), np.asarray(traj[7])
        counts += np.bincount(outcome[done], minlength=len(OUTCOMES))
    episodes = int(counts.sum())
    return {"episodes": episodes, "throw_rate": counts[CODE["landed"]] / max(episodes, 1),
            "outcomes": {OUTCOMES[i]: int(c) for i, c in enumerate(counts) if c}}
