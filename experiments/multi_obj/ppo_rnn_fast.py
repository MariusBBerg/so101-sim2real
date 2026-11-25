"""Auto-resetting recurrent PPO. Configure with CONFIG (or a copy passed to train).

Each minibatch contains complete time chunks for a subset of worlds. The actor
and frozen SFT anchor carry independent memories across chunk boundaries.
Gradients stop at the stored chunk h0 and at each episode reset inside a chunk.
Checkpoints include the live worlds, both memories, optimizer moments and RNG.
"""

import math
import pickle
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import config
from experiments.gpu.ppo import init_mlp
from experiments.rl_pickup.ppo_rnn import FIXED, adam_step, clip_norm, critic, gauss_logp, init_opt
from sim.pickup_rl import N_ACT, actor_step

CONFIG = {**config.RL_PICKUP_PPO, "chunk_steps": 32, "bootstrap_timeout": True}


class Carry(NamedTuple):
    worlds: object
    h: jax.Array
    h_sft: jax.Array
    reset_before: jax.Array


def scan_actor(weights, h0, obs, reset_before):
    def body(h, inputs):
        o, reset = inputs
        mean, done, h = actor_step(jnp, weights, jnp.where(reset[:, None], 0.0, h), o)
        return h, (mean, done)

    return jax.lax.scan(body, h0, (obs, reset_before))


def gae(reward, value, next_value, terminated, truncated, gamma, lam, bootstrap_timeout=True):
    """next_value is V(final observation) even on timeouts. Never trace across a reset."""
    boundary = terminated | truncated
    bootstrap = ~terminated if bootstrap_timeout else ~boundary
    delta = reward + gamma * jnp.where(bootstrap, next_value, 0.0) - value

    def backward(tail, xs):
        d, end = xs
        a = d + gamma * lam * jnp.where(end, 0.0, tail)
        return a, a

    _, adv = jax.lax.scan(backward, jnp.zeros_like(value[0]), (delta, boundary), reverse=True)
    return adv, adv + value


class Engine:
    """An env supplies reset(key), step(state, action, key), obs/priv/done_label
    and terminated/truncated flags. With Warp pass worlds=cfg["envs"] when
    constructing MultiObjectMJX; contact and CCD allocations span the batch.
    """

    def __init__(self, env, sft_weights, cfg=None):
        self.env = env
        self.cfg = c = {**CONFIG, **(cfg or {})}
        self.sft = jax.tree.map(jnp.asarray, sft_weights)
        self.fixed = {k: self.sft[k] for k in FIXED}
        self.n = c["envs"]
        self.steps = c["chunk_steps"]
        if min(self.n, self.steps, c["minibatch_episodes"], c["epochs"]) < 1:
            raise ValueError("empty rollout or update")
        # Equal-width minibatches without padding, discarding worlds, or masking any physics.
        self.mb = max(i for i in range(1, min(self.n, c["minibatch_episodes"]) + 1) if self.n % i == 0)
        self.reset = jax.jit(jax.vmap(env.reset))
        self.step = jax.vmap(env.step)
        self.replay_error = jax.jit(self._replay_error)
        self.collect = jax.jit(self._collect)
        self.warmup = jax.jit(self._warmup)
        self.update = jax.jit(self._update)

    def initialize(self, key):
        k_world, k_critic = jax.random.split(key)
        worlds = self.reset(jax.random.split(k_world, self.n))
        h = jnp.zeros((self.n, self.sft["gru_whh"].shape[1]), self.sft["gru_whh"].dtype)
        carry = Carry(worlds, h, h, jnp.ones(self.n, bool))
        priv_dim = worlds.priv.shape[-1]
        params = {
            "pi": {
                "actor": {k: v for k, v in self.sft.items() if k not in FIXED},
                "log_std": jnp.full(N_ACT, self.cfg["log_std_init"], jnp.float32),
            },
            "critic": init_mlp(k_critic, (priv_dim, *self.cfg["critic_hidden"], 1), 1.0),
        }
        norm = {"mean": jnp.zeros(priv_dim), "std": jnp.ones(priv_dim)}
        return carry, params, init_opt(params), norm

    def rollout(self, carry, params, norm, key):
        new, traj, _ = self.collect(carry, params, norm, key, False)
        return new, traj

    def _collect(self, carry, params, norm, key, fit_norm):
        pi, c = params["pi"], self.cfg
        weights = {**pi["actor"], **self.fixed}

        def body(carry, key):
            ka, ks, kr = jax.random.split(key, 3)
            s, h, h_sft, reset = carry
            mean, _, h = actor_step(jnp, weights, jnp.where(reset[:, None], 0.0, h), s.obs)
            sft_mean, _, h_sft = actor_step(jnp, self.sft, jnp.where(reset[:, None], 0.0, h_sft), s.obs)
            action = mean + jnp.exp(pi["log_std"]) * jax.random.normal(ka, mean.shape, dtype=mean.dtype)
            action, mean = jax.lax.optimization_barrier((action, mean))
            new, reward, done, info = self.step(s, action, jax.random.split(ks, self.n))
            terminal, truncated = info["terminated"], info["truncated"]
            # A true terminal may have meaningless final features. Sanitize before
            # the MLP. The pre-reset final observation is needed at a timeout.
            bootstrap = ~terminal if c["bootstrap_timeout"] else ~done
            next_priv = jnp.where(bootstrap[:, None], new.priv, 0.0)
            out = dict(
                obs=s.obs,
                priv=s.priv,
                action=action,
                reward=reward,
                done_label=s.done_label,
                logp=gauss_logp(mean, pi["log_std"], action),
                sft_mean=sft_mean,
                reset_before=reset,
                next_priv=next_priv,
                terminated=terminal,
                truncated=truncated,
                overflow=info.get("overflow", jnp.zeros_like(done)),
            )

            def replace_done():
                fresh = self.reset(jax.random.split(kr, self.n))

                def select(a, b):
                    mask = done.reshape((self.n,) + (1,) * (a.ndim - 1))
                    return jnp.where(mask, a, b)

                return jax.tree.map(select, fresh, new)

            worlds = jax.lax.cond(jnp.any(done), replace_done, lambda: new)
            return Carry(worlds, h, h_sft, done), out

        new, traj = jax.lax.scan(body, carry, jax.random.split(key, self.steps))
        # Fit the frozen critic normalization on the first real training chunk.
        # The feed-forward critic can evaluate all transitions after collection.
        norm = jax.lax.cond(
            fit_norm,
            lambda: {"mean": traj["priv"].mean((0, 1)), "std": jnp.maximum(traj["priv"].std((0, 1)), 0.01)},
            lambda: norm,
        )
        traj["value"] = critic(params["critic"], norm, traj["priv"])
        traj["next_value"] = critic(params["critic"], norm, traj.pop("next_priv"))
        traj["adv"], traj["ret"] = gae(
            traj["reward"],
            traj["value"],
            traj["next_value"],
            traj["terminated"],
            traj["truncated"],
            c["gamma"],
            c["gae_lambda"],
            c["bootstrap_timeout"],
        )
        return new, {**traj, "h0": carry.h}, norm

    def _replay_error(self, pi, traj):
        _, (mean, _) = scan_actor({**pi["actor"], **self.fixed}, traj["h0"], traj["obs"], traj["reset_before"])
        err = jnp.abs(gauss_logp(mean, pi["log_std"], traj["action"]) - traj["logp"])
        return err.max(), err.mean()

    def _actor_loss(self, pi, mb, kl_coef):
        c = self.cfg
        _, (mean, logits) = scan_actor({**pi["actor"], **self.fixed}, mb["h0"], mb["obs"], mb["reset_before"])
        log_std, anchor_std = pi["log_std"], c["log_std_init"]
        log_ratio = gauss_logp(mean, log_std, mb["action"]) - mb["logp"]
        ratio = jnp.exp(log_ratio)
        adv = mb["adv"]
        pg = -jnp.mean(jnp.minimum(adv * ratio, adv * jnp.clip(ratio, 1 - c["clip"], 1 + c["clip"])))
        kl = jnp.sum(
            anchor_std
            - log_std
            + (jnp.exp(2 * log_std) + (mean - mb["sft_mean"]) ** 2) / (2 * math.exp(2 * anchor_std))
            - 0.5,
            axis=-1,
        ).mean()
        labels = mb["done_label"]
        bce = jnp.where(labels > 0.5, c["done_pos_weight"] * jax.nn.softplus(-logits), jax.nn.softplus(logits)).mean()
        metrics = dict(
            pg_loss=pg,
            kl_sft=kl,
            done_bce=bce,
            approx_kl=(jnp.expm1(log_ratio) - log_ratio).mean(),
            clipfrac=(jnp.abs(ratio - 1) > c["clip"]).mean(),
        )
        return pg + kl_coef * kl + c["done_coef"] * bce, metrics

    def _optimize(self, params, opt, norm, traj, key, lr, kl_coef, actor):
        c = self.cfg
        data = {k: traj[k] for k in ("obs", "priv", "action", "sft_mean", "reset_before", "done_label", "logp", "ret")}
        data["adv"] = (traj["adv"] - traj["adv"].mean()) / (traj["adv"].std() + 1e-8)
        batches = jax.vmap(lambda k: jax.random.permutation(k, self.n))(jax.random.split(key, c["epochs"])).reshape(
            -1, self.mb
        )
        zeros = dict.fromkeys(
            ("pg_loss", "kl_sft", "done_bce", "approx_kl", "clipfrac", "actor_grad_norm"), jnp.zeros(())
        )

        def body(carry, idx):
            params, opt, stopped = carry
            mb = {k: v[:, idx] for k, v in data.items()}
            mb["h0"] = traj["h0"][idx]

            def vloss(p):
                return jnp.mean((critic(p, norm, mb["priv"]) - mb["ret"]) ** 2)

            loss, grad = jax.value_and_grad(vloss)(params["critic"])
            grad, gn = clip_norm(grad, c["max_grad_norm"])
            cp, co = adam_step(params["critic"], grad, opt["critic"], lr)
            pi, po = params["pi"], opt["pi"]

            def actor_step_update():
                (_, aux), grad = jax.value_and_grad(self._actor_loss, has_aux=True)(pi, mb, kl_coef)
                grad, gn = clip_norm(grad, c["max_grad_norm"])
                new, new_opt = adam_step(pi, grad, po, lr)
                new = {**new, "log_std": jnp.clip(new["log_std"], *c["log_std_range"])}
                return new, new_opt, {**aux, "actor_grad_norm": gn}

            updated = ~stopped
            aux = zeros
            if actor:
                pi, po, aux = jax.lax.cond(stopped, lambda: (pi, po, zeros), actor_step_update)
                stopped = stopped | (aux["approx_kl"] > c["target_kl"])
            return (dict(pi=pi, critic=cp), dict(pi=po, critic=co), stopped), {
                **aux,
                "value_loss": loss,
                "critic_grad_norm": gn,
                "updated": updated,
            }

        (params, opt, _), aux = jax.lax.scan(body, (params, opt, jnp.array(not actor)), batches)
        count = aux["updated"].sum()
        metrics = {k: jnp.where(aux["updated"], aux[k], 0.0).sum() / jnp.maximum(count, 1) for k in zeros}
        return (
            params,
            opt,
            dict(
                metrics,
                value_loss=aux["value_loss"].mean(),
                critic_grad_norm=aux["critic_grad_norm"].mean(),
                updates_done=count,
                critic_updates=batches.shape[0],
            ),
        )

    def _warmup(self, params, opt, norm, traj, key, lr):
        return self._optimize(params, opt, norm, traj, key, lr, 0.0, False)

    def _update(self, params, opt, norm, traj, key, lr, kl_coef):
        return self._optimize(params, opt, norm, traj, key, lr, kl_coef, True)


def train(env, sft_weights, cfg=None, seed=0, resume=None, checkpoint=None, log=print):
    """Train for cfg['iterations'] total chunks. checkpoint(blob, iteration, history)
    receives a trusted local pickle, including enough state for exact continuation.
    """
    saved = pickle.loads(resume) if resume is not None else None
    if saved is not None:
        sft_weights = saved["sft"]
        cfg = {**saved["config"], **(cfg or {})}
    engine = Engine(env, sft_weights, cfg)
    c = engine.cfg
    if resume is None:
        key, ki = jax.random.split(jax.random.PRNGKey(seed))
        carry, params, opt, norm = engine.initialize(ki)
        history, warm, warming = [], 0, c["critic_warmup_max"] > 0
    else:
        carry, params, opt, norm, key = jax.tree.map(jnp.asarray, saved["training_state"])
        history, warm, warming = saved["history"], saved["warm"], saved["warming"]
        if carry.h.shape[0] != engine.n:
            raise ValueError("checkpoint world count differs from configured envs")
    preroll = c.get("norm_preroll_chunks", 0)
    if resume is None and preroll > 0:
        # Fit the frozen critic normalization over `preroll` chunks (>= one episode), not chunk 0 alone: all worlds
        # start at step 0, so a first-chunk fit never sees lift, hold or done features (std clamped to 0.01, later
        # inputs x100). These chunks are not used for updates; they also spread the worlds' episode phases.
        privs = []
        for _ in range(preroll):
            key, kr = jax.random.split(key)
            carry, traj, _ = engine.collect(carry, params, norm, kr, False)
            privs.append(traj["priv"].reshape(-1, traj["priv"].shape[-1]))
        privs = jnp.concatenate(privs)
        norm = {"mean": privs.mean(0), "std": jnp.maximum(privs.std(0), 0.01)}
        del privs
    for i in range(len(history), c["iterations"]):
        key, kr, ku = jax.random.split(key, 3)
        carry, traj, norm = engine.collect(carry, params, norm, kr, i == 0 and not preroll)
        if bool(traj["overflow"].any()):
            raise OverflowError("Warp physics workspace overflow; increase the reported contact or solver buffer")
        err, avg = engine.replay_error(params["pi"], traj)
        # The max error scales with 1/sigma (a 5-sigma draw at a small std amplifies fp32 differences); the mean
        # catches real replay bugs. Both thresholds configurable, defaults unchanged.
        if not (float(err) < c.get("replay_max", 1e-4) and float(avg) < c.get("replay_mean", 1e-5)):
            raise ArithmeticError(f"rollout log probability failed replay: max={float(err):g}, mean={float(avg):g}")
        ev = 1 - (traj["ret"] - traj["value"]).var() / (traj["ret"].var() + 1e-8)
        phase = "warmup" if warming else "ppo"
        if warming:
            params, opt, metrics = engine.warmup(params, opt, norm, traj, ku, c["critic_lr"])
            warm += 1
            warming = warm < c["critic_warmup_max"] and float(ev) < c["critic_warmup_ev"]
        else:
            j = i - warm
            # A continuation restarts the LR schedule at lr_restart_at (Step 6 run 2 style); 0 = one schedule.
            start = max(warm, c.get("lr_restart_at", 0))
            lr = np.interp((i - start) / max(c["iterations"] - start - 1, 1), [0, 1], c["lr"])
            kl = np.interp(j / max(c["kl_decay_iterations"], 1), [0, 1], c["kl_coef"])
            params, opt, metrics = engine.update(params, opt, norm, traj, ku, lr, kl)
            metrics["lr"] = lr
        active = traj["reward"].size
        metrics.update(
            explained_variance=ev,
            logp_replay_error=err,
            logp_replay_mean=avg,
            active_steps=active,
            utilization=active / (engine.n * engine.steps),
            episodes=(traj["terminated"] | traj["truncated"]).sum(),
        )
        row = {k: float(v) for k, v in metrics.items()}
        history.append(dict(row, phase=phase, iteration=i + 1))
        log(history[-1])
        if checkpoint and ((i + 1) % c["checkpoint_every"] == 0 or i + 1 == c["iterations"]):
            blob = pickle.dumps(
                jax.device_get(
                    dict(
                        training_state=(carry, params, opt, norm, key),
                        sft=engine.sft,
                        config=c,
                        history=history,
                        warm=warm,
                        warming=warming,
                    )
                )
            )
            checkpoint(blob, i + 1, history)
    return params, engine.fixed, norm, history
