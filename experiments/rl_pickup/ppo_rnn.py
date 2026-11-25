"""Step 6 Stage 2: asymmetric recurrent PPO for the pickup GRU (sim/pickup_rl_mjx.py). Settings: config.RL_PICKUP_PPO.

- Actor: the SFT GRU (policies/rl_pickup/sft.npz, sim/pickup_rl.actor_step), all weights trained; its input
  normalization stays fixed. Gaussian policy: the linear action means + a learned per-joint log std, started tight
  (log_std_init = -1.5, std 0.22) so the first rollouts are the SFT policy, not noise. log std is projected into
  log_std_range after every step (not clipped in the forward pass: a clip there has zero gradient outside the range).
  The env clips actions to [-1, 1].
- Critic: an MLP on the privileged inputs (72, sim only; normalized by the first rollout's statistics, then fixed).
  Feed-forward: the privileged state (true ball, sag, sensor state) is close to Markov, so the critic needs no memory.
  Actor and critic have separate Adam states; the critic's continues from its warm-up.
- Rollouts: synchronous full episodes. Every iteration resets all envs and runs episode_steps steps; a finished env
  gets zero actions (holds its pose) and is masked out (no loss, reward 0 via where, so a NaN there cannot leak).
  Trade-off: finished envs keep stepping (wasted compute), in exchange for whole episodes with no truncation and no
  stale hidden states.
- Update: minibatches of whole episodes, the GRU re-run from h0 = 0 over the full sequence (lax.scan BPTT).
  Actor loss = PPO clip + kl_coef(it) * KL(policy || N(SFT mean, SFT std = exp(log_std_init))) (full reverse KL: it
  pulls the std back towards the start too, instead of rewarding a larger std) + done_coef * BCE(done head,
  privileged label). Critic loss = value MSE. The KL anchor decays linearly to 0 over kl_decay_iterations.
  Log ratios are masked before exp / log, so finished steps cannot produce inf / NaN.
  KL early stop: once a minibatch's approx KL to the rollout policy passes target_kl, the remaining ACTOR updates of
  the iteration are skipped (lax.cond: no BPTT computed for them); the critic keeps updating. Logged actor metrics
  are averaged over the minibatches that updated.
- Critic warm-up first: rollouts with the actor and log std frozen, only the critic trained, until its explained
  variance reaches critic_warmup_ev (or critic_warmup_max iterations).
- Done-trigger stats as the real runner: done prob >= 0.5 with the jaw goal >= 2900 for 10 steps in a row; "false"
  when the privileged done label is not true at that step. On the terminal step the actor also reads the final state
  (the env ends on the 10th held step, which the real runner would still see), so a perfect done head can fire.
Fixes after Gemini 4 Neon's audit (2026-11-23, LAB_NOTES Step 6 Stage 2): the KL / log std pair, masked log ratios,
the done-trigger off-by-one, separate optimizers with the early stop on the actor only, one rollout compile, nudge
flags counted only while alive.
"""

import math
import pickle
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import config
from experiments.gpu.ppo import init_mlp, mlp
from sim.pickup_rl import N_ACT, actor_step
from sim.pickup_rl_mjx import CODE, PRIV_DIM

T = config.RL_PICKUP_PPO
FIXED = ("obs_mean", "obs_std")
DONE_THRESH, DONE_STEPS = 0.5, 10
JAW_OPEN = config.THROW_RL_GRIPPER_MIN
ACTOR_METRICS = ("pg_loss", "kl_sft", "done_bce", "clipfrac", "approx_kl", "grad_norm_actor")


class Adam(NamedTuple):
    m: dict
    v: dict
    t: jax.Array


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return Adam(zeros, zeros, jnp.zeros((), jnp.int32))


def clip_norm(tree, max_norm):
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree.leaves(tree)))
    return jax.tree.map(lambda g: g * jnp.minimum(1.0, max_norm / (norm + 1e-6)), tree), norm


def adam_step(params, grads, opt, lr):
    t = opt.t + 1
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, opt.m, grads)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g ** 2, opt.v, grads)
    c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
    params = jax.tree.map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + 1e-5), params, m, v)
    return params, Adam(m, v, t)


def init_params(key, sft):
    """sft: dict of arrays (sim/pickup_rl.load_actor). Returns (params, fixed). params = {"pi": {"actor", "log_std"},
    "critic"}: the two parts have their own optimizers."""
    actor = {k: jnp.asarray(v) for k, v in sft.items() if k not in FIXED}
    fixed = {k: jnp.asarray(sft[k]) for k in FIXED}
    params = {"pi": {"actor": actor, "log_std": jnp.full(N_ACT, T["log_std_init"], jnp.float32)},
              "critic": init_mlp(key, (PRIV_DIM, *T["critic_hidden"], 1), 1.0)}
    return params, fixed


def init_opt(params):
    return {"pi": adam_init(params["pi"]), "critic": adam_init(params["critic"])}


def project(pi):
    return {**pi, "log_std": jnp.clip(pi["log_std"], *T["log_std_range"])}


def gauss_logp(mean, log_std, a):
    return jnp.sum(-0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi), axis=-1)


def critic(cparams, norm, priv):
    return mlp(cparams, (priv - norm["mean"]) / norm["std"])[..., 0]


def masked_mean(x, mask):
    return jnp.sum(jnp.where(mask > 0, x, 0.0)) / jnp.maximum(jnp.sum(mask), 1.0)


def done_trigger(d_logit, goal_jaw, done_label, active, run_len, trig_step, trig_false, step_count):
    """The real runner's handoff rule, one observed state: done prob >= DONE_THRESH with the jaw goal open, DONE_STEPS
    in a row. `active` = this env observes a state now; an inactive env keeps its run length (it is called twice per
    step: on the pre-step state while alive, and on the final state only at the terminal step). Fires once; "false"
    when the privileged done label is not true at the firing state."""
    ok = (jax.nn.sigmoid(d_logit) >= DONE_THRESH) & (goal_jaw >= JAW_OPEN)
    run_len = jnp.where(active, jnp.where(ok, run_len + 1, 0), run_len)
    fire = (run_len >= DONE_STEPS) & (trig_step < 0) & active
    return run_len, jnp.where(fire, step_count, trig_step), jnp.where(fire, done_label < 0.5, trig_false)


EVAL_NUDGE_ABOVE_M, EVAL_NUDGE_M = 0.07, 0.04     # the MJX validation nudge: eval_5cb_sim's trigger height and shove


def nudge_cfg_at(i, default):
    """The nudge settings (sim/pickup_rl_mjx nudge_cfg) for iteration i of this run: T["nudge_cfg"] ramped from
    T["nudge_cfg_start"] over T["nudge_ramp_iterations"]; the env's default when the run sets none."""
    if "nudge_cfg" not in T:
        return default
    end = jnp.asarray(T["nudge_cfg"], jnp.float32)
    start = jnp.asarray(T.get("nudge_cfg_start", T["nudge_cfg"]), jnp.float32)
    frac = min(i / max(T.get("nudge_ramp_iterations", 1), 1), 1.0)
    return start + (end - start) * frac


def make(env, n_envs, steps, sft_weights, eval_episodes=None, eval_sev=None, eval_nudge=None):
    """Returns jitted (rollout, update_critic, update_ppo, evaluate). sft_weights: the frozen SFT actor (anchor).
    eval_nudge: optional bool (n_envs,): those validation episodes get the geometric eval nudge."""
    W_sft = {k: jnp.asarray(v) for k, v in sft_weights.items()}
    sft_log_std = float(T["log_std_init"])
    reset = jax.vmap(env.reset, in_axes=(0, None, None))
    reset_eval = jax.vmap(env.reset_from, in_axes=(0, 0, 0, None, None))
    no_nudge = jnp.zeros_like(env.nudge_cfg)
    step = jax.vmap(env.step)

    def run(params, fixed, norm, states, key, deterministic):
        W = {**params["pi"]["actor"], **fixed}
        log_std = params["pi"]["log_std"]

        def body(carry, k):
            states, h, alive, run_len, trig_step, trig_false, outcome, length, nudged = carry
            k_act, k_env = jax.random.split(k)
            mean, d_logit, h = actor_step(jnp, W, h, states.obs)
            noise = jax.random.normal(k_act, mean.shape) * jnp.exp(log_std)
            action = mean if deterministic else mean + noise
            logp = gauss_logp(mean, log_std, action)
            value = critic(params["critic"], norm, states.priv)
            # A finished env holds its pose (zero goal deltas); its steps are masked out below.
            new, reward, done, info = step(states, jnp.where(alive[:, None], action, 0.0),
                                           jax.random.split(k_env, n_envs))
            run_len, trig_step, trig_false = done_trigger(d_logit, states.env.goal_counts[:, 5], states.done_label, alive,
                                                     run_len, trig_step, trig_false, states.env.step_count)
            terminal = done & alive
            # The env ends on the 10th held step: the actor reads that final state once more (the real runner would).
            _, d_last, _ = actor_step(jnp, W, h, new.obs)
            run_len, trig_step, trig_false = done_trigger(d_last, new.env.goal_counts[:, 5], new.done_label, terminal,
                                                     run_len, trig_step, trig_false, new.env.step_count)
            outcome = jnp.where(terminal, info["outcome"], outcome)
            length = jnp.where(terminal, new.env.step_count, length)
            nudged = nudged | (info["nudged_now"] & alive)
            out = {"obs": states.obs, "priv": states.priv, "action": action, "logp": logp, "value": value,
                   "reward": jnp.where(alive, reward, 0.0), "alive": alive.astype(jnp.float32), "terminal": terminal,
                   "done_label": states.done_label, "refused": info["refused"] & alive}
            alive = alive & ~done
            return (new, h, alive, run_len, trig_step, trig_false, outcome, length, nudged), out

        n = states.obs.shape[0]
        zi = jnp.zeros(n, jnp.int32)
        init = (states, jnp.zeros((n, W["gru_whh"].shape[1])), jnp.ones(n, bool), zi, -jnp.ones(n, jnp.int32),
                jnp.zeros(n, bool), zi, zi, jnp.zeros(n, bool))
        final, traj = jax.lax.scan(body, init, jax.random.split(key, steps))
        _, _, _, _, trig_step, trig_false, outcome, length, nudged = final
        stats = {"outcome": outcome, "length": length, "trig_step": trig_step, "trig_false": trig_false,
                 "sev": states.sev, "nudged": nudged}
        return traj, stats

    def scan_actor(W, obs):
        """Whole episodes (T, n, 42) from h0 = 0 -> means (T, n, 6), done logits (T, n)."""
        def body(h, o):
            mean, d_logit, h = actor_step(jnp, W, h, o)
            return h, (mean, d_logit)
        _, (mean, d_logit) = jax.lax.scan(body, jnp.zeros((obs.shape[1], W["gru_whh"].shape[1])), obs)
        return mean, d_logit

    @jax.jit
    def rollout(params, fixed, norm, key, nudge_cfg):
        k_reset, k_run = jax.random.split(key)
        states = reset(jax.random.split(k_reset, n_envs), None, nudge_cfg)
        traj, stats = run(params, fixed, norm, states, k_run, False)
        traj["sft_mean"], _ = scan_actor(W_sft, traj["obs"])
        adv, ret = gae(traj["reward"], traj["value"], traj["terminal"])
        traj["adv"], traj["ret"] = adv, ret
        return traj, stats

    def gae(rewards, values, terminal):
        def body(carry, xs):
            next_value, next_adv = carry
            r, v, term = xs
            nd = 1.0 - term.astype(jnp.float32)
            delta = r + T["gamma"] * next_value * nd - v
            adv = delta + T["gamma"] * T["gae_lambda"] * nd * next_adv
            return (v, adv), adv
        zero = jnp.zeros_like(values[0])
        _, adv = jax.lax.scan(body, (zero, zero), (rewards, values, terminal), reverse=True)
        return adv, adv + values

    def explained_variance(traj):
        m = traj["alive"]
        r, v = traj["ret"], traj["value"]
        var = masked_mean((r - masked_mean(r, m)) ** 2, m)
        return 1.0 - masked_mean((r - v - masked_mean(r - v, m)) ** 2, m) / (var + 1e-8)

    def episodes_mb(traj, idx):
        """Minibatch of whole episodes: (T, B, ...) slices along the env axis."""
        keys = ("obs", "priv", "action", "logp", "adv", "ret", "alive", "done_label", "sft_mean")
        return {k: traj[k][:, idx] for k in keys}

    def actor_loss(pi, fixed, mb, kl_coef, adv_mean, adv_std):
        mean, d_logit = scan_actor({**pi["actor"], **fixed}, mb["obs"])
        log_std = pi["log_std"]
        m = mb["alive"]
        adv = (mb["adv"] - adv_mean) / (adv_std + 1e-8)
        log_ratio = jnp.where(m > 0, gauss_logp(mean, log_std, mb["action"]) - mb["logp"], 0.0)
        ratio = jnp.exp(log_ratio)
        pg = -masked_mean(jnp.minimum(adv * ratio, adv * jnp.clip(ratio, 1 - T["clip"], 1 + T["clip"])), m)
        # Reverse KL to N(SFT mean, SFT std) per joint: log(s0/s) + (s^2 + (mu - mu0)^2) / (2 s0^2) - 1/2.
        kl = masked_mean(jnp.sum(sft_log_std - log_std + (jnp.exp(2 * log_std) + (mean - mb["sft_mean"]) ** 2)
                                 / (2 * math.exp(2 * sft_log_std)) - 0.5, -1), m)
        y = mb["done_label"]       # BCE with logits and a positive-class weight (torch's pos_weight formula)
        bce = masked_mean((1 - y) * d_logit + (1 + (T["done_pos_weight"] - 1) * y) * jax.nn.softplus(-d_logit), m)
        clipfrac = masked_mean((jnp.abs(ratio - 1) > T["clip"]).astype(jnp.float32), m)
        approx_kl = masked_mean((ratio - 1) - log_ratio, m)
        total = pg + kl_coef * kl + T["done_coef"] * bce
        return total, {"pg_loss": pg, "kl_sft": kl, "done_bce": bce, "clipfrac": clipfrac, "approx_kl": approx_kl}

    def critic_loss(cparams, norm, mb):
        return masked_mean((mb["ret"] - critic(cparams, norm, mb["priv"])) ** 2, mb["alive"])

    def minibatches(key):
        b = min(T["minibatch_episodes"], n_envs)
        n_mb = max(n_envs // b, 1)
        return jax.random.permutation(key, n_envs)[:n_mb * b].reshape(n_mb, b)

    def critic_step(cparams, copt, norm, mb, lr):
        loss, g = jax.value_and_grad(critic_loss)(cparams, norm, mb)
        g, gn = clip_norm(g, T["max_grad_norm"])
        cparams, copt = adam_step(cparams, g, copt, lr)
        return cparams, copt, loss, gn

    @jax.jit
    def update_critic(params, opt, norm, traj, key, lr):
        def epoch(carry, k):
            def mb_step(carry, idx):
                c, copt = carry
                c, copt, loss, _ = critic_step(c, copt, norm, episodes_mb(traj, idx), lr)
                return (c, copt), loss
            return jax.lax.scan(mb_step, carry, minibatches(k))
        (c, copt), losses = jax.lax.scan(epoch, (params["critic"], opt["critic"]), jax.random.split(key, T["epochs"]))
        return {**params, "critic": c}, {**opt, "critic": copt}, {"value_loss": losses.mean(),
                                                                  "explained_variance": explained_variance(traj)}

    def replay_logp_error(params, fixed, traj):
        """Mean |log prob of the rollout's actions, replayed from h0 = 0 - the rollout's|, before any update: ~0 if
        the BPTT replay reproduces the rollout (a correctness check, logged every iteration)."""
        mean, _ = scan_actor({**params["pi"]["actor"], **fixed}, traj["obs"])
        return masked_mean(jnp.abs(gauss_logp(mean, params["pi"]["log_std"], traj["action"]) - traj["logp"]),
                           traj["alive"])

    @jax.jit
    def update_ppo(params, opt, fixed, norm, traj, key, lr, kl_coef):
        logp_error = replay_logp_error(params, fixed, traj)
        m = traj["alive"]
        adv_mean = masked_mean(traj["adv"], m)
        adv_std = jnp.sqrt(masked_mean((traj["adv"] - adv_mean) ** 2, m))
        zero_aux = {k: jnp.zeros(()) for k in ACTOR_METRICS}

        def actor_update(pi, popt, mb):
            (_, aux), g = jax.value_and_grad(actor_loss, has_aux=True)(pi, fixed, mb, kl_coef, adv_mean, adv_std)
            g, gn = clip_norm(g, T["max_grad_norm"])
            pi, popt = adam_step(pi, g, popt, lr)
            return project(pi), popt, {**aux, "grad_norm_actor": gn}

        def epoch(carry, k):
            def mb_step(carry, idx):
                pi, popt, c, copt, stopped = carry
                mb = episodes_mb(traj, idx)
                c, copt, vloss, gnc = critic_step(c, copt, norm, mb, lr)         # the critic always updates
                pi, popt, aux = jax.lax.cond(stopped, lambda: (pi, popt, zero_aux),
                                             lambda: actor_update(pi, popt, mb))
                updated = ~stopped
                # approx_kl is measured before this minibatch's step: the drift so far this iteration.
                stopped = stopped | (aux["approx_kl"] > T["target_kl"])
                return (pi, popt, c, copt, stopped), {**aux, "value_loss": vloss, "grad_norm_critic": gnc,
                                                      "updated": updated.astype(jnp.float32)}
            return jax.lax.scan(mb_step, carry, minibatches(k))
        carry = (params["pi"], opt["pi"], params["critic"], opt["critic"], jnp.array(False))
        (pi, popt, c, copt, _), aux = jax.lax.scan(epoch, carry, jax.random.split(key, T["epochs"]))
        u = aux["updated"]
        metrics = {k: jnp.sum(aux[k] * u) / jnp.maximum(u.sum(), 1.0) for k in ACTOR_METRICS}
        metrics.update(value_loss=aux["value_loss"].mean(), grad_norm_critic=aux["grad_norm_critic"].mean(),
                       updates_done=u.sum(), explained_variance=explained_variance(traj), logp_replay_error=logp_error)
        return {"pi": pi, "critic": c}, {"pi": popt, "critic": copt}, metrics

    @jax.jit
    def evaluate(params, fixed, norm, key):
        """Deterministic: eval_episodes (a batched Episode of n_envs draws) at the severities eval_sev; no nudges,
        except the eval_nudge episodes (geometric: the seat within 7 cm above the resting ball, a 4 cm shove)."""
        k_reset, k_run = jax.random.split(key)
        states = reset_eval(eval_episodes, jax.random.split(k_reset, n_envs), eval_sev, no_nudge, 0.0)
        planned = jnp.zeros(n_envs, bool) if eval_nudge is None else eval_nudge
        states = states._replace(nudge_mode=jnp.where(planned, 1, 0).astype(jnp.int32),
                                 nudge_above=jnp.full(n_envs, EVAL_NUDGE_ABOVE_M), nudge_dist=jnp.full(n_envs, EVAL_NUDGE_M))
        _, stats = run(params, fixed, norm, states, k_run, True)
        return {**stats, "planned_nudge": planned}

    return rollout, update_critic, update_ppo, evaluate


def summarize(stats, prefix=""):
    """Host-side numbers from a rollout's / eval's per-env stats."""
    s = {k: np.asarray(v) for k, v in jax.device_get(stats).items()}
    ok = s["outcome"] == CODE["success"]
    fired = s["trig_step"] >= 0
    out = {f"{prefix}success": ok.mean(), f"{prefix}lost": (s["outcome"] == CODE["lost"]).mean(),
           f"{prefix}timeout": (s["outcome"] == CODE["timeout"]).mean(),
           f"{prefix}steps_median": float(np.median(s["length"][ok])) if ok.any() else float("nan"),
           f"{prefix}trigger_fired": fired.mean(),
           f"{prefix}false_handoff": (fired & s["trig_false"]).sum() / max(fired.sum(), 1),
           f"{prefix}trigger_in_success": (fired & ok).sum() / max(ok.sum(), 1)}
    for i, name in enumerate(("clean", "moderate", "harsh")):
        m = s["sev"] == i
        if m.any():
            out[f"{prefix}success_{name}"] = ok[m].mean()
    if s["nudged"].any():
        out[f"{prefix}success_nudged"] = ok[s["nudged"]].mean()
        out[f"{prefix}success_unnudged"] = ok[~s["nudged"]].mean()
    if "planned_nudge" in s and s["planned_nudge"].any():      # validation groups by plan (a planned nudge may not fire)
        out[f"{prefix}success_no_nudge"] = ok[~s["planned_nudge"]].mean()
        out[f"{prefix}success_nudge_planned"] = ok[s["planned_nudge"]].mean()
    return {k: float(v) for k, v in out.items()}


def train(env, sft_weights, seed=0, iterations=None, n_envs=None, steps=None, eval_episodes=None, eval_sev=None,
          eval_nudge=None, log=print, checkpoint=None, resume=None, init=None):
    """Critic warm-up, then PPO. checkpoint(blob, iteration, history) every checkpoint_every iterations.
    resume: this run's own checkpoint (continue). init: another run's checkpoint to start from (run 2: actor, critic,
    optimizers and normalization taken over; no warm-up; this run's iteration count, LR schedule and nudge ramp start
    at 0)."""
    n_envs, steps = n_envs or T["envs"], steps or T["episode_steps"]
    iterations = iterations or T["iterations"]
    rollout, update_critic, update_ppo, evaluate = make(env, n_envs, steps, sft_weights, eval_episodes, eval_sev,
                                                        eval_nudge)
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    params, fixed = init_params(k_init, sft_weights)
    opt = init_opt(params)
    t0 = time.time()
    history, phase, first, warm = [], "warmup", 0, 0
    norm = None
    if resume is None and init is not None:
        saved = pickle.loads(init)
        params = jax.tree.map(jnp.asarray, saved["params"])
        norm = jax.tree.map(jnp.asarray, saved["norm"])
        opt = jax.tree.map(jnp.asarray, saved["opt"])
        if T.get("init_warmup", 0) > 0:
            opt["pi"] = adam_init(params["pi"])
            phase = "warmup"
            log(f"initialized from a checkpoint at its iteration {saved['iteration']} ({saved['phase']}); "
                f"critic warm-up for {T['init_warmup']} iterations")
        else:
            phase = "ppo"
            log(f"initialized from a checkpoint at its iteration {saved['iteration']} ({saved['phase']})")
    if resume is not None:
        saved = pickle.loads(resume)
        params = jax.tree.map(jnp.asarray, saved["params"])
        norm = jax.tree.map(jnp.asarray, saved["norm"])
        opt = jax.tree.map(jnp.asarray, saved["opt"])
        phase, first, warm, history = saved["phase"], saved["iteration"], saved["warm"], saved["history"]
        key = jax.random.fold_in(key, first)
        log(f"resumed at iteration {first} ({phase})")
    i = first
    while i < iterations:
        key, k_roll, k_upd, k_eval = jax.random.split(key, 4)
        if norm is None:
            # The critic's input normalization: the first rollout's statistics, then fixed. A placeholder of the same
            # shape for this first rollout, so rollout compiles once.
            traj, _ = rollout(params, fixed, {"mean": jnp.zeros(PRIV_DIM), "std": jnp.ones(PRIV_DIM)}, k_roll,
                              nudge_cfg_at(i, env.nudge_cfg))
            pr = np.asarray(traj["priv"]).reshape(-1, traj["priv"].shape[-1])
            alive = np.asarray(traj["alive"]).reshape(-1) > 0
            norm = {"mean": jnp.asarray(pr[alive].mean(0)), "std": jnp.asarray(np.maximum(pr[alive].std(0), 1e-2))}
        cfg = nudge_cfg_at(i, env.nudge_cfg)
        traj, stats = rollout(params, fixed, norm, k_roll, cfg)
        ran = phase                    # the update this iteration runs (the phase may switch after it)
        if phase == "warmup":
            params, opt, losses = update_critic(params, opt, norm, traj, k_upd, T["critic_lr"])
            warm += 1
            ev = float(losses["explained_variance"])
            fixed_warm = T.get("init_warmup", 0)
            done_warm = (warm >= fixed_warm) if fixed_warm > 0 else (ev >= T["critic_warmup_ev"] or warm >= T["critic_warmup_max"])
            if done_warm:
                phase = "ppo"          # the critic's Adam state carries over; the actor's starts fresh
                log(f"critic warm-up done after {warm} iterations (explained variance {ev:.3f})")
        else:
            j = i - warm
            frac = min(j / max(iterations - warm - 1, 1), 1.0)
            lr = T["lr"][0] + (T["lr"][1] - T["lr"][0]) * frac
            kl = T["kl_coef"][0] + (T["kl_coef"][1] - T["kl_coef"][0]) * min(j / T["kl_decay_iterations"], 1.0)
            params, opt, losses = update_ppo(params, opt, fixed, norm, traj, k_upd, lr, kl)
        metrics = {**summarize(stats), **{k: float(v) for k, v in jax.device_get(losses).items()},
                   "phase": ran, "iteration": i + 1, "nudge_dist_hi": float(cfg[5]), "steps": (i + 1) * n_envs * steps,
                   "std": float(np.exp(np.asarray(params["pi"]["log_std"])).mean()),
                   "refused_share": float(np.asarray(traj["refused"]).sum() / max(np.asarray(traj["alive"]).sum(), 1)),
                   "wall_s": round(time.time() - t0, 1)}
        if eval_episodes is not None and ((i + 1) % T["eval_every"] == 0 or i + 1 == iterations):
            metrics.update(summarize(evaluate(params, fixed, norm, k_eval), prefix="val_"))
        history.append(metrics)
        log(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()))
        i += 1
        if checkpoint is not None and (i % T["checkpoint_every"] == 0 or i == iterations):
            host = lambda x: jax.tree.map(np.asarray, jax.device_get(x))    # noqa: E731
            checkpoint(pickle.dumps({"params": host(params), "norm": host(norm), "opt": host(opt), "phase": phase,
                                     "iteration": i, "warm": warm, "history": history,
                                     "actor": export_actor(params, fixed)}), i, history)
    return params, fixed, norm, history


def export_actor(params, fixed):
    """The trained actor as sim/pickup_rl weights (numpy), for the CPU eval and the real arm."""
    return {k: np.asarray(v) for k, v in {**jax.device_get(params["pi"]["actor"]), **jax.device_get(fixed)}.items()}
