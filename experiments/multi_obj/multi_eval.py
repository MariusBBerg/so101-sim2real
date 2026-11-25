"""Step 7 multi-object pickup evaluation: fixed draws, 4 shapes x 4 arms, the deterministic actor.

Arms (LAB_NOTES Step 7 pickup PRE-REGISTRATION):
  clean        v7_start + jitter, no nudge, no drop
  empty_start  the episode starts with the open cup raised and EMPTY (EMPTY_CUP_POSE): a hard negative for the
               handoff trigger; success still means picking the object up
  drop         a forced drop: the first time the object is carried above the milestone height it is put back on the
               table 9 cm away; success = picked up again and held
  nudge        the Step 6 validation nudge: geometric trigger (the seat within 7 cm above the resting object), 4 cm shove
Severities alternate clean / moderate inside every cell (as Step 6's validation halves).

"False handoff" = the real runner's learned trigger (done p >= 0.5 for 10 steps in a row with the jaw goal open) fires
while the privileged done label is false. Same rule as experiments/rl_pickup/ppo_rnn.done_trigger.
"""

import jax
import jax.numpy as jnp
import numpy as np

from experiments.rl_pickup.ppo_rnn import EVAL_NUDGE_ABOVE_M, EVAL_NUDGE_M, done_trigger
from sim.multi_object_mjx import EMPTY_CUP_POSE
from sim.multi_object_model import OPENING, SHAPES, make_object
from sim.pickup_rl import actor_step
from sim.pickup_rl_mjx import CODE, V7_START

ARMS = ("clean", "empty_start", "drop", "nudge")


def object_of_shape(key, shape, min_extent=0.018, drag_probability=0.5):
    """sim/multi_object_model.sample_object with the shape fixed (same ranges for everything else)."""
    u = jax.random.uniform(key, (6,))
    extent = min_extent + (jnp.where(shape == 0, OPENING, 0.048) - min_extent) * u[0]
    return make_object(shape, extent, 1.0 + 0.8 * u[1], 0.003 + 0.057 * u[2],
                       jnp.where(u[3] < drag_probability, 0.35 + 0.95 * u[4], 0.0), 0.001 + 0.008 * u[5])


def make_draws(env, seed, per_cell):
    """Batched draws for len(SHAPES) x len(ARMS) cells of per_cell episodes. Returns (draws, sev, nudge, shape, arm);
    the last four are int / bool arrays of length n = 16 * per_cell. Depends only on (seed, per_cell)."""
    n_cells = len(SHAPES) * len(ARMS)
    n = n_cells * per_cell
    cell = np.repeat(np.arange(n_cells), per_cell)
    shape = jnp.asarray(cell // len(ARMS), jnp.int32)
    arm = jnp.asarray(cell % len(ARMS), jnp.int32)
    k_plant, k_obj = jax.random.split(jax.random.PRNGKey(seed))
    draws = jax.vmap(env.sample_episode)(jax.random.split(k_plant, n))
    objects = jax.vmap(object_of_shape, in_axes=(0, 0, None))(jax.random.split(k_obj, n), shape, env.min_extent_m)
    empty = arm == ARMS.index("empty_start")
    pose = jnp.asarray(EMPTY_CUP_POSE, draws.plant.start.dtype)
    # The env's own empty-start share (sample_episode) must not leak into the other arms (Neon audit 2026-11-24):
    # those draws get v7_start (without jitter) instead.
    leaked = jnp.all(draws.plant.start == pose, axis=1) & ~empty
    start = jnp.where(leaked[:, None], jnp.asarray(V7_START, pose.dtype), draws.plant.start)
    start = jnp.where(empty[:, None], pose, start)
    plant = draws.plant._replace(start=start, target=start)
    draws = draws._replace(plant=plant, object=objects, drop_planned=arm == ARMS.index("drop"))
    sev = jnp.asarray(np.arange(n) % 2, jnp.int32)
    nudge = arm == ARMS.index("nudge")
    return draws, sev, nudge, shape, arm


PROBE = ("in_cup", "near", "tilt_deg", "height_mm", "seat_mm", "held_steps", "jaw_goal")


def probe(state):
    """The done label's parts in one batch of states, read from the privileged critic inputs (layout of
    MultiObjectMJX.observe: obs, then ball 3, velocity 3, ball-in-cup-frame 3, 12 plant / geometry values, ...).
    Diagnostic only: nothing trains or selects on it. -> (n, len(PROBE))"""
    o, p = state.obs.shape[-1], state.priv
    return jnp.stack([p[:, o + 15], p[:, o + 16], p[:, o + 17] * 180.0, p[:, o + 18] * 100.0,
                      jnp.linalg.norm(p[:, o + 6:o + 9], axis=1) * 100.0,
                      state.env.held_steps.astype(jnp.float32), state.env.goal_counts[:, 5].astype(jnp.float32)], 1)


def make_evaluate(env, n):
    """Jitted evaluate(weights, draws, sev, nudge, key) -> per-episode stats (dict of (n,) or (n, 7) arrays).
    Also: the probe at the trigger's firing state, at the final state, and the most held steps (diagnostics)."""
    reset = jax.vmap(env.reset_from, in_axes=(0, 0, 0, None))
    step = jax.vmap(env.step)
    no_nudge = jnp.zeros_like(env.nudge_cfg)

    @jax.jit
    def evaluate(W, draws, sev, nudge, key):
        k_reset, k_run = jax.random.split(key)
        states = reset(draws, jax.random.split(k_reset, n), sev, no_nudge)
        states = states._replace(nudge_mode=jnp.where(nudge, 1, 0).astype(jnp.int32),
                                 nudge_above=jnp.full(n, EVAL_NUDGE_ABOVE_M), nudge_dist=jnp.full(n, EVAL_NUDGE_M))

        def body(carry, k):
            (states, h, alive, run_len, trig_step, trig_false, outcome, length, nudged, dropped, overflow,
             fire_probe, end_probe, max_held) = carry
            mean, d_logit, h = actor_step(jnp, W, h, states.obs)
            new, _, done, info = step(states, jnp.where(alive[:, None], mean, 0.0), jax.random.split(k, n))
            before = trig_step
            run_len, trig_step, trig_false = done_trigger(d_logit, states.env.goal_counts[:, 5], states.done_label,
                                                          alive, run_len, trig_step, trig_false,
                                                          states.env.step_count)
            fire_probe = jnp.where(((before < 0) & (trig_step >= 0))[:, None], probe(states), fire_probe)
            terminal = done & alive
            _, d_last, _ = actor_step(jnp, W, h, new.obs)       # the final state is read once more (as Step 6)
            before = trig_step
            run_len, trig_step, trig_false = done_trigger(d_last, new.env.goal_counts[:, 5], new.done_label, terminal,
                                                          run_len, trig_step, trig_false, new.env.step_count)
            fire_probe = jnp.where(((before < 0) & (trig_step >= 0))[:, None], probe(new), fire_probe)
            end_probe = jnp.where(terminal[:, None], probe(new), end_probe)
            max_held = jnp.where(alive, jnp.maximum(max_held, new.env.held_steps), max_held)
            outcome = jnp.where(terminal, info["outcome"], outcome)
            length = jnp.where(terminal, new.env.step_count, length)
            nudged = nudged | (info["nudged_now"] & alive)
            dropped = dropped | (info["dropped_now"] & alive)
            overflow = overflow | (info["overflow"] & alive)
            return (new, h, alive & ~done, run_len, trig_step, trig_false, outcome, length, nudged, dropped,
                    overflow, fire_probe, end_probe, max_held), None

        zi, zb = jnp.zeros(n, jnp.int32), jnp.zeros(n, bool)
        h0 = jnp.zeros((n, W["gru_whh"].shape[1]), jnp.float32)
        zp = jnp.full((n, len(PROBE)), jnp.nan, jnp.float32)
        init = (states, h0, jnp.ones(n, bool), zi, -jnp.ones(n, jnp.int32), zb, zi, zi, zb, zb, zb, zp, zp, zi)
        final, _ = jax.lax.scan(body, init, jax.random.split(k_run, env.steps))
        (_, _, _, _, trig_step, trig_false, outcome, length, nudged, dropped, overflow,
         fire_probe, end_probe, max_held) = final
        return {"outcome": outcome, "length": length, "trig_step": trig_step, "trig_false": trig_false,
                "nudged": nudged, "dropped": dropped, "overflow": overflow,
                "fire_probe": fire_probe, "end_probe": end_probe, "max_held": max_held}

    return evaluate


def summarize(stats, shape, arm):
    """Per-cell and pooled numbers (plain floats / ints, JSON-ready)."""
    s = {k: np.asarray(v) for k, v in jax.device_get(stats).items()}
    shape, arm = np.asarray(shape), np.asarray(arm)
    ok = s["outcome"] == CODE["success"]
    fired = s["trig_step"] >= 0
    false = fired & s["trig_false"]
    cells = {}
    for i, sh in enumerate(SHAPES):
        for j, a in enumerate(ARMS):
            m = (shape == i) & (arm == j)
            cells[f"{sh}/{a}"] = {"n": int(m.sum()), "success": float(ok[m].mean()),
                                  "fired": int(fired[m].sum()), "false_handoff": int(false[m].sum()),
                                  "nudged": int(s["nudged"][m].sum()), "dropped": int(s["dropped"][m].sum())}
    per_arm = {a: float(ok[arm == j].mean()) for j, a in enumerate(ARMS)}
    false_by_arm = {a: float(false[arm == j].mean()) for j, a in enumerate(ARMS)}   # share of the arm's episodes
    per_shape_clean = {sh: float(ok[(shape == i) & (arm == 0)].mean()) for i, sh in enumerate(SHAPES)}
    return {"score": float(np.mean([c["success"] for c in cells.values()])),   # equal weight per cell
            "success_by_arm": per_arm, "clean_by_shape": per_shape_clean,
            "false_handoff_rate": float(false.sum() / max(fired.sum(), 1)), "fired": int(fired.sum()),
            "false_handoff_by_arm": false_by_arm,
            "trigger_in_success": float((fired & ok).sum() / max(ok.sum(), 1)),
            "false_handoffs": int(false.sum()), "lost": float((s["outcome"] == CODE["lost"]).mean()),
            "timeout": float((s["outcome"] == CODE["timeout"]).mean()),
            "steps_median_success": float(np.median(s["length"][ok])) if ok.any() else None,
            "overflow_episodes": int(s["overflow"].sum()), "cells": cells}


def evaluate_batched(evaluate, batch, weights, n_worlds, seed):
    """Run `evaluate` (built for n_worlds) over draws longer than n_worlds in slices; the noise key depends on the
    draw seed (validation and gate must not share sensor / disturbance noise). -> summarize() dict."""
    draws, sev, nudge, shape, arm = batch
    n = shape.shape[0]
    if n % n_worlds:
        raise ValueError("episode count must be a multiple of the world count")
    W = {k: jnp.asarray(v) for k, v in weights.items()}
    parts = []
    for i, k in enumerate(jax.random.split(jax.random.PRNGKey(seed + 1), n // n_worlds)):
        sl = slice(i * n_worlds, (i + 1) * n_worlds)
        parts.append(jax.device_get(evaluate(W, jax.tree.map(lambda x: x[sl], draws), sev[sl], nudge[sl], k)))
    stats = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    return summarize(stats, shape, arm)
