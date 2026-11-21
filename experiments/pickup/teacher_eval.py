"""Step 5b teacher evaluation (plans/step5_pickup.md): IK approach (sim/pickup_ik.py) -> RL grasp policy. Sim only.

Every episode starts from the FULL start (the high pose, + jitter), the ball anywhere in the pickup zone
(sim/pickup_env_mjx.ZONE_X_CM x +-ZONE_ANGLE_DEG), with the env's full randomization (hidden lift sag, frictions,
torque, latency, ball-observation bias) unless NOMINAL. The pre-grasp comes from the lookup on the SEEN ball (bias
included). Approach: straight joint-space moves at the env's speed limit to a hover pose 5 cm above the pre-grasp (jaw open), down
(jaw open), then the jaw closes to the pre-grasp opening; 10 settle steps (the screen may refuse
steps: they are counted). At the pre-grasp the RL policy (deterministic mean) takes over until the episode ends.
Reports success overall, by ball distance and angle, and the failure modes by phase.

Run from the repo root:  .venv/bin/python -m experiments.pickup.teacher_eval [policy.pkl ...]
"""

import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import config
from experiments.gpu.ppo import mlp
from sim.pickup_env_mjx import CODE, OUTCOMES, PickupMJX
from sim.pickup_ik import PregraspLookup

EPISODES = 128
SEED = 900
NOMINAL = False
SETTLE_STEPS = 10          # hold the pre-grasp with zero actions before the handoff (the arm settles, last action 0)
POLICY_STEPS = 150         # the policy's own budget after the handoff (its training episode length)
TIME_INDEX = 31            # observation slot of t / T: the policy gets its own clock from the handoff
# Handoff check (2026-11-21, run 7 policy, nominal, 64 episodes): spawned at the IK pre-grasp 64 / 64; arriving there by
# the approach 4 / 64: the policy had never seen a moving arm, a non-zero last action or a late clock at a claw start.
POLICIES = ("policies/gpu_pickup/run6_final.pkl", "policies/gpu_pickup/run7_final.pkl")


def make_episode(env, lookup, params):
    def episode(key):
        e = env.sample_episode(key, 1.0)
        # Always the full start. Fix (2026-11-21): the kind used to be overwritten BEFORE this test, so e.start stayed
        # whatever pool pose the draw had (15 % of episodes with the run-7 curriculum, all with run 8's no-full-start
        # mix): the 38 % / 34 % results were contaminated.
        full = jnp.clip(jnp.asarray((1381, 1994, 2982, 1261, 2048, 3200), jnp.float32), env.low, env.high)
        e = e._replace(start=jnp.where(e.kind == 0, e.start, full), kind=jnp.array(0))
        if NOMINAL:
            e = e._replace(lift_offset=jnp.array(0.0), torque_scale=jnp.array(1.0), jaw_friction=jnp.array(1.0),
                           ball_slide=jnp.array(0.6), ball_bias=jnp.zeros(2))
        state, obs = env.reset_from(e, jax.random.fold_in(key, 1))
        ball = state.data.xpos[env.ball_body][:2]
        seen = env.from_ruler(env.to_ruler(ball) + e.ball_bias)
        target, hover, lookup_err = lookup(seen)
        target, hover = jnp.clip(target, env.low, env.high), jnp.clip(hover, env.low, env.high)
        # Jaw fully open (3200) until the arm is down: at 2600 the moving-jaw tip hangs low and pushed the ball 1.8 cm
        # (median) before the hover and 3.7 cm before the pre-grasp (2026-11-21, nominal, 32 episodes).
        hover = hover.at[5].set(3200.0)
        down_open = target.at[5].set(3200.0)

        def body(carry, t):
            state, obs, approaching, hovered, done, out, approach_steps, refused, knocked_in_approach, settle, handoff, down = carry
            hovered = hovered | (jnp.max(jnp.abs(hover - state.goal_counts)) < 1.0)
            down = down | (hovered & (jnp.max(jnp.abs(down_open - state.goal_counts)) < 1.0))
            # hover (jaw open) -> straight down (jaw open) -> close the jaw to the pre-grasp opening in place
            waypoint = jnp.where(down, target, jnp.where(hovered, down_open, hover))
            diff = waypoint - state.goal_counts
            scale = jnp.maximum(jnp.max(jnp.abs(diff) / env.max_delta), 1.0)
            approach_action = diff / scale / env.max_delta          # a straight line in joint space at the speed limit
            arrived = down & (jnp.max(jnp.abs(diff)) < 1.0)
            settling = arrived & (settle < SETTLE_STEPS)
            settle = settle + settling
            approaching = approaching & ~(arrived & ~settling)
            handoff = jnp.where(approaching, t + 1, handoff)          # the step the policy takes over
            policy_obs = obs.at[TIME_INDEX].set((t - handoff) / POLICY_STEPS)
            action = jnp.where(approaching, jnp.where(settling, 0.0, approach_action), mlp(params["pi"], policy_obs))
            state2, obs2, r, term, _, info = env.step(state, action, jax.random.fold_in(key, t + 10))
            new_out = jnp.where(done, out, info["outcome"])
            knocked_in_approach = knocked_in_approach | (~done & approaching & (info["outcome"] != 0))
            refused = refused + (~done & approaching & info["refused"])
            approach_steps = approach_steps + (~done & approaching)
            return (state2, obs2, approaching, hovered, done | term, new_out, approach_steps, refused, knocked_in_approach,
                    settle, handoff, down), None

        init = (state, obs, jnp.array(True), jnp.array(False), jnp.array(False), jnp.array(0), jnp.array(0), jnp.array(0),
                jnp.array(False), jnp.array(0), jnp.array(0), jnp.array(False))
        (state, obs, approaching, hovered, done, out, steps, refused, knocked_a, settle, handoff, down), _ = jax.lax.scan(body, init, jnp.arange(env.steps))
        ruler = env.to_ruler(ball) - env.axis
        return {"outcome": out, "approach_steps": steps, "refused": refused,
                "failed_in_approach": knocked_a & (out != CODE["timeout"]),   # a timeout counts as never_arrived
                "never_arrived": approaching, "x_cm": (ruler[0] + env.axis[0] - config.THROW_F3_EDGE_X) * 100,
                "angle_deg": jnp.degrees(jnp.arctan2(ruler[1], ruler[0])), "lookup_err_cm": lookup_err * 100,
                "lift_offset_deg": jnp.degrees(e.lift_offset)}
    return episode


def report(name, r):
    names = np.array([OUTCOMES[int(o)] or "running" for o in r["outcome"]])
    ok = names == "success"
    print(f"\n{name}: success {ok.sum()}/{len(ok)} ({ok.mean():.0%})")
    print(f"  failure modes: { {n: int((names == n).sum()) for n in set(names) if n != 'success'} }, "
          f"failed during the approach {int(r['failed_in_approach'].sum())}, never reached the pre-grasp "
          f"{int(r['never_arrived'].sum())}, approach steps median {np.median(r['approach_steps']):.0f}, "
          f"refused approach steps (episodes > 0) {int((r['refused'] > 0).sum())}")
    print(f"  lookup distance error median {np.median(r['lookup_err_cm']):.2f} cm, max {r['lookup_err_cm'].max():.2f} cm")
    for lo, hi in ((10, 15), (15, 20), (20, 25)):
        m = (r["x_cm"] >= lo) & (r["x_cm"] < hi)
        print(f"  ball {lo}-{hi} cm: {ok[m].sum()}/{m.sum()}", end="")
    print()
    for lo, hi in ((-35, -12), (-12, 12), (12, 35)):
        m = (r["angle_deg"] >= lo) & (r["angle_deg"] < hi)
        print(f"  angle {lo}..{hi} deg: {ok[m].sum()}/{m.sum()}", end="")
    print()
    for lo, hi in ((-1, 1.5), (1.5, 3), (3, 4.6)):
        m = (r["lift_offset_deg"] >= lo) & (r["lift_offset_deg"] < hi)
        print(f"  hidden lift sag {lo}..{hi} deg: {ok[m].sum()}/{m.sum()}", end="")
    print()


def main(paths):
    env = PickupMJX(impl="jax")
    env.steps = POLICY_STEPS + 80          # the episode also covers the approach (~48 steps) and the settle
    lookup = PregraspLookup()
    keys = jax.random.split(jax.random.PRNGKey(SEED), EPISODES)
    for path in paths:
        params = jax.tree.map(jnp.asarray, pickle.load(open(path, "rb"))["params"])
        started = time.time()
        out = jax.device_get(jax.jit(jax.vmap(make_episode(env, lookup, params)))(keys))
        report(f"{path} ({'nominal' if NOMINAL else 'randomized'}, coarse cup, {time.time() - started:.0f} s)",
               {k: np.asarray(v) for k, v in out.items()})


if __name__ == "__main__":
    main(sys.argv[1:] or POLICIES)
