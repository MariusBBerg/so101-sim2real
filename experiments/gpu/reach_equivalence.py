"""GPU port stage A: is the MJX reach env (sim/reach_env_mjx.py) the CPU env (sim/reach_env.py)?

Pre-registered in LAB_NOTES ("GPU port stage A"). Three action sets, each episode from a CPU
reset(seed) draw (start, target, friction, P, delay) that the MJX env receives exactly, with the
CPU's observation noise too:
  policy:  the CPU-trained policy (policies/fitted_delta/seed1.zip) acting in the CPU env;
           its actions are then replayed open loop in the MJX env.
  random:  uniform random actions in [-1, 1] every step (harsh, jerky goals).
  safety:  a constant action that drives the gripper toward the table (several speeds), to
           compare safety-stop decisions.
The randomization effect, the yardstick: the same actions in the CPU env with the NOMINAL
parameters (friction x1, P 16, no delay) instead of the episode's draw.

Run:  .venv/bin/python -m experiments.gpu.reach_equivalence            (impl="jax", float64)
      GPU_EQ_X64=0 .venv/bin/python -m experiments.gpu.reach_equivalence (float32, as training)
Output: outputs/gpu_equivalence_<impl>_<precision>.json
"""

import json
import os

import mujoco
import numpy as np

import config
from sim.clearance import clearance_for
from sim.reach_env import COUNTS_TO_RAD, ReachEnv, lowest_point

N_POLICY = 20
N_RANDOM = 20
SAFETY_ACTIONS = [np.array(a) for a in (
    (0.0, 1.0, 0.0, 1.0), (0.0, 0.5, 0.0, 0.5), (0.0, 0.25, 0.25, 0.25), (0.0, 1.0, 1.0, 1.0),
    (0.5, 0.5, 0.0, 1.0), (-0.5, 0.3, 0.3, 0.6), (0.0, 0.0, 0.0, 1.0), (0.0, 0.15, 0.1, 0.3),
    (0.0, 0.6, -0.3, 0.8), (0.3, 0.2, 0.2, 0.2))]
# Added after the pre-registration (LAB_NOTES): fold the arm into the shoulder (self-contact).
CONTACT_ACTIONS = [np.array(a) for a in (
    (0.0, -1.0, 0.0, 1.0), (0.0, -0.5, 0.0, 0.5), (0.3, -1.0, 0.0, 1.0), (0.0, -1.0, 0.0, 0.5),
    (-0.3, -0.6, 0.1, 1.0), (-0.2, -0.8, 0.05, 0.8))]
# CPU reset seeds, disjoint from training (0..) and eval (100_000+). "dev" was used while
# building the env (it found the self-contact, LAB_NOTES); "heldout" was run once after that.
SEED_SETS = {"dev": 700_000, "heldout": 800_000}
BORDER_M = 0.0005     # pre-registered: decisions this close to a threshold count as borderline


class ContactCensus:
    """Counts CPU contacts per physics tick (wraps mujoco.mj_step while active)."""

    def __init__(self, mjx_pairs):
        self.mjx_pairs = mjx_pairs
        self.ticks_with_contact = 0
        self.outside_mjx = 0
        self.max_ncon = 0

    def __enter__(self):
        self.original = mujoco.mj_step

        def step(model, data):
            self.original(model, data)
            if data.ncon:
                self.ticks_with_contact += 1
                self.max_ncon = max(self.max_ncon, data.ncon)
            for i in range(data.ncon):
                pair = tuple(sorted((int(data.contact[i].geom1), int(data.contact[i].geom2))))
                if pair not in self.mjx_pairs:
                    self.outside_mjx += 1
        mujoco.mj_step = step
        return self

    def __exit__(self, *exc):
        mujoco.mj_step = self.original


def cpu_episode(env, seed, actions_fn):
    """Run one CPU episode. actions_fn(obs, k) -> action. Records everything MJX needs."""
    obs, _ = env.reset(seed=seed)
    draw = {"start": env.goal_history[0].copy(), "target": env.target.copy(),
            "friction_scale": env.servos.friction_scale.copy(), "p_gain": env.servos.p_gain.copy(),
            "delay_ticks": env.delay_ticks}
    steps = env.steps_per_episode
    rec = {"actions": np.zeros((steps, 4)), "noise": np.zeros((steps, 4)), "qpos": np.full((steps, 6), np.nan),
           "tip": np.full((steps, 3), np.nan), "distance": np.full(steps, np.nan),
           "reward": np.full(steps, np.nan), "lowest": np.full(steps, np.nan)}
    rec["noise0"] = obs[:4] - env.data.qpos[:4]
    stop_step, success = -1, None
    for k in range(steps):
        action = np.clip(actions_fn(obs, k), -1, 1)
        obs, reward, terminated, truncated, info = env.step(action)
        rec["actions"][k] = action
        rec["noise"][k] = obs[:4].astype(float) - env.data.qpos[:4]
        rec["qpos"][k] = env.data.qpos
        rec["tip"][k] = env._tip()
        rec["distance"][k] = info["distance"]
        rec["reward"][k] = reward
        rec["lowest"][k] = min(clearance_for(env.model).lowest(env.data),
                               lowest_point(env.model, env.scratch, env.goal))
        if terminated or truncated:
            stop_step = k if terminated else -1
            success = bool(info["is_success"])
            break
    rec["stop_step"], rec["success"], rec["steps_run"] = stop_step, success, k + 1
    return draw, rec


def nominal_episode(draw, actions, steps_run):
    """The same actions in the CPU env with nominal servo parameters: the randomization yardstick."""
    env = ReachEnv(actuator="fitted", randomize=False, action="delta")
    env.reset(seed=0, options={"start": draw["start"], "target": draw["target"]})
    tips, qpos = [], []
    for k in range(steps_run):
        env.step(actions[k])
        tips.append(env._tip())
        qpos.append(env.data.qpos.copy())
    return np.array(tips), np.array(qpos)


def random_actions(seed):
    """Uniform random actions; odd seeds add a constant drift, which folds the arm (contacts)."""
    rng = np.random.default_rng(seed)
    drift = rng.uniform(-1, 1, 4) if seed % 2 else np.zeros(4)
    return lambda obs, k: np.clip(rng.uniform(-1, 1, 4) + drift, -1, 1)


def cpu_reference(seed_base, n_policy=N_POLICY, n_random=N_RANDOM, safety=SAFETY_ACTIONS,
                  contact=CONTACT_ACTIONS):
    """All CPU episodes: list of (set name, draw, record, nominal tips, nominal qpos), plus the
    contact census."""
    from mujoco.mjx._src.collision_driver import geom_pairs
    from stable_baselines3 import PPO

    from sim.reach_env_mjx import build_plant
    mjx_pairs = {tuple(sorted((int(a), int(b)))) for a, b, _ in geom_pairs(build_plant())}
    env = ReachEnv(**config.REACH_VARIANTS["fitted_delta"])
    policy = PPO.load(config.POLICY_DIR / "fitted_delta" / "seed1.zip", device="cpu")
    episodes = []
    with ContactCensus(mjx_pairs) as census:
        for i in range(n_policy):
            draw, rec = cpu_episode(env, seed_base + i, lambda obs, k: policy.predict(obs, deterministic=True)[0])
            episodes.append(("policy", draw, rec))
        for i in range(n_random):
            draw, rec = cpu_episode(env, seed_base + 1000 + i, random_actions(seed_base + 1000 + i))
            episodes.append(("random", draw, rec))
        for i, a in enumerate(safety):
            draw, rec = cpu_episode(env, seed_base + 2000 + i, lambda obs, k: a)
            episodes.append(("safety", draw, rec))
        for i, a in enumerate(contact):
            draw, rec = cpu_episode(env, seed_base + 3000 + i, lambda obs, k: a)
            episodes.append(("contact", draw, rec))
    census = {"ticks_with_contact": census.ticks_with_contact, "contacts_outside_mjx_pairs": census.outside_mjx,
              "max_simultaneous_contacts": census.max_ncon}
    out = []
    for name, draw, rec in episodes:
        tips, qpos = nominal_episode(draw, rec["actions"], rec["steps_run"])
        out.append((name, draw, rec, tips, qpos))
    return out, census


def mjx_rollouts(env, episodes):
    """Replay every CPU episode's draw, noise and actions in the MJX env (one vmapped batch)."""
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    from sim.reach_env_mjx import Episode

    draws = [d for _, d, *_ in episodes]
    recs = [r for _, _, r, *_ in episodes]
    batch = Episode(*(jnp.asarray(np.array([d[f] for d in draws])) for f in Episode._fields))
    batch = batch._replace(delay_ticks=batch.delay_ticks.astype(jnp.int32))
    actions = jnp.asarray(np.stack([r["actions"] for r in recs], axis=1))   # (steps, n, 4)
    noise = jnp.asarray(np.stack([r["noise"] for r in recs], axis=1))
    noise0 = jnp.asarray(np.array([r["noise0"] for r in recs]))

    def rollout(batch, noise0, actions, noise):
        state, obs0 = jax.vmap(env.reset_from_noise)(batch, noise0)

        def body(state, xs):
            a, n = xs
            state, obs, reward, terminated, truncated, info = jax.vmap(env.step_with_noise)(state, a, n)
            low = jnp.minimum(info["lowest_actual"], info["lowest_goal"])
            tip = jax.vmap(lambda d: mjx.kinematics(env.mx, d).site_xpos[env.site])(state.data)  # as CPU _tip()
            return state, (state.data.qpos, tip, info["distance"], reward,
                           terminated, info["is_success"], low, obs)

        _, out = jax.lax.scan(body, state, (actions, noise))
        return obs0, out

    obs0, out = jax.jit(rollout)(batch, noise0, actions, noise)
    names = ("qpos", "tip", "distance", "reward", "terminated", "is_success", "lowest", "obs")
    return {k: np.asarray(v) for k, v in zip(names, out)}


def compare(episodes, mjx):
    """Per-episode differences and the pre-registered checks."""
    rows = []
    for i, (name, draw, rec, nom_tips, nom_qpos) in enumerate(episodes):
        n = rec["steps_run"]
        dq = np.abs(mjx["qpos"][:n, i, :4] - rec["qpos"][:n, :4]).max() / COUNTS_TO_RAD
        dq6 = np.abs(mjx["qpos"][:n, i] - rec["qpos"][:n]).max() / COUNTS_TO_RAD
        dtip = np.linalg.norm(mjx["tip"][:n, i] - rec["tip"][:n], axis=1).max()
        rand_q = np.abs(nom_qpos[:, :4] - rec["qpos"][:n, :4]).max() / COUNTS_TO_RAD
        rand_tip = np.linalg.norm(nom_tips - rec["tip"][:n], axis=1).max()
        term = mjx["terminated"][:, i]
        mjx_stop = int(np.argmax(term)) if term.any() else -1
        cpu_stop = rec["stop_step"]
        # Borderline: the CPU's clearance at the deciding step(s) within BORDER_M of the threshold.
        lowest = rec["lowest"][:n]
        border_stop = bool(np.any(np.abs(lowest - config.MIN_CLEARANCE_M) < BORDER_M))
        mjx_success = bool(mjx["is_success"][n - 1, i]) if cpu_stop < 0 and mjx_stop < 0 else False
        window = rec["distance"][env_success_from() - 1:n]
        border_success = bool(window.size and abs(window.max() - config.REACH_SUCCESS_M) < BORDER_M)
        rows.append({"set": name, "seed_index": i, "steps": n, "max_dq_counts": float(dq),
                     "max_dq6_counts": float(dq6), "max_dtip_mm": float(dtip * 1000),
                     "rand_dq_counts": float(rand_q), "rand_dtip_mm": float(rand_tip * 1000),
                     "max_dreward": float(np.abs(mjx["reward"][:n, i] - rec["reward"][:n]).max()),
                     "cpu_stop": cpu_stop, "mjx_stop": mjx_stop, "stop_borderline": border_stop,
                     "cpu_success": rec["success"], "mjx_success": mjx_success,
                     "success_borderline": border_success})
    return rows


def env_success_from():
    return round(config.REACH_SUCCESS_FROM_S * config.REACH_CONTROL_HZ)


def verdict(rows):
    """Pre-registered checks (LAB_NOTES, GPU port stage A)."""
    traj = [r for r in rows if r["set"] in ("policy", "random")]
    median_rand_tip = float(np.median([r["rand_dtip_mm"] for r in traj]))
    median_rand_q = float(np.median([r["rand_dq_counts"] for r in traj]))
    max_tip = max(r["max_dtip_mm"] for r in traj)
    max_q = max(r["max_dq_counts"] for r in traj)
    stop_mismatch = [r for r in rows if r["cpu_stop"] != r["mjx_stop"] and not r["stop_borderline"]]
    success_mismatch = [r for r in rows if r["cpu_stop"] < 0 and r["mjx_stop"] < 0
                        and r["cpu_success"] != r["mjx_success"] and not r["success_borderline"]]
    checks = {
        "tip_bound_mm": min(2.0, 0.5 * median_rand_tip), "max_dtip_mm": max_tip,
        "joint_bound_counts": 0.5 * median_rand_q, "max_dq_counts": max_q,
        "median_rand_dtip_mm": median_rand_tip, "median_rand_dq_counts": median_rand_q,
        "stops_cpu": sum(r["cpu_stop"] >= 0 for r in rows),
        "stop_mismatches": len(stop_mismatch),
        "stop_borderline": sum(r["stop_borderline"] for r in rows),
        "success_mismatches": len(success_mismatch),
    }
    contact = [r for r in rows if r["set"] == "contact"]
    if contact:   # added after the pre-registration: reported against the same bounds
        checks["contact_max_dtip_mm"] = max(r["max_dtip_mm"] for r in contact)
        checks["contact_max_dq_counts"] = max(r["max_dq_counts"] for r in contact)
        checks["contact_within_bounds"] = (checks["contact_max_dtip_mm"] <= checks["tip_bound_mm"]
                                           and checks["contact_max_dq_counts"] <= checks["joint_bound_counts"])
    checks["pass_tip"] = max_tip <= checks["tip_bound_mm"]
    checks["pass_joints"] = max_q <= checks["joint_bound_counts"]
    checks["pass_safety"] = not stop_mismatch
    checks["pass_success"] = not success_mismatch
    checks["pass"] = all(checks[k] for k in ("pass_tip", "pass_joints", "pass_safety", "pass_success"))
    return checks


def run(seed_base, impl="jax"):
    """CPU reference + MJX replay + checks for one seed set."""
    from sim.reach_env_mjx import ReachMJX
    episodes, census = cpu_reference(seed_base)
    mjx = mjx_rollouts(ReachMJX(impl), episodes)
    rows = compare(episodes, mjx)
    checks = verdict(rows)
    checks.update(census)
    return checks, rows


def main():
    x64 = os.environ.get("GPU_EQ_X64", "1") == "1"
    import jax
    jax.config.update("jax_enable_x64", x64)
    results = {}
    for name, seed_base in SEED_SETS.items():
        checks, rows = run(seed_base)
        results[name] = {"checks": checks, "episodes": rows}
        print(name, json.dumps(checks, indent=2), flush=True)
    out = config.ROOT / "outputs" / f"gpu_equivalence_jax_{'float64' if x64 else 'float32'}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
