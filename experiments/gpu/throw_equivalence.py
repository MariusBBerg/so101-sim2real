"""GPU port stage B1: is the MJX throw env (sim/throw_env_mjx.py) the CPU throw env (sim/throw_env.py
v3, seat "cup", coarse cup)? Pre-registered in LAB_NOTES ("GPU port stage B1").

Every episode is a CPU reset(seed) draw (seat, target, jaw/joint friction, bounce, acceleration)
that the MJX env receives exactly, plus an action sequence replayed open loop. Episode sets:
  witness:  Astra's audit witnesses (experiments/throw/audit_env.py WITNESSES) through the public
            step path: the audit's nominal draw and 4 randomized draws each.
  random:   the first N_RANDOM two-phase controllers of experiments/gpu/throw_search.py
            (notes/gpu_throw_episodes.json), whatever their outcome.
  throw:    every other search controller that made a real throw (outcome "landed").
  safety:   for each rule, the first SAFETY_PER_RULE other search controllers that triggered it.
Chain of plants: CPU PGS (the reference) -> CPU Newton (solver effect alone) -> MJX-JAX -> Warp.
Yardstick (yardstick()): how much the randomization moves the same controller in the CPU env.
Geometry (geometry()): the MJX env's ball contacts and mount distance vs the CPU's, per tick.

Run (Mac):   .venv/bin/python -m experiments.gpu.throw_equivalence yardstick   (before the rule)
             .venv/bin/python -m experiments.gpu.throw_equivalence reference   (CPU PGS + Newton)
             .venv/bin/python -m experiments.gpu.throw_equivalence geometry
             .venv/bin/python -m experiments.gpu.throw_equivalence jax         (MJX-JAX float64)
             modal run experiments/gpu/modal_throw.py::equivalence             (Warp float32)
             .venv/bin/python -m experiments.gpu.throw_equivalence score
Files: outputs/gpu_throw_*.pkl / .json
"""

import dataclasses
import json
import multiprocessing as mp
import pickle
import sys
import warnings

import mujoco
import numpy as np

import config
from experiments.gpu.throw_search import OUT as SEARCH_FILE
from experiments.gpu.throw_search import actions as controller_actions
from experiments.gpu.throw_search import controller

warnings.filterwarnings("ignore", message=".*coplanar face.*")
OUTPUTS = config.ROOT / "outputs"
REFERENCE = OUTPUTS / "gpu_throw_reference.pkl"
N_RANDOM = 200
N_STEPS = 36 + 25                  # control + flight steps (env v4: CONTROL_STEPS + FLIGHT_STEPS)
WITNESS_SEEDS = (50_000,) + tuple(range(950_000, 950_004))   # audit's nominal seed + 4 randomized
SAFETY_RULES = ("clearance", "tray_clearance", "near_mount", "recaught", "hit_tray", "backward",
                "touched_arm", "drop", "no_landing")
SAFETY_PER_RULE = 5
LANDED_CLASS = ("landed", "drop", "backward")   # outcomes with a landing point
WORKERS = 11


# ---------------------------------------------------------------------------------------------
# CPU side

def cpu_env():
    from sim.throw_env import ThrowEnv
    return ThrowEnv(seat="cup", randomize=True, cup_collision="coarse")


def draw_of(env):
    """The randomization ThrowEnv.reset drew (cup mode), read back from the env."""
    from sim.servo_model_v2 import FITTED
    m = env.model
    seat = [i for i, r in enumerate(env.rests) if r is env.rest][0]
    g = env.gripper_geoms[0]
    return {"seat": seat, "target_x": float(env.target[0]),
            "jaw_friction": float(m.geom_friction[g, 0] / env.base_friction[g]),
            "joint_friction": env.servos.friction_scale.copy(),
            "bounce": bool(m.geom_solref[env.sim.ball_geom, 1] != env.base_solref[env.sim.ball_geom, 1]),
            "acceleration": float(env.servos.params.acceleration / FITTED.acceleration),
            "noise": None if env.noise_draw is None else {k: np.copy(v) for k, v in env.noise_draw.items()}}


def apply_draw(env, draw):
    """Overwrite the reset's randomization with `draw` (as ThrowEnv.reset applies it)."""
    from sim.servo_model_v2 import FITTED
    from sim.servo_v2 import ArmServos
    from sim.throw_model import counts_to_angles
    from sim.throw_sim import BOUNCE_DAMPRATIO
    m = env.model
    mujoco.mj_copyData(env.data, m, env.seated[draw["seat"]])
    env.rest = env.rests[draw["seat"]]
    env.target = np.array([draw["target_x"], 0.0])
    m.geom_friction[:, 0] = env.base_friction
    m.geom_friction[env.gripper_geoms, 0] *= draw["jaw_friction"]
    m.geom_solref[:] = env.base_solref
    if draw["bounce"]:
        m.geom_solref[env.gripper_geoms + [env.sim.ball_geom], 1] = BOUNCE_DAMPRATIO
    params = dataclasses.replace(FITTED, acceleration=FITTED.acceleration * draw["acceleration"])
    env.servos = ArmServos(m, range(6), 32, params)
    env.servos.friction_scale[:] = draw["joint_friction"]
    env.servos.reset(counts_to_angles({**env.start, 6: env.gripper_count}, calibrated=True))
    if draw.get("noise") is not None:   # env v5
        env.noise_draw = draw["noise"]


def cpu_episode(env, seed, acts, solver="pgs", draw=None):
    """One CPU episode: reset(seed) (or an explicit draw), then the actions until it ends.
    Returns the record the comparison needs."""
    env.reset(seed=seed)
    if draw is not None:
        apply_draw(env, draw)
    if solver == "newton":
        env.model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    record = {"seed": seed, "draw": draw_of(env), "solver": solver}
    ticks = [0]
    original = env.sim._step

    def counted(servos, goal, *extra):   # extra: env v5's ball force
        ticks[0] += 1
        original(servos, goal, *extra)
    env.sim._step = counted
    qpos, rewards, ball_in_gripper = [], [], []
    try:
        for k, a in enumerate(acts):
            _, reward, terminated, truncated, info = env.step(a)
            qpos.append(env.data.qpos.copy())
            rewards.append(reward)
            ball_in_gripper.append(env._ball_in_gripper())
            if terminated or truncated:
                break
    finally:
        env.sim._step = original
    record.update(actions=np.asarray(acts[:k + 1]), all_actions=np.asarray(acts), qpos=np.array(qpos), rewards=np.array(rewards),
                  ball_in_gripper=np.array(ball_in_gripper), steps=k + 1, ended=bool(terminated),
                  outcome=info["outcome"], outcome_tick=ticks[0] - 1,
                  left_seat=None if env.left_seat is None else [x.copy() for x in env.left_seat],
                  released=env.released)
    for key in ("landing", "distance", "release_angle_deg", "flight_m", "release_velocity"):
        if key in info:
            record[key] = np.asarray(info[key], float)
    return record


def witness_actions(env, name, seed, draw=None):
    """audit_env.replay's closed-loop waypoint actions (they depend only on the goal counts)."""
    from experiments.throw.audit_env import WITNESSES
    from sim.throw_env import MAX_DELTA_COUNTS
    ticks, first, last = WITNESSES[name]
    env.reset(seed=seed)
    if draw is not None:
        apply_draw(env, draw)
    acts = []
    goal = env.goal_counts.copy()
    for k in range(env.steps):          # after the control phase the actions are ignored
        target = first if k < ticks else last
        delta = np.clip((np.asarray(target, float) - goal) / MAX_DELTA_COUNTS, -1, 1)
        acts.append(np.r_[delta, 0.0])
        goal = np.clip(goal + delta * MAX_DELTA_COUNTS, env.low, env.high)
    return np.array(acts + [np.zeros(4)] * (N_STEPS - env.steps))


def nominal_draw():
    return {"seat": 0, "target_x": 0.3, "jaw_friction": 1.0, "joint_friction": np.ones(6),
            "bounce": False, "acceleration": 1.0}


def episode_list(env):
    """(set, name, seed, draw override or None, actions) of every comparison episode."""
    from experiments.throw.audit_env import WITNESSES
    search = json.loads(SEARCH_FILE.read_text())
    first, last = search["search_seeds"]
    outcome_of = {seed: name for name, seeds in search["seeds_by_outcome"].items() for seed in seeds}
    out = []
    for name in WITNESSES:
        for seed in WITNESS_SEEDS:
            draw = nominal_draw() if seed == 50_000 else None   # 50000: the audit's nominal replay
            out.append(("witness", name, seed, draw, witness_actions(env, name, seed, draw)))

    def search_episode(label, seed):
        a, b, switch = controller(seed, env.steps)
        out.append((label, outcome_of[seed], seed, None, controller_actions(a, b, switch, N_STEPS)))

    for seed in range(first, first + N_RANDOM):
        search_episode("random", seed)
    for seed in search["seeds_by_outcome"].get("landed", []):
        if seed >= first + N_RANDOM:
            search_episode("throw", seed)
    for rule in SAFETY_RULES:
        later = [s for s in search["seeds_by_outcome"].get(rule, []) if s >= first + N_RANDOM]
        for seed in later[:SAFETY_PER_RULE]:
            search_episode("safety", seed)
    return out


def _reference_part(items):
    env = cpu_env()
    rows = []
    for label, name, seed, draw, acts in items:
        pgs = cpu_episode(env, seed, acts, "pgs", draw)
        newton = cpu_episode(env, seed, acts, "newton", draw)
        rows.append({"set": label, "name": name, "seed": seed, "pgs": pgs, "newton": newton})
    return rows


def reference():
    """CPU PGS and CPU Newton records of every episode."""
    episodes = episode_list(cpu_env())
    parts = [episodes[i::WORKERS] for i in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        rows = [r for part in pool.map(_reference_part, parts) for r in part]
    order = {(e[0], e[1], e[2]): i for i, e in enumerate(episodes)}
    rows.sort(key=lambda r: order[(r["set"], r["name"], r["seed"])])
    OUTPUTS.mkdir(exist_ok=True)
    REFERENCE.write_bytes(pickle.dumps(rows))
    counts = {}
    for r in rows:
        counts.setdefault(r["set"], {}).setdefault(r["pgs"]["outcome"], 0)
        counts[r["set"]][r["pgs"]["outcome"]] += 1
    print(json.dumps(counts, indent=1))
    print(f"Wrote {REFERENCE} ({len(rows)} episodes)")


# ---------------------------------------------------------------------------------------------
# Yardstick: the randomization's own effect on the same controller (CPU PGS)

# Each variant replaces fields of the episode's own draw: low/high end of each randomized range.
VARIANTS = {
    "jaw_0.6": {"jaw_friction": 0.6}, "jaw_1.5": {"jaw_friction": 1.5},
    "bounce_off": {"bounce": False}, "bounce_on": {"bounce": True},
    "joint_0.6": {"joint_friction": np.full(6, 0.6)}, "joint_1.4": {"joint_friction": np.full(6, 1.4)},
    "accel_0.95": {"acceleration": 0.95}, "accel_1.05": {"acceleration": 1.05},
    "seat_0": {"seat": 0}, "seat_last": {"seat": -1},
    "jaw_x1.02": {"jaw_scale": 1.02},   # a small perturbation: how chaotic is the episode?
}
PAIRS = [("jaw_0.6", "jaw_1.5"), ("bounce_off", "bounce_on"), ("joint_0.6", "joint_1.4"),
         ("accel_0.95", "accel_1.05"), ("seat_0", "seat_last"), ("base", "jaw_x1.02")]


def _yardstick_part(items):
    env = cpu_env()
    rows = []
    for label, name, seed, draw, acts in items:
        env.reset(seed=seed)
        base = draw if draw is not None else draw_of(env)
        runs = {"base": cpu_episode(env, seed, acts, "pgs", base)}
        for variant, change in VARIANTS.items():
            d = dict(base, **{k: v for k, v in change.items() if k != "jaw_scale"})
            if "jaw_scale" in change:
                d["jaw_friction"] = base["jaw_friction"] * change["jaw_scale"]
            if d["seat"] == -1:
                d["seat"] = len(env.seated) - 1
            runs[variant] = cpu_episode(env, seed, acts, "pgs", d)
        rows.append({"set": label, "name": name, "seed": seed,
                     "runs": {k: summary(r) for k, r in runs.items()}})
    return rows


def summary(record):
    """The per-episode numbers that the comparisons use."""
    out = {"outcome": record["outcome"], "steps": record["steps"], "outcome_tick": record["outcome_tick"],
           "qpos": record["qpos"], "rewards": record["rewards"]}
    for key in ("landing", "release_angle_deg", "flight_m", "release_velocity"):
        if key in record:
            out[key] = record[key]
    out["left_pos"] = None if record.get("left_seat") is None else record["left_seat"][0]
    return out


def yardstick():
    """Randomization effects on the throw, safety and the first 100 random episodes (CPU PGS)."""
    episodes = [e for e in episode_list(cpu_env()) if e[0] in ("throw", "safety")]
    episodes += [e for e in episode_list(cpu_env()) if e[0] == "random"][:100]
    parts = [episodes[i::WORKERS] for i in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        rows = [r for part in pool.map(_yardstick_part, parts) for r in part]
    (OUTPUTS / "gpu_throw_yardstick.pkl").write_bytes(pickle.dumps(rows))
    report = {}
    for a, b in PAIRS:
        report[f"{a} vs {b}"] = pair_stats([(r["runs"][a], r["runs"][b], r["set"]) for r in rows])
    (OUTPUTS / "gpu_throw_yardstick.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def pair_stats(pairs):
    """Outcome flips and landing / launch differences between two runs of the same episodes."""
    flips = sum(x["outcome"] != y["outcome"] for x, y, _ in pairs)
    throw_flips = sum((x["outcome"] == "landed") != (y["outcome"] == "landed") for x, y, _ in pairs)
    both = [(x, y) for x, y, _ in pairs if x["outcome"] in LANDED_CLASS and y["outcome"] in LANDED_CLASS]
    throws = [(x, y) for x, y, _ in pairs if x["outcome"] == "landed" and y["outcome"] == "landed"]
    out = {"episodes": len(pairs), "outcome_flips": flips, "throw_verdict_flips": throw_flips,
           "episodes_landed_both": len(both), "real_throws_both": len(throws),
           "throws_in_first": sum(x["outcome"] == "landed" for x, _, _ in pairs)}
    for name, group in (("landed_class", both), ("real_throws", throws)):
        if not group:
            continue
        landing = [1000 * float(np.linalg.norm(x["landing"] - y["landing"])) for x, y in group]
        angle = [abs(float(x["release_angle_deg"] - y["release_angle_deg"])) for x, y in group]
        flight = [1000 * abs(float(x["flight_m"] - y["flight_m"])) for x, y in group]
        out[name] = {"landing_mm_median": float(np.median(landing)), "landing_mm_max": float(np.max(landing)),
                     "angle_deg_median": float(np.median(angle)), "angle_deg_max": float(np.max(angle)),
                     "flight_mm_median": float(np.median(flight)), "flight_mm_max": float(np.max(flight))}
    return out


# ---------------------------------------------------------------------------------------------
# Geometry: MJX's ball contacts and mount distance vs the CPU's, tick by tick on CPU trajectories

def _geometry_part(items):
    env = cpu_env()
    sim = env.sim
    out = []
    for label, name, seed, draw, acts in items:
        env.reset(seed=seed)
        if draw is not None:
            apply_draw(env, draw)
        states, touch, mount = [], [], []
        original = sim._step

        def hooked(servos, goal):
            states.append(env.data.qpos.copy())      # contacts after mj_step are at this pose
            original(servos, goal)
            t = sim._ball_contacts()
            touch.append((bool(t & sim.jaw_bodies), sim.cup_body in t, bool(t & env.not_jaws), 0 in t))
            mount.append(sim.mount_distance())
        sim._step = hooked
        try:
            for a in acts:
                _, _, terminated, truncated, _ = env.step(a)
                if terminated or truncated:
                    break
        finally:
            sim._step = original
        out.append({"set": label, "seed": seed, "qpos": np.array(states), "touch": np.array(touch),
                    "mount": np.array(mount)})
    return out


def geometry(n_random=50):
    """Per tick: CPU contact sets (support / cup / other arm part / table) and
    ThrowSim.mount_distance vs the MJX env's geometric versions at the same pose."""
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    from sim.throw_env_mjx import ThrowMJX, cpu_constants
    jax.config.update("jax_enable_x64", True)
    episodes = [e for e in episode_list(cpu_env()) if e[0] != "random"]
    episodes += [e for e in episode_list(cpu_env()) if e[0] == "random"][:n_random]
    parts = [episodes[i::WORKERS] for i in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        rows = [r for part in pool.map(_geometry_part, parts) for r in part]
    qpos = np.concatenate([r["qpos"] for r in rows])
    touch = np.concatenate([r["touch"] for r in rows])
    mount = np.concatenate([r["mount"] for r in rows])
    env = ThrowMJX("jax", constants=cpu_constants())

    def one(q):
        kin = mjx.kinematics(env.mx, env.data0.replace(qpos=q))
        return env.ball_contacts(kin, kin.xpos[env.ball_body])
    batched = jax.jit(jax.vmap(one))
    got = [[] for _ in range(5)]
    for lo in range(0, len(qpos), 4096):
        for i, x in enumerate(batched(jnp.asarray(qpos[lo:lo + 4096]))):
            got[i].append(np.asarray(x))
    got = [np.concatenate(g) for g in got]
    report = {"ticks": int(len(qpos)), "episodes": len(rows)}
    for i, name in enumerate(("support", "cup", "other_arm", "table")):
        report[name] = {"cpu_ticks": int(touch[:, i].sum()), "mjx_ticks": int(got[i].sum()),
                        "cpu_only": int((touch[:, i] & ~got[i]).sum()),
                        "mjx_only": int((~touch[:, i] & got[i]).sum())}
    near = mount < 0.09                                    # mj_geomDistance is capped at distmax 0.1
    err = (got[4] - mount)[near]
    report["mount"] = {"ticks_within_9cm": int(near.sum()), "max_more_clearance_mm": float(1000 * err.max()),
                       "max_stricter_mm": float(-1000 * err.min()),
                       "share_stricter_by_0.1mm": float(np.mean(err < -1e-4)),
                       "share_stricter_by_1mm": float(np.mean(err < -1e-3))}
    for margin in (0.01, 0.02):
        report["mount"][f"decision_flips_{margin}"] = int(((mount < margin) != (got[4] < margin)).sum())
    (OUTPUTS / "gpu_throw_geometry.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------------------------
# MJX side

def mjx_rollouts(env, rows, chunk=64):
    """Replay every CPU episode's draw and actions in the MJX env (vmapped batches, no obs noise).
    Returns per episode: outcome, steps, outcome_tick, qpos per step, landing, angle, flight, ..."""
    import jax
    import jax.numpy as jnp

    from sim.throw_env_mjx import OUTCOMES, Episode

    n_steps = N_STEPS
    out = []
    step = jax.jit(jax.vmap(env.step_with_noise))
    reset = jax.jit(jax.vmap(env.reset_from))
    # Batches of similar CPU length: a batch runs until its longest episode ends.
    order = sorted(range(len(rows)), key=lambda i: rows[i].get("steps", n_steps))
    sorted_rows = [rows[i] for i in order]
    for lo in range(0, len(rows), chunk):
        part = sorted_rows[lo:lo + chunk]
        draws = [r["draw"] for r in part]
        batch = Episode(seat=jnp.array([d["seat"] for d in draws]),
                        target_x=jnp.array([d["target_x"] for d in draws]),
                        jaw_friction=jnp.array([d["jaw_friction"] for d in draws]),
                        joint_friction=jnp.array(np.array([d["joint_friction"] for d in draws])),
                        bounce=jnp.array([d["bounce"] for d in draws]),
                        **({} if draws[0].get("noise") is None else   # env v5 ball noise
                           {"ball_bias": jnp.array([d["noise"]["bias"] for d in draws]),
                            "ball_pushes": jnp.array(np.array([d["noise"]["pushes"] for d in draws]))}),
                        acceleration=jnp.array([d["acceleration"] for d in draws]))
        acts = np.zeros((n_steps, len(part), 4))
        for i, r in enumerate(part):
            acts[:, i] = r["all_actions"][:n_steps]
        state, _ = reset(batch, jnp.zeros((len(part), 6)))
        done = np.zeros(len(part), bool)
        rec = [{"qpos": [], "ball_in_gripper": [], "rewards": []} for _ in part]
        for k in range(n_steps):
            state, _, reward, terminated, _, info = step(state, jnp.asarray(acts[k]), jnp.zeros((len(part), 6)))
            qpos = np.asarray(state.data.qpos)
            big = np.asarray(jax.vmap(env.ball_in_gripper)(state.data))
            info = {key: np.asarray(v) for key, v in info.items()}
            terminated, reward = np.asarray(terminated), np.asarray(reward)
            for i in range(len(part)):
                if done[i]:
                    continue
                rec[i]["qpos"].append(qpos[i])
                rec[i]["ball_in_gripper"].append(big[i])
                rec[i]["rewards"].append(float(reward[i]))
                if terminated[i]:
                    done[i] = True
                    rec[i].update(steps=k + 1, outcome=OUTCOMES[int(info["outcome"][i])],
                                  outcome_tick=int(info["outcome_tick"][i]),
                                  left_pos=(np.asarray(state.book.left_pos[i])
                                            if bool(state.book.left_seat[i]) else None),
                                  left_vel=np.asarray(state.book.left_vel[i]),
                                  min_mount_m=float(info["min_mount_m"][i]),
                                  **{key: info[key][i] for key in ("landing", "distance", "release_angle_deg",
                                                                    "flight_m", "release_velocity")})
            if done.all():
                break
        for i, r in enumerate(rec):
            r["qpos"], r["ball_in_gripper"] = np.array(r["qpos"]), np.array(r["ball_in_gripper"])
            r.setdefault("outcome", "not_ended")
            r.setdefault("steps", n_steps)
        out.extend(rec)
        print(f"MJX {lo + len(part)}/{len(rows)}", flush=True)
    restored = [None] * len(rows)
    for i, r in zip(order, out):
        restored[i] = r
    return restored


def run_mjx(impl="jax", x64=True):
    import jax
    jax.config.update("jax_enable_x64", x64)
    from sim.throw_env_mjx import ThrowMJX, cpu_constants
    rows = pickle.loads(REFERENCE.read_bytes())
    env = ThrowMJX(impl, constants=cpu_constants())
    result = mjx_rollouts(env, [r["pgs"] for r in rows])
    path = OUTPUTS / f"gpu_throw_{impl}_{'float64' if x64 else 'float32'}.pkl"
    path.write_bytes(pickle.dumps(result))
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------------------------
# Scoring

COUNT = 2 * np.pi / 4096


def compare(ref, other):
    """Differences of one episode: ref = CPU PGS record, other = CPU Newton / MJX record."""
    n = min(ref["steps"], other["steps"]) - 1          # the last step runs past the outcome in MJX
    row = {"outcome": ref["outcome"], "other_outcome": other["outcome"],
           "same_outcome": ref["outcome"] == other["outcome"],
           "same_throw_verdict": (ref["outcome"] == "landed") == (other["outcome"] == "landed"),
           "step_diff": int(other["steps"] - ref["steps"]),
           "tick_diff": int(other["outcome_tick"] - ref["outcome_tick"]),
           "episode_reward_diff": float(np.sum(other["rewards"]) - np.sum(ref["rewards"])),
           "terminal_reward_diff": float(other["rewards"][-1] - ref["rewards"][-1]),
           "max_dq_counts": float(np.abs(other["qpos"][:n, :6] - ref["qpos"][:n, :6]).max() / COUNT) if n > 0 else 0.0,
           "max_dball_mm": float(1000 * np.linalg.norm(other["qpos"][:n, 6:9] - ref["qpos"][:n, 6:9], axis=1).max())
           if n > 0 else 0.0}
    if ref["outcome"] in LANDED_CLASS and other["outcome"] in LANDED_CLASS:
        row["landing_mm"] = float(1000 * np.linalg.norm(other["landing"] - ref["landing"]))
        row["angle_deg"] = float(other["release_angle_deg"] - ref["release_angle_deg"])
        row["flight_mm"] = float(1000 * (other["flight_m"] - ref["flight_m"]))
        row["launch_speed_mps"] = float(np.linalg.norm(other["release_velocity"]) - np.linalg.norm(ref["release_velocity"]))
        row["cpu_angle_deg"], row["cpu_flight_m"] = float(ref["release_angle_deg"]), float(ref["flight_m"])
    ref_left = ref["left_seat"][0] if ref.get("left_seat") is not None else ref.get("left_pos")
    if ref_left is not None and other.get("left_pos") is not None:
        row["left_seat_mm"] = float(1000 * np.linalg.norm(other["left_pos"] - ref_left))
    return row


def score():
    rows = pickle.loads(REFERENCE.read_bytes())
    others = {"newton": [summary(r["newton"]) for r in rows]}
    for name in ("jax_float64", "jax_float32", "warp_float32"):
        path = OUTPUTS / f"gpu_throw_{name}.pkl"
        if path.exists():
            others[name] = pickle.loads(path.read_bytes())
    result = {}
    for name, records in others.items():
        per = [dict(compare(r["pgs"], o), set=r["set"], name=r["name"], seed=r["seed"])
               for r, o in zip(rows, records)]
        result[name] = {"summary": summarize(per), "episodes": per}
        print(name, json.dumps(result[name]["summary"], indent=1))
    if "jax_float64" in others:   # where along PGS -> Newton -> MJX-JAX (-> Warp) does it change?
        chain = []
        for i, r in enumerate(rows):
            outcomes = [r["pgs"]["outcome"], r["newton"]["outcome"], others["jax_float64"][i]["outcome"]]
            if "warp_float32" in others:
                outcomes.append(others["warp_float32"][i]["outcome"])
            if len(set(outcomes)) > 1:
                chain.append({"set": r["set"], "seed": r["seed"], "name": r["name"], "pgs_newton_jax_warp": outcomes})
        result["chain_disagreements"] = chain
        print("chain disagreements", json.dumps(chain, indent=0))
    (OUTPUTS / "gpu_throw_equivalence.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"Wrote {OUTPUTS / 'gpu_throw_equivalence.json'}")


def summarize(per):
    out = {}
    for group in ("all", "witness", "random", "throw", "safety"):
        g = [p for p in per if group == "all" or p["set"] == group]
        if not g:
            continue
        s = {"episodes": len(g), "same_outcome": sum(p["same_outcome"] for p in g),
             "same_throw_verdict": sum(p["same_throw_verdict"] for p in g),
             "cpu_throws": sum(p["outcome"] == "landed" for p in g),
             "other_throws": sum(p["other_outcome"] == "landed" for p in g),
             "same_tick_when_same_outcome": sum(p["same_outcome"] and p["tick_diff"] == 0 for p in g),
             "max_dq_counts_median": float(np.median([p["max_dq_counts"] for p in g])),
             "max_dball_mm_median": float(np.median([p["max_dball_mm"] for p in g]))}
        for key in ("landing_mm", "angle_deg", "flight_mm", "left_seat_mm"):
            values = np.abs([p[key] for p in g if key in p])
            if len(values):
                s[key] = {"n": len(values), "median": float(np.median(values)), "max": float(values.max())}
        same = [p for p in g if p["same_outcome"]]
        if same:
            t = np.abs([p["terminal_reward_diff"] for p in same])
            s["terminal_reward_same_outcome"] = {"n": len(same), "median": float(np.median(t)), "max": float(t.max())}
        e = np.abs([p["episode_reward_diff"] for p in g])
        s["episode_reward_abs_diff"] = {"median": float(np.median(e)), "mean": float(e.mean()), "max": float(e.max())}
        thr = [p for p in g if p["outcome"] == "landed" and p["other_outcome"] == "landed"]
        if thr:
            s["real_throws_landing_mm"] = {"n": len(thr), "median": float(np.median([p["landing_mm"] for p in thr])),
                                           "max": float(np.max([p["landing_mm"] for p in thr]))}
        out[group] = s
    return out


def identical(before, after):
    """Stage B1b: the faster env vs the B1 env on the same episodes (two MJX result files).
    Reports outcome / outcome-tick / step mismatches and the max differences of landing, launch
    (left-seat position and velocity), release velocity and the per-step qpos."""
    a = pickle.loads((OUTPUTS / before).read_bytes())
    b = pickle.loads((OUTPUTS / after).read_bytes())
    out = {"episodes": len(a), "outcome_mismatch": 0, "tick_mismatch": 0, "steps_mismatch": 0,
           "max_landing_m": 0.0, "max_left_pos_m": 0.0, "max_release_velocity_mps": 0.0, "max_qpos": 0.0,
           "max_angle_deg": 0.0}
    for x, y in zip(a, b):
        out["outcome_mismatch"] += x["outcome"] != y["outcome"]
        out["tick_mismatch"] += x["outcome_tick"] != y["outcome_tick"]
        out["steps_mismatch"] += x["steps"] != y["steps"]
        if x["outcome"] != y["outcome"] or x["steps"] != y["steps"]:
            continue
        out["max_landing_m"] = max(out["max_landing_m"], float(np.abs(x["landing"] - y["landing"]).max()))
        out["max_release_velocity_mps"] = max(out["max_release_velocity_mps"],
                                              float(np.abs(x["release_velocity"] - y["release_velocity"]).max()))
        out["max_angle_deg"] = max(out["max_angle_deg"], float(abs(x["release_angle_deg"] - y["release_angle_deg"])))
        if x["left_pos"] is not None and y["left_pos"] is not None:
            out["max_left_pos_m"] = max(out["max_left_pos_m"], float(np.abs(x["left_pos"] - y["left_pos"]).max()))
        out["max_qpos"] = max(out["max_qpos"], float(np.abs(x["qpos"] - y["qpos"]).max()))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "identical":
        identical(sys.argv[2], sys.argv[3])
        sys.exit()
    {"reference": reference, "yardstick": yardstick, "geometry": geometry, "score": score,
     "jax": lambda: run_mjx("jax", True), "jax32": lambda: run_mjx("jax", False)}[sys.argv[1]]()
