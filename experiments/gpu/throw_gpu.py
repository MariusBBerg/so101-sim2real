"""GPU port stage B1: the MJX throw env's speed and Warp's buffer use (sim/throw_env_mjx.py).

benchmark(): env steps/s at given batch sizes, with auto-reset (as PPO would run it) and per-episode
constant random actions (the search's controllers without the switch). Also Warp's buffers:
the highest contact count (all worlds, naconmax) and constraint rows per world (njmax) seen at the
end of each control step, and Warp's overflow flags.
Local (impl="jax", slow):  .venv/bin/python -m experiments.gpu.throw_gpu
Modal (Warp):              modal run experiments/gpu/modal_throw.py::bench
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import config
from sim.throw_env_mjx import OUTCOMES, ThrowMJX


def make_env(impl, n_envs, constants):
    if impl == "warp":
        return ThrowMJX("warp", constants=constants, naconmax=config.GPU_THROW_WARP_CONTACTS_PER_ENV * n_envs,
                        njmax=config.GPU_THROW_WARP_NJMAX,
                        naccdmax=config.GPU_THROW_WARP_CCD_PER_ENV * n_envs)
    return ThrowMJX(impl, constants=constants)


def where_done(done, new, old):
    """experiments/gpu/ppo.py's merge: Warp's shared buffers (no env dimension) keep the old ones."""
    def pick(n, o):
        if n.ndim == 0 or n.shape[0] != done.shape[0]:
            return o
        return jnp.where(done.reshape(done.shape + (1,) * (n.ndim - 1)), n, o)
    return jax.tree.map(pick, new, old)


def warp_buffers(data):
    """(contacts in use, highest constraint rows of a world, overflow flags) or None for MJX-JAX."""
    impl = getattr(data, "_impl", None)
    if impl is None or not hasattr(impl, "nacon"):
        return None
    return (int(np.max(np.asarray(impl.nacon))), int(np.max(np.asarray(impl.nefc))),
            np.asarray(impl.overflow).tolist() if hasattr(impl, "overflow") else None)


def benchmark(impl, batch_sizes, constants, seconds=30):
    out = {"devices": str(jax.devices())}
    for n in batch_sizes:
        env = make_env(impl, n, constants)
        reset = jax.vmap(env.reset)
        step = jax.vmap(env.step)

        def advance(carry, key):
            state, actions = carry
            k_step, k_reset, k_act = jax.random.split(key, 3)
            state, obs, reward, terminated, truncated, info = step(state, actions, jax.random.split(k_step, n))
            done = terminated | truncated
            fresh, _ = reset(jax.random.split(k_reset, n))
            new_actions = jax.random.uniform(k_act, (n, 4), minval=-1, maxval=1)
            state = where_done(done, fresh, state)
            actions = jnp.where(done[:, None], new_actions, actions)
            return (state, actions), (done, info["outcome"])

        @jax.jit
        def run(state, actions, key):
            (state, actions), (done, outcome) = jax.lax.scan(advance, (state, actions), jax.random.split(key, 10))
            return state, actions, done, outcome

        key = jax.random.PRNGKey(0)
        t0 = time.time()
        state, _ = jax.jit(reset)(jax.random.split(key, n))
        actions = jax.random.uniform(key, (n, 4), minval=-1, maxval=1)
        state, actions, done, outcome = run(state, actions, key)
        jax.block_until_ready(actions)
        compile_s = time.time() - t0
        t0, steps, episodes, buffers = time.time(), 0, 0, []
        counts = {}
        while time.time() - t0 < seconds:
            key, sub = jax.random.split(key)
            state, actions, done, outcome = run(state, actions, sub)
            steps += 10 * n
            done, outcome = np.asarray(done), np.asarray(outcome)
            episodes += int(done.sum())
            for code in outcome[done]:
                counts[OUTCOMES[int(code)]] = counts.get(OUTCOMES[int(code)], 0) + 1
            b = warp_buffers(state.data)
            if b is not None:
                buffers.append(b)
        elapsed = time.time() - t0
        row = {"env_steps_per_s": round(steps / elapsed), "episodes": episodes, "compile_s": round(compile_s, 1),
               "outcomes": counts}
        if buffers:
            row["max_contacts_all_worlds"] = max(b[0] for b in buffers)
            row["naconmax"] = config.GPU_THROW_WARP_CONTACTS_PER_ENV * n
            row["max_constraint_rows_per_world"] = max(b[1] for b in buffers)
            row["njmax"] = config.GPU_THROW_WARP_NJMAX
            row["overflow_flags_seen"] = sorted({str(b[2]) for b in buffers})
        out[n] = row
        print(n, row, flush=True)
    return out


def profile(impl, n, constants, reps=5):
    """Time per control step at n envs: (a) the bare plant (mjx.step x 33, no servo, no checks),
    (b) the plant with the servo and drag (the env's tick without bookkeeping), (c) the full step."""
    from mujoco import mjx

    from sim.throw_env_mjx import PHYSICS_PER_CONTROL
    env = make_env(impl, n, constants)
    key = jax.random.PRNGKey(1)
    state, _ = jax.jit(jax.vmap(env.reset))(jax.random.split(key, n))
    actions = jnp.zeros((n, 4))

    def bare(data):
        return jax.lax.scan(lambda d, _: (mjx.step(env.mx, d), None), data, None, PHYSICS_PER_CONTROL)[0]

    def plant(state):
        episode = state.episode
        model = env.episode_model(episode)
        cfg = env.servo_config

        def tick(carry, _):
            data, servo_state = carry
            kin = mjx.kinematics(env.mx, data)
            friction = jax.numpy.zeros(env.model.nv).at[:6].set(
                jax.numpy.ones(6) * 0.0 + env.gravity_bias(kin) * 0.0 + 0.1)
            servo_state, torque = __import__("sim.servo_v2_jax", fromlist=["x"]).torque(
                cfg, servo_state, state.command, data.qpos[:6], data.qvel[:6], 32)
            data = mjx.step(model.replace(dof_frictionloss=friction), data.replace(ctrl=torque))
            return (data, servo_state), None
        return jax.lax.scan(tick, (state.data, state.servo), None, PHYSICS_PER_CONTROL)[0][0]

    out = {}
    for name, fn, arg in (("bare", jax.jit(jax.vmap(bare)), state.data),
                          ("plant", jax.jit(jax.vmap(plant)), state),
                          ("full", jax.jit(jax.vmap(env.step)), None)):
        call = (lambda: fn(state, actions, jax.random.split(key, n))) if arg is None else (lambda: fn(arg))
        jax.block_until_ready(call())
        t0 = time.time()
        for _ in range(reps):
            jax.block_until_ready(call())
        out[name] = round((time.time() - t0) / reps * 1000, 1)
    out["env_steps_per_s_full"] = round(n / (out["full"] / 1000))
    out["gpu"] = jax.devices()[0].device_kind
    # Cost split (timing only, results wrong): without the ball distances / without the clearance.
    import sim.throw_env_mjx as module
    real_distance, real_clear = env.distance, env.arm_clear
    for name in ("no_ball_distances", "no_clearance"):
        env.distance, env.arm_clear = real_distance, real_clear
        if name == "no_ball_distances":
            env.distance = lambda kin, point, radius: jnp.zeros(real_distance.n) + point[0]
        else:
            env.arm_clear = lambda kin: (jnp.zeros((), jnp.int32), kin.geom_xpos[0, 2], kin.geom_xpos[0, 2])
        fn = jax.jit(jax.vmap(env.step))
        jax.block_until_ready(fn(state, actions, jax.random.split(key, n)))
        t0 = time.time()
        for _ in range(reps):
            jax.block_until_ready(fn(state, actions, jax.random.split(key, n)))
        out[name] = round((time.time() - t0) / reps * 1000, 1)
    env.distance, env.arm_clear = real_distance, real_clear
    del module
    print(n, "ms per control step:", out, flush=True)
    return out


def ab_benchmark(n, constants, b1_source, rounds=3, reps=5):
    """Stage B1b: the B1 env (its module source, commit 52d28eb) and the current one, timed in the
    same process on the same GPU, interleaved (containers differ by up to ~1.7x)."""
    import importlib.util
    import pathlib
    path = pathlib.Path("/tmp/throw_env_mjx_b1.py")
    path.write_text(b1_source)
    spec = importlib.util.spec_from_file_location("throw_env_mjx_b1", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    kwargs = dict(constants=constants, naconmax=config.GPU_THROW_WARP_CONTACTS_PER_ENV * n,
                  njmax=config.GPU_THROW_WARP_NJMAX)
    envs = {"b1": old.ThrowMJX("warp", **kwargs), "b1b": ThrowMJX("warp", **kwargs)}
    key = jax.random.PRNGKey(1)
    calls = {}
    for name, env in envs.items():
        state, _ = jax.jit(jax.vmap(env.reset))(jax.random.split(key, n))
        fn = jax.jit(jax.vmap(env.step))
        actions = jax.random.uniform(key, (n, 4), minval=-1, maxval=1) * 0.2
        calls[name] = (fn, state, actions)
        jax.block_until_ready(fn(state, actions, jax.random.split(key, n)))
    times = {name: [] for name in envs}
    for _ in range(rounds):
        for name, (fn, state, actions) in calls.items():
            t0 = time.time()
            for _ in range(reps):
                jax.block_until_ready(fn(state, actions, jax.random.split(key, n)))
            times[name].append((time.time() - t0) / reps)
    out = {"gpu": jax.devices()[0].device_kind, "n": n}
    for name, t in times.items():
        out[name] = {"ms_per_step_best": round(1000 * min(t), 1), "env_steps_per_s": round(n / min(t))}
    print(out, flush=True)
    return out


def main():
    import pickle
    import sys

    from sim.throw_env_mjx import cpu_constants
    if sys.argv[1:2] == ["constants"]:
        if sys.argv[2:] == ["v5"]:   # env v5: level start + ball noise (training range)
            from sim.throw_env import v5_start
            constants = cpu_constants(start=v5_start(), ball_noise=config.THROW_RL_BALL_NOISE_TRAIN)
            path = config.ROOT / "outputs" / "gpu_throw_constants_v5.pkl"
        elif sys.argv[2:] == ["v6"]:   # env v6: milder noise with clean episodes, zone mount rule
            from sim.throw_env import v5_start
            constants = cpu_constants(start=v5_start(), ball_noise=config.THROW_RL_BALL_NOISE_TRAIN_V6,
                                      mount_rule=config.THROW_RL_MOUNT_RULE_V6)
            path = config.ROOT / "outputs" / "gpu_throw_constants_v6.pkl"
        elif sys.argv[2:] in (["v7a"], ["v7b"]):   # env v7: start wrist 2800; b: noise curriculum + entropy anneal
            from sim.throw_env import v7_start
            b = sys.argv[2] == "v7b"
            constants = cpu_constants(start=v7_start(),
                                      ball_noise=config.THROW_RL_BALL_NOISE_TRAIN_V7B if b else config.THROW_RL_BALL_NOISE_TRAIN_V6,
                                      mount_rule=config.THROW_RL_MOUNT_RULE_V6,
                                      schedule=config.THROW_RL_V7B_SCHEDULE if b else None)
            path = config.ROOT / "outputs" / f"gpu_throw_constants_{sys.argv[2]}.pkl"
        else:
            constants = cpu_constants()
            path = config.ROOT / "outputs" / "gpu_throw_constants.pkl"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(constants))
        print(f"Wrote {path} ({len(constants['seat_qpos'])} seats, start {constants['start'].tolist()}, "
              f"ball noise {constants['ball_noise']}, mount rule {constants['mount_rule']}, schedule {constants['schedule']})")
        return
    print(benchmark("jax", [16], cpu_constants(), seconds=60))


if __name__ == "__main__":
    main()
