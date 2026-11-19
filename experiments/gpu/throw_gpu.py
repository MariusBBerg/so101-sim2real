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
                        njmax=config.GPU_THROW_WARP_NJMAX)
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


def main():
    import pickle
    import sys

    from sim.throw_env_mjx import cpu_constants
    if sys.argv[1:] == ["constants"]:
        path = config.ROOT / "outputs" / "gpu_throw_constants.pkl"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(cpu_constants()))
        print(f"Wrote {path}")
        return
    print(benchmark("jax", [16], cpu_constants(), seconds=60))


if __name__ == "__main__":
    main()
