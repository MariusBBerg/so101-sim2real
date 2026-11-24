"""Step 7 Test 3: Modal A10G CUDA/Warp bench for MultiObjectMJX(impl="warp", worlds=1024) + ppo_rnn_fast.

Deploy once, then run bench:
    MODAL_PROFILE=wynzi2 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/multi_obj/modal_bench.py
    MP=/opt/homebrew/opt/python@3.11/bin/python3.11
    MODAL_PROFILE=wynzi2 $MP -m experiments.multi_obj.modal_bench 6
"""

import json
import pathlib
import sys
import time

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
GPU = ["A10G", "L4"]
APP = "so101-multi-obj-bench"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "jax[cuda12]==0.12.1",
        "mujoco==4.0.1",
        "mujoco-mjx[warp]==4.0.1",
        "numpy==2.2.6",
        "scipy==1.18.1",
    )
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_dir(REPO / "sim", f"{REMOTE}/sim", ignore=["**/__pycache__"])
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_dir(REPO / "experiments" / "gpu", f"{REMOTE}/experiments/gpu", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "experiments" / "rl_pickup", f"{REMOTE}/experiments/rl_pickup", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "experiments" / "multi_obj", f"{REMOTE}/experiments/multi_obj", ignore=["**/__pycache__"])
    .add_local_file(REPO / "hardware" / "throw_cup" / "geometry.py", f"{REMOTE}/hardware/throw_cup/geometry.py")
    .add_local_dir(REPO / "calibration", f"{REMOTE}/calibration")
    .add_local_file(
        REPO / "data" / "kinematic_calibration" / "mapping.json",
        f"{REMOTE}/data/kinematic_calibration/mapping.json",
    )
    .add_local_file(REPO / "policies" / "rl_pickup" / "sensor_model.npz", f"{REMOTE}/policies/rl_pickup/sensor_model.npz")
    .add_local_file(REPO / "policies" / "rl_pickup" / "sft.npz", f"{REMOTE}/policies/rl_pickup/sft.npz")
)
app = modal.App(APP, image=image)


def _setup():
    import os

    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # Warp allocates outside JAX
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    import jax

    # Use full IEEE float32 matmul (not Ampere/Ada TF32) so rollout and BPTT replay match to < 1e-5.
    jax.config.update("jax_default_matmul_precision", "highest")


@app.function(gpu=GPU, timeout=1800)
def bench_remote(
    iterations: int = 6,
    envs: int = 1024,
    chunk_steps: int = 32,
    contacts_per_env: int = 0,
    ccd_per_env: int = 0,
    njmax: int = 0,
) -> dict:
    _setup()
    import jax

    import config
    from experiments.multi_obj import ppo_rnn_fast
    from sim.multi_object_mjx import MultiObjectMJX
    from sim.pickup_rl import load_actor

    gpu_kind = jax.devices()[0].device_kind
    warp_buffers = {}
    if contacts_per_env > 0:
        warp_buffers["naconmax"] = contacts_per_env * envs
    if ccd_per_env > 0:
        warp_buffers["naccdmax"] = ccd_per_env * envs
    if njmax > 0:
        warp_buffers["njmax"] = njmax

    t_build0 = time.perf_counter()
    env = MultiObjectMJX(impl="warp", worlds=envs, **warp_buffers)
    sft = load_actor(config.POLICY_DIR / "rl_pickup" / "sft.npz")
    build_s = time.perf_counter() - t_build0

    # Diagnose exact Warp buffer usage on 1 chunk before/during training
    cfg = {
        **ppo_rnn_fast.CONFIG,
        "envs": envs,
        "chunk_steps": chunk_steps,
        "iterations": iterations,
        "critic_warmup_max": 1,
        "checkpoint_every": iterations + 10,
    }
    rows = []
    t_prev = time.perf_counter()

    def on_log(row):
        nonlocal t_prev
        now = time.perf_counter()
        wall = now - t_prev
        t_prev = now
        row_out = {**row, "wall_s": wall, "steps_per_s": (envs * chunk_steps) / max(wall, 1e-6)}
        rows.append(row_out)
        print(
            f"it {row_out['iteration']:2d}/{iterations} [{row_out['phase']:6s}] "
            f"wall={wall:6.2f}s ({row_out['steps_per_s']:8.0f} steps/s) "
            f"util={row_out['utilization']:.3f} eps={row_out['episodes']:5.0f} "
            f"replay_err={row_out['logp_replay_error']:.2e} ev={row_out['explained_variance']:+.3f}",
            flush=True,
        )

    overflow = None
    overflow_bits = 0
    overflow_flags = []
    try:
        ppo_rnn_fast.train(env, sft, cfg=cfg, seed=0, log=on_log)
    except OverflowError as exc:
        overflow = str(exc)
        # Run 1 diagnostic chunk directly through env.step to report exact OverflowType bits
        import jax.numpy as jnp
        from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType

        eng = ppo_rnn_fast.Engine(env, sft, cfg)
        carry, params, _, _ = eng.initialize(jax.random.PRNGKey(0))
        s, h = carry.worlds, carry.h
        step_fn = jax.jit(jax.vmap(env.step))
        weights = {**params["pi"]["actor"], **eng.fixed}
        from sim.pickup_rl import actor_step
        bits = 0
        for step_i in range(chunk_steps):
            ka, ks = jax.random.split(jax.random.PRNGKey(100 + step_i))
            mean, _, h = actor_step(jnp, weights, h, s.obs)
            act = mean + jnp.exp(params["pi"]["log_std"]) * jax.random.normal(ka, mean.shape)
            s, _, done, info = step_fn(s, act, jax.random.split(ks, envs))
            b_val = int(jnp.bitwise_or.reduce(info["overflow_bits"]))
            bits |= b_val
            if b_val:
                print(f"  diag step {step_i}: overflow_bits={b_val} ({OverflowType(b_val)})", flush=True)
                break
        overflow_bits = bits
        overflow_flags = [f.name for f in OverflowType if f.value and (bits & f.value)]

    steady = [r for r in rows[2:] if r["phase"] == "ppo"]
    steady_sps = sum(r["steps_per_s"] for r in steady) / len(steady) if steady else None
    steady_wall = sum(r["wall_s"] for r in steady) / len(steady) if steady else None
    return {
        "gpu": gpu_kind,
        "envs": envs,
        "chunk_steps": chunk_steps,
        "warp_buffers": warp_buffers or {
            "naconmax": config.PICKUP_WARP_CONTACTS_PER_ENV * envs,
            "naccdmax": config.PICKUP_WARP_CCD_PER_ENV * envs,
            "njmax": config.PICKUP_WARP_NJMAX,
        },
        "steps_per_iteration": envs * chunk_steps,
        "build_s": build_s,
        "overflow": overflow,
        "overflow_bits": overflow_bits,
        "overflow_flags": overflow_flags,
        "max_replay_error": max((r["logp_replay_error"] for r in rows), default=None),
        "min_utilization": min((r["utilization"] for r in rows), default=None),
        "steady_wall_s": steady_wall,
        "steady_steps_per_s": steady_sps,
        "rows": rows,
    }


def main(
    iterations: int = 6,
    envs: int = 1024,
    chunk_steps: int = 32,
    contacts_per_env: int = 0,
    ccd_per_env: int = 0,
    njmax: int = 0,
):
    result = modal.Function.from_name(APP, "bench_remote").remote(
        iterations, envs, chunk_steps, contacts_per_env, ccd_per_env, njmax,
    )
    out = REPO / "outputs" / "multi_obj" / "warp_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2, default=float))
    for r in result["rows"]:
        print(
            f"  it {r['iteration']:2d} [{r['phase']:6s}] wall={r['wall_s']:6.2f}s "
            f"sps={r['steps_per_s']:8.0f} eps={r['episodes']:5.0f} "
            f"util={r['utilization']:.3f} replay_err={r['logp_replay_error']:.2e}"
        )


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*args)
