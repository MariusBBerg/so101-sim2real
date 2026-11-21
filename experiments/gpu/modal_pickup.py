"""Step 5b on Modal: the pickup teacher (sim/pickup_env_mjx.py, Warp) — benchmark and training.

App "so101-pickup". Deploy once, then spawn (a `modal run` dies when the Mac sleeps; LAB_NOTES 4b):
    MODAL_PROFILE=wynzieu MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/gpu/modal_pickup.py
    MP=/opt/homebrew/opt/python@3.11/bin/python3.11       # the Modal CLI's Python (has modal; .venv does not)
    MODAL_PROFILE=wynzieu $MP -m experiments.gpu.modal_pickup bench        # a few PPO iterations: steps/s, buffers
    MODAL_PROFILE=wynzieu $MP -m experiments.gpu.modal_pickup train 0      # spawn seed 0 (detached); prints the run
    MODAL_PROFILE=wynzieu $MP -m experiments.gpu.modal_pickup fetch <run>  # copy the log + latest checkpoint locally
A preempted container restarts the function from scratch; train_remote then resumes from the run's last checkpoint
on the volume.
"""

import json
import pathlib
import sys

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
GPU = ["A10G", "L4"]          # 24 GB (the throw run ran out of memory on a 16 GB T4)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.12.1", "mujoco==4.0.1", "mujoco-mjx[warp]==4.0.1",
                 "numpy==2.2.6", "scipy==1.18.1")
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_dir(REPO / "sim", f"{REMOTE}/sim", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "experiments" / "gpu", f"{REMOTE}/experiments/gpu", ignore=["**/__pycache__"])
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_file(REPO / "hardware" / "throw_cup" / "geometry.py", f"{REMOTE}/hardware/throw_cup/geometry.py")
    .add_local_dir(REPO / "calibration", f"{REMOTE}/calibration")
    .add_local_file(REPO / "data" / "kinematic_calibration" / "mapping.json",
                    f"{REMOTE}/data/kinematic_calibration/mapping.json")
    .add_local_file(REPO / "outputs" / "pickup_pinched_pool.npz", f"{REMOTE}/outputs/pickup_pinched_pool.npz")
    .add_local_file(REPO / "outputs" / "pickup_approached_pool.npz", f"{REMOTE}/outputs/pickup_approached_pool.npz")
)
app = modal.App("so101-pickup", image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


def _setup():
    import os
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"   # Warp allocates outside JAX (throw run 1)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)


def _make_env(n_envs):
    import config
    from sim.pickup_env_mjx import PickupMJX
    return PickupMJX(impl="warp", naconmax=config.PICKUP_WARP_CONTACTS_PER_ENV * n_envs,
                     njmax=config.PICKUP_WARP_NJMAX, naccdmax=config.PICKUP_WARP_CCD_PER_ENV * n_envs)


@app.function(gpu=GPU, timeout=1800, volumes={"/vol": volume})
def bench_remote(iterations: int) -> dict:
    _setup()
    import jax
    import config
    from experiments.gpu import ppo_pickup
    T = config.PICKUP_TRAIN
    env = _make_env(T["envs"])
    lines = []
    _, history = ppo_pickup.train(env, 0, iterations * T["envs"] * T["rollout"], log=lines.append)
    after = history[1:]
    rate = (sum(1 for _ in after) * T["envs"] * T["rollout"] / (after[-1]["wall_s"] - history[0]["wall_s"])
            if len(after) else float("nan"))
    return {"gpu": jax.devices()[0].device_kind, "steps_per_s_after_first": rate, "log": lines,
            "last": history[-1], "max_overflow": max(h["worlds_buffer_overflow"] for h in history),
            "max_iteration_limit": max(h["worlds_iteration_limit"] for h in history)}


@app.function(gpu=GPU, timeout=24 * 3600, volumes={"/vol": volume})
def train_remote(seed: int, run: str, steps: int) -> dict:
    _setup()
    import time
    import jax
    import numpy as np
    from experiments.gpu import ppo_pickup
    out = pathlib.Path("/vol") / run
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"seed{seed}_checkpoint.pkl"

    def log(message):
        with open(out / f"train_seed{seed}.log", "a") as f:
            f.write(time.strftime("%H:%M:%S ") + f"seed {seed} [{jax.devices()[0].device_kind}]: {message}\n")
        volume.commit()

    def checkpoint(blob, iteration, history):
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.rename(ckpt)                                    # never a half-written checkpoint
        (out / f"seed{seed}_history.json").write_text(json.dumps(history))
        volume.commit()

    volume.reload()
    resume = ckpt.read_bytes() if ckpt.exists() else None
    env = _make_env(__import__("config").PICKUP_TRAIN["envs"])
    params, history = ppo_pickup.train(env, seed, steps, log=log, checkpoint=checkpoint, resume=resume)
    flat = {f"pi_w{i}": np.asarray(l["w"]) for i, l in enumerate(params["pi"])}
    flat.update({f"pi_b{i}": np.asarray(l["b"]) for i, l in enumerate(params["pi"])})
    flat["log_std"] = np.asarray(params["log_std"])
    import io
    buffer = io.BytesIO()
    np.savez(buffer, **flat)
    (out / f"seed{seed}.npz").write_bytes(buffer.getvalue())
    volume.commit()
    return {"run": run, "seed": seed, "last": history[-1]}


def bench(iterations=6):
    f = modal.Function.from_name("so101-pickup", "bench_remote")
    result = f.remote(iterations)
    print("\n".join(result.pop("log")))
    print(json.dumps(result, indent=2, default=float))
    (REPO / "outputs" / "gpu_pickup_bench.json").write_text(json.dumps(result, indent=2, default=float))


def train(seed, steps=None, run=None):
    import time
    import config
    steps = steps or config.PICKUP_TRAIN["steps"]
    run = run or time.strftime("pickup_%Y%m%d_%H%M%S")
    call = modal.Function.from_name("so101-pickup", "train_remote").spawn(seed, run, steps)
    print(f"spawned {run} seed {seed}, {steps:,} steps: call {call.object_id}")


def fetch(run):
    target = REPO / "outputs" / run
    target.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(run):
        name = pathlib.Path(entry.path).name
        if name.endswith((".log", ".json", ".npz", ".pkl")):
            with open(target / name, "wb") as f:
                for chunk in volume.read_file(entry.path):
                    f.write(chunk)
            print("fetched", target / name)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "bench":
        bench(*(int(a) for a in args))
    elif command == "train":
        train(int(args[0]), int(args[1]) if len(args) > 1 else None, args[2] if len(args) > 2 else None)
    elif command == "fetch":
        fetch(args[0])
    else:
        raise SystemExit(f"unknown command {command}")
