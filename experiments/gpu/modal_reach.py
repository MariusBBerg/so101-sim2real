"""GPU port stage A on Modal: the MJX reach env (sim/reach_env_mjx.py) and its PPO training.

App "so101-gpu", volume "so101-gpu" (separate from the throw run's "so101-throw").
Run from the repo root:
    modal run experiments/gpu/modal_reach.py::smoke            # Warp works? speed per batch size
    modal run --detach experiments/gpu/modal_reach.py::main    # train config.GPU_REACH_SEEDS
Fetch:  modal volume get so101-gpu <run>/seed<N>.npz policies/gpu_reach/  (and seed<N>.json)
Then the key test (CPU env, local):  .venv/bin/python -m experiments.gpu.eval_reach_cpu

Each seed runs in its own container (GPU type GPU below).
Warp equivalence check: see experiments/gpu/warp_equivalence.py.
"""

import json
import pathlib
import time

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
GPU = ["T4", "L4", "A10G"]   # first available; the run logs which one (L4 alone queued > 20 min)
TIMEOUT_S = 2 * 3600

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.12.1", "mujoco==4.0.1", "mujoco-mjx[warp]==4.0.1",
                 "numpy==2.2.6", "scipy==1.18.1", "gymnasium==1.4.0")
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_dir(REPO / "sim", f"{REMOTE}/sim", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "experiments" / "gpu", f"{REMOTE}/experiments/gpu", ignore=["**/__pycache__"])
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_dir(REPO / "calibration", f"{REMOTE}/calibration")
)
app = modal.App("so101-gpu", image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


def _setup():
    import os
    import sys
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)


@app.function(gpu=GPU, timeout=1800)
def bench(impl: str, batch_sizes: list) -> dict:
    """Env steps/s of the batched reach env (random actions), per batch size."""
    _setup()
    from experiments.gpu.train_reach_gpu import benchmark
    return benchmark(impl, batch_sizes)


@app.function(gpu=GPU, timeout=TIMEOUT_S, volumes={"/vol": volume})
def train_seed(seed: int, run: str, steps: int, impl: str) -> dict:
    _setup()
    from experiments.gpu.train_reach_gpu import train_and_save
    out = pathlib.Path("/vol") / run
    out.mkdir(parents=True, exist_ok=True)

    def log(message):
        with open(out / f"train_seed{seed}.log", "a") as f:   # one file per container
            f.write(time.strftime("%H:%M:%S ") + f"seed {seed}: {message}\n")
        volume.commit()

    result = train_and_save(seed, steps, impl, out, log)
    volume.commit()
    return result


@app.function(gpu=GPU, timeout=1800)
def replay_warp(reference: bytes) -> bytes:
    _setup()
    from experiments.gpu.warp_equivalence import replay
    return replay(reference, "warp")


@app.local_entrypoint()
def equivalence():
    """CPU reference from `python -m experiments.gpu.warp_equivalence prepare` -> Warp replay."""
    reference = (REPO / "outputs" / "gpu_eq_reference.pkl").read_bytes()
    (REPO / "outputs" / "gpu_eq_warp_rollouts.pkl").write_bytes(replay_warp.remote(reference))
    print("Wrote outputs/gpu_eq_warp_rollouts.pkl; score with: "
          ".venv/bin/python -m experiments.gpu.warp_equivalence score")


@app.local_entrypoint()
def smoke(impl: str = "warp", sizes: str = "64,256,1024,4096"):
    print(json.dumps(bench.remote(impl, [int(s) for s in sizes.split(",")]), indent=2))


@app.local_entrypoint()
def main(steps: int = 3_000_000, seeds: str = "0,1,2", impl: str = "warp"):
    seed_list = [int(s) for s in seeds.split(",")]
    run = time.strftime("reach_%Y%m%d_%H%M%S") + ("_smoke" if steps < 1_000_000 else "")
    print(f"Run {run}: seeds {seed_list}, {steps:,} steps each, impl {impl}, GPU {GPU}")
    kwargs = {"run": run, "steps": steps, "impl": impl}
    results = dict(zip(seed_list, train_seed.map(seed_list, kwargs=kwargs)))
    print(json.dumps(results, indent=2))
