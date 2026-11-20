"""GPU port stage B1 on Modal: the MJX throw env (sim/throw_env_mjx.py) with Warp. No training.

App "so101-gpu" (stage A's). Run from the repo root:
    modal run experiments/gpu/modal_throw.py::bench          # env steps/s at 256 and 1024 envs, buffers
    modal run experiments/gpu/modal_throw.py::equivalence    # Warp replay of the equivalence episodes
First:  .venv/bin/python -m experiments.gpu.throw_gpu constants   (writes outputs/gpu_throw_constants.pkl)
The CPU side (constants, reference episodes) is computed locally and sent along: the CPU env needs
modules (so101/, data/) that the image does not have. Scoring is local:
    .venv/bin/python -m experiments.gpu.throw_equivalence score
"""

import json
import pathlib
import pickle

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
GPU = ["T4", "L4", "A10G"]   # first available (stage A: L4 alone queued > 20 min)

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
)
app = modal.App("so101-gpu", image=image)


def _setup():
    import os
    import sys
    # JAX preallocates 75 % of GPU memory by default; Warp allocates its own buffers outside JAX
    # and ran out of memory (run throw_20261119_193019). Allocate on demand instead.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)


@app.function(gpu=GPU, timeout=1800)
def bench_remote(sizes: list, constants: bytes) -> dict:
    _setup()
    from experiments.gpu.throw_gpu import benchmark
    return benchmark("warp", sizes, pickle.loads(constants))


@app.function(gpu=GPU, timeout=1800)
def profile_remote(sizes: list, constants: bytes) -> dict:
    _setup()
    from experiments.gpu.throw_gpu import profile
    return {n: profile("warp", n, pickle.loads(constants)) for n in sizes}


@app.function(gpu=GPU, timeout=1800)
def ab_remote(sizes: list, constants: bytes, b1_source: str) -> list:
    _setup()
    from experiments.gpu.throw_gpu import ab_benchmark
    return [ab_benchmark(n, pickle.loads(constants), b1_source) for n in sizes]


@app.function(gpu="T4", timeout=1800)
def ab_remote_t4(sizes: list, constants: bytes, b1_source: str) -> list:
    _setup()
    from experiments.gpu.throw_gpu import ab_benchmark
    return [ab_benchmark(n, pickle.loads(constants), b1_source) for n in sizes]


@app.function(gpu=GPU, timeout=3600)
def replay_ab_remote(episodes: bytes, constants: bytes, b1_source: str) -> bytes:
    """Same container: B1 env, current env, current env again (Warp determinism)."""
    _setup()
    import importlib.util
    import jax
    from experiments.gpu.throw_equivalence import mjx_rollouts
    from sim.throw_env_mjx import ThrowMJX
    import config
    path = pathlib.Path("/tmp/throw_env_mjx_b1.py")
    path.write_text(b1_source)
    spec = importlib.util.spec_from_file_location("throw_env_mjx_b1", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    episodes, constants = pickle.loads(episodes), pickle.loads(constants)
    chunk = 128
    kwargs = dict(constants=constants, naconmax=config.GPU_THROW_WARP_CONTACTS_PER_ENV * chunk,
                  njmax=config.GPU_THROW_WARP_NJMAX)
    out = {"gpu": jax.devices()[0].device_kind}
    for name, cls in (("b1", old.ThrowMJX), ("b1b", ThrowMJX), ("b1b_again", ThrowMJX)):
        out[name] = mjx_rollouts(cls("warp", **kwargs), episodes, chunk=chunk)
    return pickle.dumps(out)


@app.function(gpu=GPU, timeout=3600)
def replay_remote(episodes: bytes, constants: bytes) -> bytes:
    """Warp (float32) rollouts of the equivalence episodes; returns pickled records."""
    _setup()
    import jax
    from experiments.gpu.throw_equivalence import mjx_rollouts
    from experiments.gpu.throw_gpu import make_env
    episodes = pickle.loads(episodes)
    print("devices", jax.devices(), flush=True)
    chunk = 128
    env = make_env("warp", chunk, pickle.loads(constants))
    return pickle.dumps(mjx_rollouts(env, episodes, chunk=chunk))


def _constants(name="gpu_throw_constants.pkl"):
    """Written by the venv (the modal CLI's Python has no JAX):
    .venv/bin/python -m experiments.gpu.throw_gpu constants        (env v4)
    .venv/bin/python -m experiments.gpu.throw_gpu constants v5     (gpu_throw_constants_v5.pkl)"""
    return (REPO / "outputs" / name).read_bytes()


@app.local_entrypoint()
def bench(sizes: str = "256,1024"):
    result = bench_remote.remote([int(s) for s in sizes.split(",")], _constants())
    print(json.dumps(result, indent=2))
    (REPO / "outputs" / "gpu_throw_bench_warp.json").write_text(json.dumps(result, indent=2))


@app.local_entrypoint()
def prof(sizes: str = "256,1024"):
    print(json.dumps(profile_remote.remote([int(s) for s in sizes.split(",")], _constants()), indent=2))


@app.local_entrypoint()
def ab(sizes: str = "256,1024", t4: bool = False):
    """B1 env (git show 52d28eb:sim/throw_env_mjx.py) vs the current one, same container."""
    import subprocess
    source = subprocess.run(["git", "show", "52d28eb:sim/throw_env_mjx.py"], capture_output=True,
                            text=True, check=True, cwd=REPO).stdout
    remote = ab_remote_t4 if t4 else ab_remote
    result = remote.remote([int(s) for s in sizes.split(",")], _constants(), source)
    print(json.dumps(result, indent=2))
    name = "gpu_throw_ab_warp_t4.json" if t4 else "gpu_throw_ab_warp.json"
    (REPO / "outputs" / name).write_text(json.dumps(result, indent=2))


@app.local_entrypoint()
def equivalence_ab():
    import subprocess
    source = subprocess.run(["git", "show", "52d28eb:sim/throw_env_mjx.py"], capture_output=True,
                            text=True, check=True, cwd=REPO).stdout
    rows = pickle.loads((REPO / "outputs" / "gpu_throw_reference.pkl").read_bytes())
    light = [{"draw": r["pgs"]["draw"], "all_actions": r["pgs"]["all_actions"], "steps": r["pgs"]["steps"]}
             for r in rows]
    out = pickle.loads(replay_ab_remote.remote(pickle.dumps(light), _constants(), source))
    print("gpu", out.pop("gpu"))
    for name, records in out.items():
        (REPO / "outputs" / f"gpu_throw_warp_ab_{name}.pkl").write_bytes(pickle.dumps(records))
    print("Wrote outputs/gpu_throw_warp_ab_{b1,b1b,b1b_again}.pkl")


@app.local_entrypoint()
def equivalence():
    rows = pickle.loads((REPO / "outputs" / "gpu_throw_reference.pkl").read_bytes())
    light = [{"draw": r["pgs"]["draw"], "all_actions": r["pgs"]["all_actions"], "steps": r["pgs"]["steps"]}
             for r in rows]
    out = replay_remote.remote(pickle.dumps(light), _constants())
    path = REPO / "outputs" / "gpu_throw_warp_float32.pkl"
    path.write_bytes(out)
    print(f"Wrote {path}; score with: .venv/bin/python -m experiments.gpu.throw_equivalence score")


# ---- stage B2: cold-start check and training (A10G first, LAB_NOTES B2 pre-registration) ----

GPU_B2 = ["A10G", "L4"]   # 24 GB: run 1 (throw_20261119_193019) ran out of memory on a 16 GB T4
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


@app.function(gpu=GPU_B2, timeout=1800)
def cold_remote(constants: bytes, rounds: int) -> dict:
    _setup()
    import jax
    import config
    from experiments.gpu import ppo_throw
    from experiments.gpu.throw_gpu import make_env
    env = make_env("warp", config.GPU_THROW_ENVS, pickle.loads(constants))
    out = ppo_throw.cold_start(env, config.GPU_THROW_ENVS, config.GPU_THROW_ROLLOUT, rounds)
    out["gpu"] = jax.devices()[0].device_kind
    return out


@app.local_entrypoint()
def cold(rounds: int = 2, constants_file: str = "gpu_throw_constants.pkl"):
    result = cold_remote.remote(_constants(constants_file), rounds)
    print(json.dumps(result, indent=2, default=float))
    name = "gpu_throw_cold_start" + next((f"_{v}" for v in ("v7a", "v7b", "v5", "v6") if v in constants_file), "") + ".json"
    (REPO / "outputs" / name).write_text(json.dumps(result, indent=2, default=float))


@app.function(gpu=GPU_B2, timeout=4 * 3600, volumes={"/vol": volume})
def train_remote(seed: int, run: str, steps: int, constants: bytes, params0: bytes = b"") -> dict:
    _setup()
    import time
    import jax
    from experiments.gpu.train_throw_gpu import train_and_save
    out = pathlib.Path("/vol") / run
    out.mkdir(parents=True, exist_ok=True)

    def log(message):
        with open(out / f"train_seed{seed}.log", "a") as f:
            f.write(time.strftime("%H:%M:%S ") + f"seed {seed} [{jax.devices()[0].device_kind}]: {message}\n")
        volume.commit()

    warm = pickle.loads(params0) if params0 else None
    result = train_and_save(seed, steps, "warp", pickle.loads(constants), out, log, params0=warm)
    volume.commit()
    return result


@app.local_entrypoint()
def train(steps: int = 30_000_000, seeds: str = "0,1,2", warm: str = "",
          constants_file: str = "gpu_throw_constants.pkl"):
    """warm: optional path to pickled warm-start params (behaviour cloning), else cold.
    constants_file: gpu_throw_constants_v5.pkl for env v5 (level start + ball noise)."""
    import time
    seed_list = [int(s) for s in seeds.split(",")]
    tag = next((f"throw_{v}_" for v in ("v7a", "v7b", "v5", "v6") if v in constants_file), "throw_")
    run = time.strftime(tag + "%Y%m%d_%H%M%S") + ("_smoke" if steps < 1_000_000 else "")
    params0 = (REPO / warm).read_bytes() if warm else b""
    print(f"Run {run}: seeds {seed_list}, {steps:,} steps each, GPU {GPU_B2}, warm start {bool(warm)}")
    kwargs = {"run": run, "steps": steps, "constants": _constants(constants_file), "params0": params0}
    # return_exceptions: one seed failing must not stop the others (run 1 lost all three).
    results = train_remote.map(seed_list, kwargs=kwargs, return_exceptions=True)
    for seed, result in zip(seed_list, results):
        print(seed, result if isinstance(result, Exception) else json.dumps(result, default=float)[:2000])


@app.function(gpu=GPU_B2, timeout=1800)
def eval_gpu_remote(policies: dict, episodes: list, constants: bytes) -> dict:
    _setup()
    import io
    import numpy as np
    from experiments.gpu.eval_throw_cpu import criteria
    from experiments.gpu.throw_gpu import make_env
    from experiments.gpu.train_throw_gpu import evaluate_gpu
    env = make_env("warp", len(episodes), pickle.loads(constants))
    out = {}
    for seed, blob in policies.items():
        arrays = np.load(io.BytesIO(blob))
        params = {"pi": [], "log_std": arrays["log_std"]}
        i = 0
        while f"pi_w{i}" in arrays:
            params["pi"].append({"w": arrays[f"pi_w{i}"], "b": arrays[f"pi_b{i}"]})
            i += 1
        rows = evaluate_gpu(env, params, [tuple(e) for e in episodes])
        out[seed] = {"criteria": criteria(rows), "episodes": rows}
    return out


@app.local_entrypoint()
def eval_gpu(seeds: str = "0,1,2"):
    """The gate targets in the GPU env (description; the gate itself is eval_throw_cpu on the CPU)."""
    policy_dir = REPO / "policies" / "gpu_throw"
    episodes = json.loads((REPO / "notes" / "gpu_throw_gate_targets.json").read_text())["episodes"]
    policies = {s: (policy_dir / f"seed{s}.npz").read_bytes() for s in seeds.split(",")}
    out = eval_gpu_remote.remote(policies, episodes, _constants())
    for seed, r in out.items():
        print(seed, json.dumps({k: v for k, v in r["criteria"].items() if k != "bins"}, default=float))
    (policy_dir / "gpu_env_eval.json").write_text(json.dumps(out, indent=1, default=float))


# ---- GPU price/performance: short real training runs per GPU type (2026-11-20) ----

def _train_bench(iterations, constants):
    """A few PPO iterations (env + update), as in training. Also writes the result to the volume
    (bench/<gpu>.json): the client once hung on .get() after all containers had finished."""
    _setup()
    import tempfile
    import jax
    import config
    from experiments.gpu.train_throw_gpu import train_and_save
    steps = iterations * config.GPU_THROW_ENVS * config.GPU_THROW_ROLLOUT
    with tempfile.TemporaryDirectory() as out:
        result = train_and_save(0, steps, "warp", pickle.loads(constants), out, log=lambda m: None)
    result["gpu"] = jax.devices()[0].device_kind
    out = pathlib.Path("/vol") / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{result['gpu'].replace(' ', '_')}.json").write_text(json.dumps(result, default=float))
    volume.commit()
    return result


# One function per GPU type (the installed modal client has no Function.with_options).
@app.function(gpu="T4", timeout=1800, volumes={"/vol": volume})
def train_bench_t4(iterations: int, constants: bytes) -> dict:
    return _train_bench(iterations, constants)


@app.function(gpu="L4", timeout=1800, volumes={"/vol": volume})
def train_bench_l4(iterations: int, constants: bytes) -> dict:
    return _train_bench(iterations, constants)


@app.function(gpu="A10G", timeout=1800, volumes={"/vol": volume})
def train_bench_a10g(iterations: int, constants: bytes) -> dict:
    return _train_bench(iterations, constants)


TRAIN_BENCH = {"T4": train_bench_t4, "L4": train_bench_l4, "A10G": train_bench_a10g}


@app.local_entrypoint()
def train_bench(gpus: str = "T4,L4,A10G", iterations: int = 12, constants_file: str = "gpu_throw_constants_v7a.pkl"):
    """Training steps/s per GPU type, in parallel. Writes outputs/gpu_throw_train_bench.json."""
    constants = _constants(constants_file)
    calls = {g: TRAIN_BENCH[g].spawn(iterations, constants) for g in gpus.split(",")}
    out = {}
    for g, call in calls.items():
        try:
            r = call.get()
            out[g] = {"gpu": r["gpu"], **r["timing"], "last_mem_gb": r["last"].get("gpu_bytes_in_use", 0) / 1e9}
        except Exception as e:   # e.g. out of memory on a small GPU: report, do not stop the others
            out[g] = {"error": repr(e)[:300]}
        print(g, json.dumps(out[g]))
    (REPO / "outputs" / "gpu_throw_train_bench.json").write_text(json.dumps(out, indent=2))
