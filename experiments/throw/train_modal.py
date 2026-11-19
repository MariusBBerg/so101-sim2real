"""Throw RL on Modal (cloud CPUs): the seeds of experiments/throw/train_throw.py in parallel.

Run from the repo root (needs `modal` logged in; it uploads the code below to your Modal account):
    modal run --detach experiments/throw/train_modal.py::main
Smoke test first:  modal run experiments/throw/train_modal.py::main --steps 20000 --seeds 0
Progress:  modal volume get so101-throw <run>/train_seed0.log -  (or: modal app logs so101-throw)
Fetch:     modal volume get so101-throw <run> policies/throw_cup/   (results.json, seed<N>.zip)

Same env and evaluation as train_throw.py (seat config.THROW_RL_SEAT, throws only). Differences,
deliberate: each seed gets its own container with MODAL_CPUS cores and MODAL_ENVS parallel envs
(local: 9), so PPO collects MODAL_ENVS x 2048 steps per update instead of 9 x 2048; no scripted
baseline (the go/no-go criterion is absolute: >= 80 % within 3 cm, randomized sim).
"""

import json
import pathlib
import time

import modal

REMOTE = "/root/robotics"
# Locally: the repo root. In the container this file sits at /root/train_modal.py (no repo above it).
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
MODAL_CPUS = 32
MODAL_ENVS = 30
SEEDS = (0, 1, 2)            # all seeds; the default launch is seed 0 only (staged decision)
STEPS = 10_000_000
TIMEOUT_S = 4 * 3600

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("mujoco==4.0.1", "stable-baselines3==2.9.2", "gymnasium==1.4.0", "numpy==2.2.6",
                 "scipy==1.18.1")
    # One math-library thread per process: 30 env processes each starting a thread per core
    # oversubscribed the CPUs (benchmark: 283 env steps/s with 30 envs vs 52 with one).
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_dir(REPO / "sim", f"{REMOTE}/sim", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "so101", f"{REMOTE}/so101", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "hardware", f"{REMOTE}/hardware", ignore=["**/__pycache__", "**/*.stl"])
    .add_local_dir(REPO / "experiments", f"{REMOTE}/experiments", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "calibration", f"{REMOTE}/calibration")
    .add_local_dir(REPO / "data" / "throw_f3c", f"{REMOTE}/data/throw_f3c")
    .add_local_dir(REPO / "data" / "kinematic_calibration", f"{REMOTE}/data/kinematic_calibration")
)
app = modal.App("so101-throw", image=image)
volume = modal.Volume.from_name("so101-throw", create_if_missing=True)


@app.function(cpu=MODAL_CPUS, timeout=TIMEOUT_S, volumes={"/vol": volume})
def train_seed(seed: int, run: str, steps: int) -> dict:
    import os
    import sys

    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    import config
    from experiments.throw.train_throw import evaluate_policy
    from sim.throw_env import ThrowEnv

    torch.set_num_threads(2)  # the cores are for the env processes
    out = pathlib.Path("/vol") / run
    out.mkdir(parents=True, exist_ok=True)

    def log(message):
        with open(out / f"train_seed{seed}.log", "a") as f:  # one log per seed (parallel writers)
            f.write(time.strftime("%H:%M:%S ") + f"seed {seed}: " + message + "\n")
        volume.commit()

    start = time.time()
    log(f"training {steps:,} steps, {MODAL_ENVS} envs, seat {config.THROW_RL_SEAT}")
    envs = make_vec_env(ThrowEnv, n_envs=MODAL_ENVS, seed=seed, vec_env_cls=SubprocVecEnv,
                        env_kwargs={"seat": config.THROW_RL_SEAT})
    policy = PPO("MlpPolicy", envs, seed=seed, device="cpu", verbose=0)

    class Progress(CheckpointCallback):
        def _on_step(self):
            if self.n_calls % self.save_freq == 0:
                infos = [i for i in self.model.ep_info_buffer]
                mean = sum(i["r"] for i in infos) / len(infos) if infos else float("nan")
                log(f"{self.num_timesteps:,} steps, ep_rew_mean {mean:.3f}, {(time.time() - start) / 60:.0f} min")
            return super()._on_step()

    policy.learn(total_timesteps=steps,
                 callback=Progress(1_000_000 // MODAL_ENVS, str(out / f"checkpoints_seed{seed}")))
    envs.close()
    policy.save(out / f"seed{seed}.zip")
    scores = {"nominal": evaluate_policy(policy, False), "randomized": evaluate_policy(policy, True),
              "train_minutes": round((time.time() - start) / 60, 1)}
    (out / f"results_seed{seed}.json").write_text(json.dumps(scores, indent=2))
    log(json.dumps(scores))
    return scores


@app.function(cpu=MODAL_CPUS, timeout=900)
def bench(n_envs: int) -> dict:
    """Env steps per second in the container: 1 env, then n_envs in subprocesses."""
    import os
    import sys

    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    import numpy as np
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    import config
    from sim.throw_env import ThrowEnv

    out = {"cpu_count": os.cpu_count()}
    env = ThrowEnv(seat=config.THROW_RL_SEAT)
    env.reset(seed=0)
    t0, steps = time.time(), 0
    while time.time() - t0 < 20:
        _, _, done, _, _ = env.step(env.action_space.sample())
        steps += 1
        if done:
            env.reset()
    out["single_env_steps_per_s"] = steps / (time.time() - t0)
    envs = make_vec_env(ThrowEnv, n_envs=n_envs, seed=0, vec_env_cls=SubprocVecEnv,
                        env_kwargs={"seat": config.THROW_RL_SEAT})
    envs.reset()
    t0, steps = time.time(), 0
    while time.time() - t0 < 30:
        envs.step(np.array([envs.action_space.sample() for _ in range(n_envs)]))
        steps += n_envs
    out[f"{n_envs}_envs_steps_per_s"] = steps / (time.time() - t0)
    envs.close()
    return out


@app.local_entrypoint()
def benchmark(n_envs: int = MODAL_ENVS):
    print(bench.remote(n_envs))


@app.local_entrypoint()
def main(steps: int = STEPS, seeds: str = "0"):
    """Smoke test:  modal run experiments/throw/train_modal.py::main --steps 20000 --seeds 0"""
    seed_list = [int(s) for s in seeds.split(",")]
    run = time.strftime("run_%Y%m%d_%H%M%S") + ("_smoke" if steps < 1_000_000 else "")
    print(f"Run {run}: seeds {seed_list}, {steps:,} steps each, {MODAL_CPUS} CPUs per seed.")
    results = dict(zip(seed_list, train_seed.map(seed_list, kwargs={"run": run, "steps": steps})))
    print(json.dumps(results, indent=2))
