"""Step 6 Stage 2 on Modal (profile wynzi2): asymmetric recurrent PPO (experiments/rl_pickup/ppo_rnn.py) on Warp.

App "so101-rl-pickup", volume "so101-gpu" (created on first use). Deploy once, then spawn (a `modal run` dies when the
Mac sleeps):
    MODAL_PROFILE=wynzi2 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/rl_pickup/modal_ppo.py
    MP=/opt/homebrew/opt/python@3.11/bin/python3.11       # the Modal CLI's Python (has modal; .venv does not)
    MODAL_PROFILE=wynzi2 $MP -m experiments.rl_pickup.modal_ppo bench 3    # 3 iterations: compile, steps/s, buffers
    MODAL_PROFILE=wynzi2 $MP -m experiments.rl_pickup.modal_ppo train 0 <run name> <settings key>   # detached;
        settings key = config.RL_PICKUP_RUNS (1 = base; 2 = run 2: starts from run 1's checkpoint on the volume)
    MODAL_PROFILE=wynzi2 $MP -m experiments.rl_pickup.modal_ppo fetch <run>
A preempted container restarts the function; train_remote resumes from the run's last checkpoint on the volume.
Budget (user, 2026-11-23): 3 PPO runs, then re-decide. bench does not count as a run.
"""

import json
import pathlib
import sys

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
GPU = ["A10G", "L4"]
APP = "so101-rl-pickup"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.12.1", "mujoco==4.0.1", "mujoco-mjx[warp]==4.0.1",
                 "numpy==2.2.6", "scipy==1.18.1")
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_dir(REPO / "sim", f"{REMOTE}/sim", ignore=["**/__pycache__"])
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_dir(REPO / "experiments" / "gpu", f"{REMOTE}/experiments/gpu", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "experiments" / "rl_pickup", f"{REMOTE}/experiments/rl_pickup", ignore=["**/__pycache__"])
    .add_local_file(REPO / "hardware" / "throw_cup" / "geometry.py", f"{REMOTE}/hardware/throw_cup/geometry.py")
    .add_local_dir(REPO / "calibration", f"{REMOTE}/calibration")
    .add_local_file(REPO / "data" / "kinematic_calibration" / "mapping.json",
                    f"{REMOTE}/data/kinematic_calibration/mapping.json")
    .add_local_file(REPO / "outputs" / "pickup_pinched_pool.npz", f"{REMOTE}/outputs/pickup_pinched_pool.npz")
    .add_local_file(REPO / "outputs" / "pickup_approached_pool.npz", f"{REMOTE}/outputs/pickup_approached_pool.npz")
    .add_local_file(REPO / "policies" / "rl_pickup" / "sensor_model.npz", f"{REMOTE}/policies/rl_pickup/sensor_model.npz")
    .add_local_file(REPO / "policies" / "rl_pickup" / "sensor_model_run3.npz", f"{REMOTE}/policies/rl_pickup/sensor_model_run3.npz")
    .add_local_file(REPO / "policies" / "rl_pickup" / "sft.npz", f"{REMOTE}/policies/rl_pickup/sft.npz")
    .add_local_file(REPO / "outputs" / "rl_pickup" / "val3900_draws.npz",
                    f"{REMOTE}/outputs/rl_pickup/val3900_draws.npz")
)
app = modal.App(APP, image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


def _setup():
    import os
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"   # Warp allocates outside JAX
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")


def _build(n_envs, nudge_quarters=False, env_cfg=None):
    """(env, sft weights, eval episodes (seed 3900's 64 draws x n_envs / 64), eval severities, eval nudge flags).
    Without nudge_quarters: clean / moderate halves, no nudges (run 1). With: {clean, moderate} x {none, nudge}."""
    import jax.numpy as jnp
    import numpy as np
    import config
    from sim import sensor_model as SM
    from sim.pickup_rl import load_actor
    from sim.pickup_rl_mjx import PickupRLMJX, episodes_from_draws
    cfg = env_cfg or {}
    kw = {}
    for k in ("success_steps", "drop_p", "drop_cup_z_m", "hold_still_coef", "zone_angle_deg"):
        if k in cfg:
            kw[k] = cfg[k]
    if cfg.get("sensor_model"):
        kw["sensor_params"] = SM.load_params(config.POLICY_DIR / "rl_pickup" / cfg["sensor_model"])
    env = PickupRLMJX(impl="warp", steps=config.RL_PICKUP_PPO["episode_steps"],
                      naconmax=config.PICKUP_WARP_CONTACTS_PER_ENV * n_envs, njmax=config.PICKUP_WARP_NJMAX,
                      naccdmax=config.PICKUP_WARP_CCD_PER_ENV * n_envs, **kw)
    draws = list(np.load(config.ROOT / "outputs" / "rl_pickup" / "val3900_draws.npz", allow_pickle=True)["draws"])
    tiled = [draws[i % len(draws)] for i in range(n_envs)]
    if nudge_quarters:
        sev = jnp.asarray([0 if i % 4 < 2 else 1 for i in range(n_envs)], jnp.int32)
        nudge = jnp.asarray([i % 2 == 1 for i in range(n_envs)])
    else:
        sev = jnp.asarray([0 if i < n_envs // 2 else 1 for i in range(n_envs)], jnp.int32)
        nudge = None
    return env, load_actor(config.POLICY_DIR / "rl_pickup" / "sft.npz"), episodes_from_draws(tiled), sev, nudge


@app.function(gpu=GPU, timeout=3600, volumes={"/vol": volume})
def bench_remote(iterations: int) -> dict:
    _setup()
    import jax
    import config
    from experiments.rl_pickup import ppo_rnn
    T = config.RL_PICKUP_PPO
    # Iteration 1: rollout + critic warm-up + eval; 2: update_ppo compiles (240-step BPTT); 3: steady-state PPO.
    T.update(eval_every=1, critic_warmup_max=1)
    env, sft, eval_eps, eval_sev, _ = _build(T["envs"])
    lines = []
    _, _, _, history = ppo_rnn.train(env, sft, seed=0, iterations=iterations, eval_episodes=eval_eps,
                                     eval_sev=eval_sev, log=lines.append)
    walls = [h["wall_s"] for h in history]
    return {"gpu": jax.devices()[0].device_kind, "log": lines, "wall_s": walls,
            "steps_per_iteration": T["envs"] * T["episode_steps"]}


@app.function(gpu=GPU, timeout=24 * 3600, volumes={"/vol": volume})
def train_remote(seed: int, run: str, settings: int = 1) -> dict:
    _setup()
    import io
    import time
    import jax
    import numpy as np
    import config
    from experiments.rl_pickup import ppo_rnn
    out = pathlib.Path("/vol") / run
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.pkl"

    def log(message):
        with open(out / "train.log", "a") as f:
            f.write(time.strftime("%H:%M:%S ") + f"[{jax.devices()[0].device_kind}] {message}\n")
        volume.commit()

    def checkpoint(blob, iteration, history):
        import pickle
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.rename(ckpt)                            # never a half-written checkpoint
        (out / "history.json").write_text(json.dumps(history))
        buffer = io.BytesIO()
        np.savez(buffer, **pickle.loads(blob)["actor"])
        (out / f"actor_it{iteration:04d}.npz").write_bytes(buffer.getvalue())
        volume.commit()

    volume.reload()
    T = config.RL_PICKUP_PPO
    T.update(config.RL_PICKUP_RUNS[settings])
    resume = ckpt.read_bytes() if ckpt.exists() else None
    init = None
    if resume is None and T.get("init_run"):
        init = (pathlib.Path("/vol") / T["init_run"] / "checkpoint.pkl").read_bytes()
    env, sft, eval_eps, eval_sev, eval_nudge = _build(T["envs"], nudge_quarters=T.get("eval_nudge", False), env_cfg=T)
    log(f"settings {settings}: {config.RL_PICKUP_RUNS[settings]}")
    _, _, _, history = ppo_rnn.train(env, sft, seed=seed, eval_episodes=eval_eps, eval_sev=eval_sev,
                                     eval_nudge=eval_nudge, log=log, checkpoint=checkpoint, resume=resume, init=init)
    return {"run": run, "last": history[-1]}


def bench(iterations=3):
    result = modal.Function.from_name(APP, "bench_remote").remote(iterations)
    print("\n".join(result.pop("log")))
    print(json.dumps(result, indent=2, default=float))
    (REPO / "outputs" / "rl_pickup" / "ppo_bench.json").write_text(json.dumps(result, indent=2, default=float))


def train(seed, run=None, settings=1):
    import time
    run = run or time.strftime("rl_pickup_%Y%m%d_%H%M%S")
    call = modal.Function.from_name(APP, "train_remote").spawn(seed, run, settings)
    print(f"spawned {run} seed {seed} settings {settings}: call {call.object_id}")


def fetch(run):
    target = REPO / "outputs" / "rl_pickup" / run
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
        train(int(args[0]), args[1] if len(args) > 1 else None, int(args[2]) if len(args) > 2 else 1)
    elif command == "fetch":
        fetch(args[0])
    else:
        raise SystemExit(f"unknown command {command}")
