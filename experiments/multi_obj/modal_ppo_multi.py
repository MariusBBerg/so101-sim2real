"""Step 7 multi-object RL pickup on Modal A10G (profile wynzi2): ppo_rnn_fast on MultiObjectMJX(impl="warp").

Mirrors experiments/rl_pickup/modal_ppo.py (deploy + spawn; checkpoints on the "so101-gpu" volume, resume after a
preemption) and experiments/multi_obj/modal_bench.py (image, CUDA settings). Settings: config.MULTI_OBJ_PPO.
Evaluation: experiments/multi_obj/multi_eval.py (4 shapes x {clean, empty_start, drop, nudge}).

    MODAL_PROFILE=wynzi2 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/multi_obj/modal_ppo_multi.py
    MP=/opt/homebrew/opt/python@3.11/bin/python3.11
    MODAL_PROFILE=wynzi2 $MP -m experiments.multi_obj.modal_ppo_multi compare            # validation: sft vs ppo_run2
    MODAL_PROFILE=wynzi2 $MP -m experiments.multi_obj.modal_ppo_multi train <run> <warm: sft|ppo_run2> [<settings: 2A|2B>]
    MODAL_PROFILE=wynzi2 $MP -m experiments.multi_obj.modal_ppo_multi fetch <run>
    MODAL_PROFILE=wynzi2 $MP -m experiments.multi_obj.modal_ppo_multi select <run>   # best checkpoint (rule B)
    MODAL_PROFILE=wynzi2 $MP -m experiments.multi_obj.modal_ppo_multi gate <run> <iteration>   # held-out, ONCE

Rules (LAB_NOTES Step 7 pickup PRE-REGISTRATION): the compare and the best checkpoint use the validation seed only;
the gate seed runs once per run (a marker file on the volume refuses a second gate).
"""

import json
import pathlib
import sys

import modal

REMOTE = "/root/robotics"
REPO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path(REMOTE)
GPU = ["A10G", "L4"]
APP = "so101-multi-obj-ppo"
OUT = REPO / "outputs" / "multi_obj"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.12.1", "mujoco==4.0.1", "mujoco-mjx[warp]==4.0.1", "numpy==2.2.6", "scipy==1.18.1")
    .add_local_file(REPO / "config.py", f"{REMOTE}/config.py")
    .add_local_dir(REPO / "sim", f"{REMOTE}/sim", ignore=["**/__pycache__"])
    .add_local_file(REPO / "experiments" / "__init__.py", f"{REMOTE}/experiments/__init__.py")
    .add_local_dir(REPO / "experiments" / "gpu", f"{REMOTE}/experiments/gpu", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "experiments" / "rl_pickup", f"{REMOTE}/experiments/rl_pickup", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "experiments" / "multi_obj", f"{REMOTE}/experiments/multi_obj", ignore=["**/__pycache__"])
    .add_local_file(REPO / "hardware" / "throw_cup" / "geometry.py", f"{REMOTE}/hardware/throw_cup/geometry.py")
    .add_local_dir(REPO / "calibration", f"{REMOTE}/calibration")
    .add_local_file(REPO / "data" / "kinematic_calibration" / "mapping.json",
                    f"{REMOTE}/data/kinematic_calibration/mapping.json")
    .add_local_file(REPO / "policies" / "rl_pickup" / "sensor_model.npz", f"{REMOTE}/policies/rl_pickup/sensor_model.npz")
    .add_local_file(REPO / "policies" / "rl_pickup" / "sft.npz", f"{REMOTE}/policies/rl_pickup/sft.npz")
    .add_local_file(REPO / "policies" / "rl_pickup" / "ppo_run2.npz", f"{REMOTE}/policies/rl_pickup/ppo_run2.npz")
)
app = modal.App(APP, image=image)
volume = modal.Volume.from_name("so101-gpu", create_if_missing=True)


def _setup():
    import os
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"      # Warp allocates outside JAX
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")   # TF32 breaks the rollout/replay log-prob check


def _env_and_eval(seed, per_cell, env_kwargs=None):
    """The training-sized Warp env (its buffers span cfg envs worlds), an evaluator over the same world count and
    the fixed draws of `seed` (evaluated in slices of envs episodes)."""
    import config
    from experiments.multi_obj.multi_eval import make_draws, make_evaluate
    from sim.multi_object_mjx import MultiObjectMJX
    C = config.MULTI_OBJ_PPO
    env = MultiObjectMJX(impl="warp", worlds=C["envs"], **(env_kwargs or {}))
    return env, make_evaluate(env, C["envs"]), (make_draws(env, seed, per_cell), seed)


def _evaluate(evaluate, batch, weights):
    import config
    from experiments.multi_obj.multi_eval import evaluate_batched
    draws, seed = batch
    return evaluate_batched(evaluate, draws, weights, config.MULTI_OBJ_PPO["envs"], seed)


@app.function(gpu=GPU, timeout=3600)
def compare_remote() -> dict:
    """Validation seed: both warm-start candidates, unchanged, on the multi-object eval."""
    _setup()
    import time
    import jax
    import config
    from sim.pickup_rl import load_actor
    C = config.MULTI_OBJ_PPO
    _, evaluate, batch = _env_and_eval(C["val_seed"], C["eval_per_cell"])
    out = {"gpu": jax.devices()[0].device_kind, "seed": C["val_seed"]}
    for name, path in C["warm_starts"].items():
        t0 = time.perf_counter()
        out[name] = _evaluate(evaluate, batch, load_actor(REMOTE / path.relative_to(config.ROOT)))
        out[name]["wall_s"] = time.perf_counter() - t0
    return out


@app.function(gpu=GPU, timeout=3600, volumes={"/vol": volume})
def diag_remote(run: str, iterations: list, holds: list) -> dict:
    """VALIDATION seed only: per-episode outcome / trigger / arm / shape / object size for the warm start (iteration
    0) and saved checkpoints, at several post-seat hold lengths (success = 10 + hold held steps)."""
    _setup()
    import jax
    import jax.numpy as jnp
    import numpy as np
    import config
    from experiments.multi_obj.multi_eval import make_draws, make_evaluate
    from sim.multi_object_mjx import MultiObjectMJX
    from sim.pickup_rl import load_actor
    C = config.MULTI_OBJ_PPO
    volume.reload()
    folder = pathlib.Path("/vol") / run
    meta = json.loads((folder / "run.json").read_text())
    warm = meta["warm"]
    env_kwargs = config.MULTI_OBJ_RUNS[meta["settings"]]["env"] if meta.get("settings") else {}
    actors = {0: load_actor(REMOTE / C["warm_starts"][warm].relative_to(config.ROOT))}
    for it in iterations:
        actors[it] = {k: np.asarray(v) for k, v in np.load(folder / f"actor_it{it:04d}.npz").items()}
    out = {"seed": C["val_seed"], "rows": {}}
    for hold in holds:
        env = MultiObjectMJX(impl="warp", worlds=C["envs"], **{**env_kwargs, "post_seat_hold_steps": hold})
        draws, sev, nudge, shape, arm = make_draws(env, C["val_seed"], C["eval_per_cell"])
        evaluate = make_evaluate(env, C["envs"])
        for it, W in actors.items():
            stats = jax.device_get(evaluate({k: jnp.asarray(v) for k, v in W.items()}, draws, sev, nudge,
                                            jax.random.PRNGKey(C["val_seed"] + 1)))
            out["rows"][f"hold{hold}_it{it}"] = {
                **{k: np.asarray(v).tolist() for k, v in stats.items()},
                "arm": np.asarray(arm).tolist(), "shape": np.asarray(shape).tolist(),
                "extent_max_mm": (np.asarray(draws.object.extents_xyz).max(axis=1) * 1000).tolist(),
                "extent_min_mm": (np.asarray(draws.object.extents_xyz).min(axis=1) * 1000).tolist(),
                "mass_g": (np.asarray(draws.object.mass) * 1000).tolist()}
    return out


@app.function(gpu=GPU, timeout=6 * 3600, volumes={"/vol": volume})
def train_remote(run: str, warm: str, seed: int = 0, settings: str = "") -> dict:
    _setup()
    import io
    import pickle
    import time
    import jax
    import numpy as np
    import config
    from experiments.multi_obj import ppo_rnn_fast
    from experiments.rl_pickup.ppo_rnn import FIXED
    from sim.pickup_rl import load_actor
    C = config.MULTI_OBJ_PPO
    volume.reload()                             # before touching the run folder (Neon audit)
    out = pathlib.Path("/vol") / run
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.pkl"
    meta_path = out / "run.json"
    run_cfg = config.MULTI_OBJ_RUNS[settings] if settings else {"env": {}, "engine": {}}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["warm"] != warm or meta.get("settings", "") != settings:
            raise RuntimeError(f"{run} was started with another warm start or settings")
    else:
        if run_cfg.get("init_run"):
            # A continuation: start from another run's final state (training state, critic, Adam, history), its
            # validation record (same draws, so its numbers carry over unchanged) and its actors (select / gate /
            # diag may pick an earlier checkpoint). Copied BEFORE run.json, so a crash here cannot leave a run.json
            # without a checkpoint (a retry would then train from scratch: Neon review).
            source = pathlib.Path("/vol") / run_cfg["init_run"]
            if json.loads((source / "run.json").read_text())["warm"] != warm:
                raise RuntimeError("the init run used another warm start")
            done = len(json.loads((source / "history.json").read_text()))
            if done != run_cfg["engine"].get("lr_restart_at", done):
                raise RuntimeError(f"the init run has {done} iterations, the LR restart is set elsewhere")
            # A continuation with another env (e.g. a longer hold) must not inherit the source's validation numbers:
            # they were measured under the old env. Its start checkpoint is re-scored below instead.
            names = ("checkpoint.pkl", "val.json", "history.json") if run_cfg.get("copy_val", True) else (
                "checkpoint.pkl", "history.json")
            for f in [source / n for n in names] + sorted(source.glob("actor_it*.npz")):
                (out / f.name).write_bytes(f.read_bytes())
        meta_path.write_text(json.dumps({"warm": warm, "seed": seed, "settings": settings}))
        volume.commit()

    def log(message):
        with open(out / "train.log", "a") as f:
            f.write(time.strftime("%H:%M:%S ") + json.dumps(message, default=float) + "\n")
        volume.commit()

    env, evaluate, batch = _env_and_eval(C["val_seed"], C["eval_per_cell"], run_cfg["env"])
    warm_weights = load_actor(REMOTE / C["warm_starts"][warm].relative_to(config.ROOT))
    val_path = out / "val.json"
    val = json.loads(val_path.read_text()) if val_path.exists() else {}

    def checkpoint(blob, iteration, history):
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.rename(ckpt)                            # never a half-written checkpoint
        (out / "history.json").write_text(json.dumps(history, default=float))
        saved = pickle.loads(blob)
        params = saved["training_state"][1]
        actor = {k: np.asarray(v) for k, v in {**params["pi"]["actor"],
                                               **{k: saved["sft"][k] for k in FIXED}}.items()}
        buffer = io.BytesIO()
        np.savez(buffer, **actor)
        (out / f"actor_it{iteration:04d}.npz").write_bytes(buffer.getvalue())
        t0 = time.perf_counter()
        val[str(iteration)] = _evaluate(evaluate, batch, actor)
        val[str(iteration)]["wall_s"] = time.perf_counter() - t0
        val_path.write_text(json.dumps(val, indent=1))
        v = val[str(iteration)]
        log({"val_iteration": iteration, "score": v["score"], "by_arm": v["success_by_arm"],
             "clean_by_shape": v["clean_by_shape"], "false_handoff_rate": v["false_handoff_rate"],
             "false_by_arm": v["false_handoff_by_arm"], "trigger_in_success": v["trigger_in_success"],
             "overflow_episodes": v["overflow_episodes"], "eval_s": v["wall_s"]})
        volume.commit()

    resume = ckpt.read_bytes() if ckpt.exists() else None
    cfg = {"envs": C["envs"], "chunk_steps": C["chunk_steps"], "iterations": C["iterations"],
           "checkpoint_every": C["checkpoint_every"], **C["engine"], **run_cfg["engine"]}
    if "0" not in val:                          # the warm start itself; also compiles the eval before training
        t0 = time.perf_counter()
        val["0"] = _evaluate(evaluate, batch, warm_weights)
        val["0"]["wall_s"] = time.perf_counter() - t0
        val_path.write_text(json.dumps(val, indent=1))
        log({"val_iteration": 0, "score": val["0"]["score"], "eval_s": val["0"]["wall_s"]})
    start_it = run_cfg["engine"].get("lr_restart_at")
    if run_cfg.get("init_run") and start_it and str(start_it) not in val:   # the start checkpoint under THIS env
        t0 = time.perf_counter()
        val[str(start_it)] = _evaluate(evaluate, batch, load_actor(out / f"actor_it{start_it:04d}.npz"))
        val[str(start_it)]["wall_s"] = time.perf_counter() - t0
        val_path.write_text(json.dumps(val, indent=1))
        log({"val_iteration": start_it, "start_checkpoint": True, "score": val[str(start_it)]["score"],
             "clean_by_shape": val[str(start_it)]["clean_by_shape"],
             "trigger_in_success": val[str(start_it)]["trigger_in_success"]})
    log({"start": run, "warm": warm, "seed": seed, "resume": resume is not None, "cfg": cfg,
         "gpu": jax.devices()[0].device_kind})
    t_last = [time.perf_counter()]

    def on_row(row):
        now = time.perf_counter()
        if row["iteration"] % 10 == 0 or row["iteration"] <= 3:
            log({**row, "wall_s": now - t_last[0]})
        t_last[0] = now

    ppo_rnn_fast.train(env, warm_weights, cfg=cfg, seed=seed, resume=resume, checkpoint=checkpoint, log=on_row)
    return {"run": run, "val": {k: v["score"] for k, v in val.items()}}


@app.function(gpu=GPU, timeout=3600, volumes={"/vol": volume})
def gate_remote(run: str, iteration: int) -> dict:
    """Held-out seed, run once: the chosen checkpoint and the warm start it came from, on the same draws."""
    _setup()
    import jax
    import numpy as np
    import config
    from sim.pickup_rl import load_actor
    C = config.MULTI_OBJ_PPO
    volume.reload()
    folder = pathlib.Path("/vol") / run
    marker = folder / f"gate_{C['gate_seed']}.json"
    if marker.exists():
        raise RuntimeError(f"gate already run for {run}: {marker} (the held-out seed is used once)")
    start = json.loads((folder / "run.json").read_text())
    actor_path = folder / f"actor_it{iteration:04d}.npz"
    settings = start.get("settings", "")
    _, evaluate, batch = _env_and_eval(C["gate_seed"], C["gate_per_cell"],
                                       config.MULTI_OBJ_RUNS[settings]["env"] if settings else None)
    result = {"gpu": jax.devices()[0].device_kind, "seed": C["gate_seed"], "run": run, "iteration": iteration,
              "warm": start["warm"],
              "trained": _evaluate(evaluate, batch, {k: np.asarray(v) for k, v in np.load(actor_path).items()}),
              "warm_start": _evaluate(evaluate, batch,
                                      load_actor(REMOTE / C["warm_starts"][start["warm"]].relative_to(config.ROOT)))}
    if result["trained"]["overflow_episodes"] or result["warm_start"]["overflow_episodes"]:
        raise RuntimeError("Warp overflow during the gate: physics invalid, result not recorded")   # no marker
    marker.write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


def _save(name, result):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with open(path, "x") as f:                  # never overwrite an earlier result
        json.dump(result, f, indent=1)
    print("saved", path)


def _brief(r):
    return {k: r.get(k) for k in ("score", "success_by_arm", "clean_by_shape", "false_handoff_rate",
                                  "false_handoff_by_arm", "trigger_in_success", "fired", "overflow_episodes")}


def compare():
    result = modal.Function.from_name(APP, "compare_remote").remote()
    _save("ppo_multi_compare_3900.json", result)
    for name in ("sft", "ppo_run2"):
        print(name, json.dumps(_brief(result[name]), indent=1))


def train(run, warm, settings=""):
    call = modal.Function.from_name(APP, "train_remote").spawn(run, warm, 0, settings)
    print(f"spawned {run} (warm start {warm}, settings {settings or 'run 1'}): call {call.object_id}")


def fetch(run):
    target = OUT / run
    target.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(run):
        name = pathlib.Path(entry.path).name
        if name.endswith((".log", ".json", ".npz")):          # the large checkpoint.pkl stays on the volume
            with open(target / name, "wb") as f:
                for chunk in volume.read_file(entry.path):
                    f.write(chunk)
            print("fetched", target / name)


def select(run):
    """LAB_NOTES Step 7 B (amended): the highest validation score among checkpoints (iteration > 0) with every clean
    shape >= 80 %, pooled false handoffs <= 5 % of fired and empty_start false handoffs <= 5 % of its episodes; none
    qualifies -> the highest score, flagged. Reads the fetched val.json."""
    val = json.loads((OUT / run / "val.json").read_text())
    rows = {int(k): v for k, v in val.items() if int(k) > 0}
    ok = [i for i, v in rows.items() if min(v["clean_by_shape"].values()) >= 0.80 and v["false_handoff_rate"] <= 0.05
          and v["false_handoff_by_arm"]["empty_start"] <= 0.05]
    pool = ok or list(rows)
    best = max(pool, key=lambda i: (rows[i]["score"], i))
    for i in sorted(rows):
        v = rows[i]
        print(f"it {i:4d} score {v['score']:.3f} clean {[round(x, 2) for x in v['clean_by_shape'].values()]} "
              f"false {v['false_handoff_rate']:.3f} empty_false {v['false_handoff_by_arm']['empty_start']:.3f} "
              f"recall {v['trigger_in_success']:.2f}" + ("  <- qualifies" if i in ok else ""))
    print(f"BEST: iteration {best}" + ("" if ok else "  (FLAGGED: no checkpoint met the rule)"))
    return best


def gate(run, iteration):
    result = modal.Function.from_name(APP, "gate_remote").remote(run, iteration)
    _save(f"ppo_multi_gate_{result['seed']}_{run}_it{iteration:04d}.json", result)
    for name in ("trained", "warm_start"):
        print(name, json.dumps(_brief(result[name]), indent=1))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "compare":
        compare()
    elif command == "train":
        train(args[0], args[1], args[2] if len(args) > 2 else "")
    elif command == "fetch":
        fetch(args[0])
    elif command == "diag":
        result = modal.Function.from_name(APP, "diag_remote").remote(args[0], [int(a) for a in args[1].split(",")],
                                                                     [int(a) for a in args[2].split(",")])
        _save(f"ppo_multi_diag_3900_{args[0]}.json", result)
    elif command == "select":
        select(args[0])
    elif command == "gate":
        gate(args[0], int(args[1]))
    else:
        raise SystemExit(f"unknown command {command}")
