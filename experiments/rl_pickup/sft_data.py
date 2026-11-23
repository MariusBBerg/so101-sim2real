"""Step 6 Stage 1: SFT data. Privileged PickupExpert(dagger_labels=True) episodes, the actor's inputs from the
simulated sensors (sim/sensor_model.py, per-episode severity clean 30 % / moderate 40 % / harsh 30 %). No rendering.

v7_start + jitter (sim/pickup_e2e.sample_v7_draw), native MuJoCo FINE cup, the env's full randomization (friction,
servo, torque, delay, hidden lift sag). Expert modes as 5c-B round 0: clean 55 % / action noise 25 % (sigma 0.1-0.3,
the label stays the clean action) / lateral 3-5 cm nudge at the first descend step 20 %.
Labels: the expert's action clipped to [-1, 1] and done (sim/pickup_e2e.done_label).
Seeds: 180 000 + 100 * shard (disjoint from the calibration 170 000+, evaluation 900 / 1900 / 2900 / 3900 / 4900).
Output: outputs/rl_pickup/sft/shard_<k>.npz.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.sft_data
"""

import math
import multiprocessing as mp
import time
import warnings

import numpy as np

import config
from experiments.pickup.perception_data import build_const

warnings.filterwarnings("ignore", message=".*coplanar face.*")

EPISODES = 2000
EPISODES_PER_SHARD = 20
SEED = 180_000
MAX_STEPS = 300
MODE_P = (0.55, 0.25, 0.20)
WORKERS = 10
OUT = config.ROOT / "outputs" / "rl_pickup" / "sft"
POLICY = str(config.ROOT / "policies" / "gpu_pickup" / "run8_final.pkl")
_W = {}


def _init(const):
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_expert import PickupExpert
    from sim.pickup_rl import ActorInputs
    from sim.sensor_model import SensorNP
    env = PickupCPU(const, "fine")
    _W.update(const=const, env=env, expert=PickupExpert(POLICY, const, dagger_labels=True),
              inputs=ActorInputs(env.model, const["rest"]), sensor=SensorNP())


def run_episode(rng, draw, seed):
    from experiments.pickup.e2e_data import _nudge_sideways
    from sim.pickup_e2e import done_label
    from sim.pickup_rl import c920_vec, sensor_truth
    env, expert, inputs, sensor, const = _W["env"], _W["expert"], _W["inputs"], _W["sensor"], _W["const"]
    env.reset(draw, seed)
    expert.reset()
    env.end_on_knock = False
    sensor.reset(rng)
    mode = rng.choice(["clean", "noise", "nudge"], p=list(MODE_P))
    noise_sigma = rng.uniform(0.1, 0.3)
    nudged = False
    obs, act, done, stage_i = [], [], [], []
    outcome = "timeout"
    for t in range(MAX_STEPS):
        (rel, p), c = sensor.step(*sensor_truth(env, const))
        obs.append(inputs(rel, p, c920_vec(*c), env.encoders(), env.data.qvel[:6], env.goal))
        a_exp, phase, stage = expert.act(env)
        in_cup, _, tilt, height = env.ball_in_cup()
        act.append(np.clip(a_exp, -1, 1))
        done.append(done_label(in_cup, height, tilt, env.goal[5]))
        stage_i.append(("hover", "descend", "close", "retreat").index(stage) if stage in (
            "hover", "descend", "close", "retreat") else 4)
        action = a_exp
        if mode == "noise":
            action = np.clip(a_exp + rng.normal(size=6) * noise_sigma, -1, 1)
        if mode == "nudge" and not nudged and stage == "descend":
            _nudge_sideways(env, rng)
            nudged = True
        if env.step(action) == "success":
            outcome = "success"
            break
    return {"obs": np.array(obs, np.float32), "action": np.array(act, np.float32), "done": np.array(done, np.uint8),
            "stage": np.array(stage_i, np.int8)}, {"outcome": outcome, "mode": str(mode), "sev": sensor.sev,
                                                   "steps": t + 1}


def _shard(k):
    path = OUT / f"shard_{k:04d}.npz"
    if path.exists():
        d = np.load(path)
        return str(path), [{"outcome": "success" if s else "timeout", "mode": str(m), "sev": int(v), "steps": int(n)}
                           for s, m, v, n in zip(d["ep_success"], d["ep_mode"], d["ep_sev"], d["ep_lengths"])]
    from sim.pickup_e2e import sample_v7_draw
    seed = SEED + 100 * k
    rng = np.random.default_rng(seed)
    eps, infos = [], []
    for e in range(EPISODES_PER_SHARD):
        rec, info = run_episode(rng, sample_v7_draw(rng, _W["const"]), seed + e)
        eps.append(rec)
        infos.append(info)
    arrays = {key: np.concatenate([r[key] for r in eps]) for key in ("obs", "action", "done", "stage")}
    arrays.update(ep_lengths=np.array([len(r["obs"]) for r in eps]),
                  ep_success=np.array([i["outcome"] == "success" for i in infos]),
                  ep_mode=np.array([i["mode"] for i in infos]), ep_sev=np.array([i["sev"] for i in infos]))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.rename(path)
    return str(path), infos


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    const = build_const()
    n = math.ceil(EPISODES / EPISODES_PER_SHARD)
    print(f"SFT data: {n} shards x {EPISODES_PER_SHARD} episodes, {WORKERS} workers -> {OUT}", flush=True)
    infos = []
    with mp.get_context("spawn").Pool(WORKERS, initializer=_init, initargs=(const,), maxtasksperchild=10) as pool:
        for i, (path, inf) in enumerate(pool.imap_unordered(_shard, range(n)), 1):
            infos += inf
            if i % 10 == 0 or i == n:
                print(f"  {i}/{n} shards, {time.time() - t0:.0f} s, success "
                      f"{sum(x['outcome'] == 'success' for x in infos)}/{len(infos)}, steps "
                      f"{sum(x['steps'] for x in infos)}", flush=True)
    for key, values in (("mode", ("clean", "noise", "nudge")), ("sev", (0, 1, 2))):
        for v in values:
            sub = [x for x in infos if x[key] == v]
            print(f"  {key} {v}: success {sum(x['outcome'] == 'success' for x in sub)}/{len(sub)}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
