"""Exp 9: frozen per-target sim forecast for the real eval (experiments/reach_real.py).

Same 20 targets, same 4 controllers, same start (the ready pose, held 0.5 s), deterministic.
Sims, all without randomization:
  stock      Menagerie actuators
  v2         servo model v2 (the fitted sim)
  v2_lag20   v2, but the speed in the observation is 20 ms old. The real speed register lags
             the true speed by 18-20 ms (review of exp 11 batch 2 logs); the env feeds the
             policy instantaneous qvel. Only the policies read speed; the oracle and the
             reference use positions only, so for them v2_lag20 = v2.

Run from the repo root:  .venv/bin/python -m experiments.reach_forecast
Output: data/reach_real_forecast.json (frozen: refuses to overwrite).
"""

import collections
import hashlib
import json

import numpy as np
from stable_baselines3 import PPO

import config
from experiments.reach_real import CONTROLLERS, POLICY_OF
from sim.reach_env import ReachEnv, eval_targets
from sim.reach_reference import Reference

OUT = config.DATA_DIR / "reach_real_forecast.json"
SPEED_LAG_S = 0.020
SIMS = {"stock": ("stock", 0.0), "v2": ("fitted", 0.0), "v2_lag20": ("fitted", SPEED_LAG_S)}


class LaggedSpeedEnv(ReachEnv):
    """ReachEnv whose observed speeds are lag_s old (positions stay current)."""

    def __init__(self, lag_s, **kwargs):
        super().__init__(**kwargs)
        self.lag_ticks = round(lag_s / self.model.opt.timestep)
        self.qvel_log = collections.deque(maxlen=self.lag_ticks + 1)

    def _run(self, goal6, physics_steps):
        for _ in range(physics_steps):  # tick by tick (no randomization: no goal hold to keep)
            super()._run(goal6, 1)
            self.qvel_log.append(self.data.qvel[:4].copy())

    def _observation(self):
        obs = super()._observation()
        if self.lag_ticks:
            obs[4:8] = self.qvel_log[0] / 3.0  # oldest entry = lag_ticks ticks ago
        return obs


def run(env, name, target, policies):
    obs, _ = env.reset(seed=0, options={"start": np.radians(config.REACH_READY_POSE), "target": target})
    if name in POLICY_OF:
        policy = policies[name]
        act = lambda o: policy.predict(o, deterministic=True)[0]
    else:
        reference = Reference(env, 0.0 if name == "oracle" else config.REACH_REFERENCE_GAIN)
        reference.reset(target, obs[:4])
        act = lambda o: reference.act(o[:4])
    distances = []
    while True:
        obs, _, terminated, truncated, info = env.step(act(obs))
        distances.append(info["distance"])
        if terminated or truncated:
            break
    scored = distances[env.success_from_step - 1:]  # steps 30..60
    stop = bool(info["safety_stop"])
    return {"success": (not stop) and max(scored) <= config.REACH_SUCCESS_M,
            "success_2cm": (not stop) and max(scored) <= 0.02, "safety_stop": stop,
            "stop_step": len(distances) if stop else None,
            "max_distance_1_2s_m": None if stop else max(scored), "final_distance_m": distances[-1]}


def main():
    if OUT.exists():
        raise RuntimeError(f"{OUT} exists: the forecast is frozen")
    targets = eval_targets(config.REACH_REAL_TARGETS, config.REACH_EVAL_SEED)
    policies, info = {}, {}
    for name, variant in POLICY_OF.items():
        seed = json.loads((config.POLICY_DIR / variant / "results.json").read_text())["selected_seed"]
        path = config.POLICY_DIR / variant / f"seed{seed}.zip"
        policies[name] = PPO.load(path, device="cpu")
        info[name] = {"policy": str(path.relative_to(config.ROOT)),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    envs = {sim: LaggedSpeedEnv(lag, actuator=actuator, randomize=False, action="delta")
            for sim, (actuator, lag) in SIMS.items()}
    trials = {}
    for i, target in enumerate(targets):
        for name in CONTROLLERS:
            trials[f"{i}/{name}"] = {sim: run(env, name, target, policies) for sim, env in envs.items()}
    out = {"targets_m": [t.tolist() for t in targets], "controllers": info, "speed_lag_s": SPEED_LAG_S,
           "sims": list(SIMS), "trials": trials}
    OUT.write_text(json.dumps(out, indent=1))

    print(f"{'controller':>10} | " + " | ".join(f"{s:>16}" for s in SIMS) + "   (1 cm / 2 cm / stops, of 20)")
    for name in CONTROLLERS:
        cells = []
        for sim in SIMS:
            rows = [trials[f"{i}/{name}"][sim] for i in range(len(targets))]
            cells.append(f"{sum(r['success'] for r in rows):>4} /{sum(r['success_2cm'] for r in rows):>3} /"
                         f"{sum(r['safety_stop'] for r in rows):>3}   ")
        print(f"{name:>10} | " + " | ".join(f"{c:>16}" for c in cells))
    print("Per target, 1 cm success (stock, v2, v2_lag20):")
    for i in range(len(targets)):
        print(f"  {i:2d} " + "  ".join(
            f"{n}:" + "".join("Y" if trials[f'{i}/{n}'][s]["success"] else ("S" if trials[f'{i}/{n}'][s]["safety_stop"] else ".")
                              for s in SIMS) for n in CONTROLLERS))
    print("Written", OUT)


if __name__ == "__main__":
    main()
