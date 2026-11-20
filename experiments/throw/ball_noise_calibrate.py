"""Calibrate ThrowEnv's ball noise on the real-arm policy (seed 2), sim only.

Real session 1 (LAB_NOTES 2026-11-20): 4 hits / 8 throws. Hits tight (0.5-1.5 cm from the sim
replay), misses = early roll-outs landing 5-18 cm short. The noise is "realistic" if seed 2 under
it fails ~30-70 % of the time AND mostly short (bimodal), not by spreading every landing.
Session 1 is fit data here; the next real session is the test.

Run from the repo root:  .venv/bin/python -m experiments.throw.ball_noise_calibrate
Output: outputs/ball_noise_calibration.json and a table.
Episodes: seeds BALL_NOISE_SEED.., targets uniform over the trained range (env reset), the usual
training randomization on, same seeds for every noise level (noise is drawn last, so targets,
seats and frictions are identical across levels).
"""

import json
from multiprocessing import Pool

import numpy as np

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.rl_real_plan import POLICY
from sim.throw_env import ThrowEnv

EPISODES = 80
SEED = 80_000            # not the gate's (70000..) nor training's
TILT_DEG = 5.0
PUSH_MS = 20
PUSH_G = (0.0, 0.1, 0.125, 0.15, 0.175, 0.2, 0.3, 0.5)
HIT_M, SHORT_M = 0.03, 0.03


def run(push_g):
    noise = {"tilt_deg": TILT_DEG, "push_g": push_g, "push_ms": PUSH_MS}
    env = ThrowEnv(seat="cup", randomize=True, cup_collision="fine", ball_noise=noise)
    policy = NumpyPolicy(POLICY)
    rows = []
    for i in range(EPISODES):
        obs, info = env.reset(seed=SEED + i)
        while True:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, out = env.step(np.r_[action, 0.0])
            if done:
                break
        row = {"seed": SEED + i, "target_x": float(info["target"][0]), "outcome": out["outcome"],
               "left_seat_ms": env.left_seat_tick, "tilt_deg": env.noise_draw["tilt_deg"]}
        if "landing" in out:
            row["dx_m"] = float(out["landing"][0] - info["target"][0])
            row["distance_m"] = float(out["distance"])
        rows.append(row)
    return push_g, rows


def summary(rows, base):
    hits = [r for r in rows if r.get("distance_m", 1) <= HIT_M and r["outcome"] == "landed"]
    short = [r for r in rows if r not in hits and (r.get("dx_m", 0) < -SHORT_M or r["outcome"] in ("drop", "hit_tray"))]
    other = [r for r in rows if r not in hits and r not in short]
    early = [r["left_seat_ms"] - b["left_seat_ms"] for r, b in zip(rows, base)
             if r in short and r["left_seat_ms"] and b["left_seat_ms"]]
    return {"hit": len(hits) / len(rows), "short_miss": len(short) / len(rows), "other_miss": len(other) / len(rows),
            "hit_median_cm": 100 * float(np.median([r["distance_m"] for r in hits])) if hits else None,
            "short_median_cm": 100 * float(np.median([r["dx_m"] for r in short if "dx_m" in r])) if any("dx_m" in r for r in short) else None,
            "short_left_seat_earlier_ms": float(-np.median(early)) if early else None,
            "other_outcomes": sorted({r["outcome"] for r in other})}


def main():
    with Pool(len(PUSH_G)) as pool:
        results = dict(pool.map(run, PUSH_G))
    base = results[0.0]
    table = {}
    print(f"seed 2, {EPISODES} episodes per level, tilt +-{TILT_DEG} deg, pushes every {PUSH_MS} ms")
    print(" push_g  hit   short  other  hits med cm  short med cm  short leaves earlier ms")
    for g in PUSH_G:
        s = summary(results[g], base)
        table[str(g)] = {"summary": s, "episodes": results[g]}
        fmt = lambda v, f: "-" if v is None else format(v, f)
        print(f"  {g:4.2f}  {s['hit']:4.0%}  {s['short_miss']:4.0%}  {s['other_miss']:4.0%}   "
              f"{fmt(s['hit_median_cm'], '5.2f')}        {fmt(s['short_median_cm'], '6.1f')}        "
              f"{fmt(s['short_left_seat_earlier_ms'], '5.0f')}   {s['other_outcomes'] or ''}")
    out = config.ROOT / "outputs" / "ball_noise_calibration.json"
    out.write_text(json.dumps({"tilt_deg": TILT_DEG, "push_ms": PUSH_MS, "levels": table}))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
