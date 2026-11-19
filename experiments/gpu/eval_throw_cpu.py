"""GPU port stage B2: THE GATE. Each GPU-trained throw policy in the CPU env (sim/throw_env.py v4),
seat cup, FINE cup, randomized; 300 fixed targets uniform over config.THROW_RL_TARGET_X (27-39 cm from
the base edge); numpy forward pass, deterministic (the mean, clipped). Pre-registered in LAB_NOTES
"Throw RL on the GPU (stage B2) PRE-REGISTRATION + env v4"; the criteria below are copied from it:
  (a) >= 80 % of episodes land as real throws, and the landing-vs-target slope is 0.8-1.2;
  (b) targets 31-35 cm: >= 80 % of their episodes within 3 cm;
  (c) each edge range, 27-31 and 35-39 cm: >= 50 % within 3 cm;
  (d) safety failures (clearance, tray_clearance, near_mount, touched_arm) <= 5 %.
GO (sim) if >= 2 of 3 seeds pass all four.
"Within 3 cm" = outcome "landed" (a real throw) and the env's distance (ruler frame, 2-D) <= 3 cm.
The slope: least squares of landing x on target x over the real throws.

Run:  .venv/bin/python -m experiments.gpu.eval_throw_cpu [seeds]   (default config.GPU_THROW_SEEDS)
Fixed episodes: notes/gpu_throw_gate_targets.json (created on the first run, then reused).
Results: policies/gpu_throw/gate.json
"""

import json
import multiprocessing as mp
import sys
import warnings

import numpy as np

import config

warnings.filterwarnings("ignore", message=".*coplanar face.*")
TARGETS_FILE = config.ROOT / "notes" / "gpu_throw_gate_targets.json"
EDGE = config.THROW_F3_EDGE_X
SAFETY = ("clearance", "tray_clearance", "near_mount", "touched_arm")
WORKERS = 11
BINS_CM = np.arange(27, 40, 2)    # 27-29, ..., 37-39


def gate_episodes():
    """[(episode seed, target x ruler frame)] x 300: fixed; written once."""
    if TARGETS_FILE.exists():
        return [tuple(e) for e in json.loads(TARGETS_FILE.read_text())["episodes"]]
    rng = np.random.default_rng(config.GPU_THROW_GATE_SEED)
    lo, hi = config.THROW_RL_TARGET_X
    targets = rng.uniform(lo, hi, config.GPU_THROW_GATE_EPISODES)
    episodes = [(config.GPU_THROW_GATE_SEED + i, float(t)) for i, t in enumerate(targets)]
    TARGETS_FILE.write_text(json.dumps({"target_x_range": [lo, hi], "edge_x": EDGE, "episodes": episodes}, indent=0))
    return episodes


def _run(args):
    from experiments.gpu.numpy_policy import NumpyPolicy
    from sim.throw_env import ThrowEnv
    path, episodes = args
    policy = NumpyPolicy(path)
    env = ThrowEnv(seat="cup", randomize=True, cup_collision="fine")
    rows = []
    for seed, target in episodes:
        obs, _ = env.reset(seed=seed, options={"target_x": target})
        done = False
        while not done:
            action = np.append(np.clip(policy.mean(obs), -1, 1), 0.0)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        rows.append({"seed": seed, "target_x": target, "outcome": info["outcome"],
                     "distance": float(info["distance"]) if "distance" in info else None,
                     "landing_x": float(info["landing"][0]) if "landing" in info else None})
    return rows


def evaluate(path):
    episodes = gate_episodes()
    parts = [(str(path), episodes[i::WORKERS]) for i in range(WORKERS)]
    with mp.Pool(WORKERS) as pool:
        rows = sorted((r for part in pool.map(_run, parts) for r in part), key=lambda r: r["seed"])
    return rows, criteria(rows)


def criteria(rows):
    cm = lambda x: (x - EDGE) * 100
    throw = [r for r in rows if r["outcome"] == "landed"]
    hit = lambda r: r["outcome"] == "landed" and r["distance"] <= 0.03
    share = lambda rs: float(np.mean([hit(r) for r in rs])) if rs else float("nan")
    middle = [r for r in rows if 31 <= cm(r["target_x"]) < 35]
    low = [r for r in rows if cm(r["target_x"]) < 31]
    high = [r for r in rows if cm(r["target_x"]) >= 35]
    slope = float(np.polyfit([r["target_x"] for r in throw], [r["landing_x"] for r in throw], 1)[0]) \
        if len(throw) > 2 else float("nan")
    out = {
        "episodes": len(rows),
        "throw_share": len(throw) / len(rows), "slope": slope,
        "within_3cm_all": share(rows), "middle_31_35": share(middle),
        "edge_27_31": share(low), "edge_35_39": share(high),
        "safety_failures": float(np.mean([r["outcome"] in SAFETY for r in rows])),
        "median_distance_cm_throws": float(np.median([r["distance"] for r in throw]) * 100) if throw else None,
        "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})},
    }
    out["a"] = out["throw_share"] >= 0.80 and 0.8 <= slope <= 1.2
    out["b"] = out["middle_31_35"] >= 0.80
    out["c"] = out["edge_27_31"] >= 0.50 and out["edge_35_39"] >= 0.50
    out["d"] = out["safety_failures"] <= 0.05
    out["pass"] = bool(out["a"] and out["b"] and out["c"] and out["d"])
    bins = []
    for lo in BINS_CM[:-1]:
        b = [r for r in rows if lo <= cm(r["target_x"]) < lo + 2]
        bins.append({"bin_cm": f"{lo}-{lo + 2}", "episodes": len(b),
                     "throws": sum(r["outcome"] == "landed" for r in b), "within_3cm": sum(hit(r) for r in b)})
    out["bins"] = bins
    return out


def main(seeds=config.GPU_THROW_SEEDS):
    results = {}
    for seed in seeds:
        path = config.GPU_THROW_POLICY_DIR / f"seed{seed}.npz"
        rows, c = evaluate(path)
        results[seed] = {"criteria": c, "episodes": rows}
        print(seed, json.dumps({k: v for k, v in c.items() if k != "bins"}, default=float), flush=True)
        for b in c["bins"]:
            print("   ", b)
    passed = sum(results[s]["criteria"]["pass"] for s in seeds)
    verdict = {"seeds_passing": passed, "GO": passed >= 2}
    print(verdict)
    out = config.GPU_THROW_POLICY_DIR / "gate.json"
    out.write_text(json.dumps({"verdict": verdict, **{str(k): v for k, v in results.items()}}, indent=1, default=float))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(tuple(int(s) for s in sys.argv[1].split(",")) if len(sys.argv) > 1 else config.GPU_THROW_SEEDS)
