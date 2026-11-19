"""GPU port stage A, KEY TEST (LAB_NOTES "GPU port stage A"): GPU-trained reach policies in the
ORIGINAL CPU env, with experiments.train_reach.evaluate unchanged (200 episodes, randomized,
deterministic). The weights run as a numpy forward pass (experiments/gpu/numpy_policy.py).

Run:  .venv/bin/python -m experiments.gpu.eval_reach_cpu
Reads config.GPU_POLICY_DIR/seed<N>.npz and seed<N>.json (from Modal), writes results.json there.
Pre-registered pass: success_1cm >= 0.80 and safety stops <= 5 for at least one seed.
"""

import json

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.train_reach import evaluate


def main():
    out = {"variant": "fitted_delta", "seeds": {}}
    for seed in config.GPU_REACH_SEEDS:
        path = config.GPU_POLICY_DIR / f"seed{seed}.npz"
        if not path.exists():
            print(f"seed {seed}: no {path}")
            continue
        cpu = evaluate(NumpyPolicy(path), "fitted_delta")
        train = json.loads((config.GPU_POLICY_DIR / f"seed{seed}.json").read_text())
        passed = cpu["success_1cm"] >= 0.80 and cpu["safety_stops"] <= 5
        out["seeds"][seed] = {"cpu_env": cpu, "gpu_env": train["own_sim"], "timing": train["timing"],
                              "pass": passed}
        print(f"seed {seed}: CPU env {cpu}\n         GPU env {train['own_sim']}\n         pass {passed}",
              flush=True)
    out["key_test_pass"] = any(s["pass"] for s in out["seeds"].values())
    print("KEY TEST:", "PASS" if out["key_test_pass"] else "FAIL")
    (config.GPU_POLICY_DIR / "results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
