"""The equivalence check of experiments/gpu/reach_equivalence.py with Warp (float32, GPU).

The CPU reference is computed locally (it needs the CPU env and SB3), replayed with Warp on
Modal, and scored locally with the same pre-registered rule:
    .venv/bin/python -m experiments.gpu.warp_equivalence prepare
    modal run experiments/gpu/modal_reach.py::equivalence
    .venv/bin/python -m experiments.gpu.warp_equivalence score
Files: outputs/gpu_eq_reference.pkl, outputs/gpu_eq_warp_rollouts.pkl, outputs/gpu_equivalence_warp.json
"""

import json
import pickle
import sys

import config
from experiments.gpu import reach_equivalence as eq

REFERENCE = config.ROOT / "outputs" / "gpu_eq_reference.pkl"
ROLLOUTS = config.ROOT / "outputs" / "gpu_eq_warp_rollouts.pkl"


def prepare():
    reference = {name: eq.cpu_reference(base) for name, base in eq.SEED_SETS.items()}
    REFERENCE.parent.mkdir(exist_ok=True)
    REFERENCE.write_bytes(pickle.dumps(reference))
    print(f"Wrote {REFERENCE}")


def replay(reference_bytes, impl="warp"):
    """Runs on the GPU: MJX rollouts for every seed set."""
    from experiments.gpu.train_reach_gpu import make_env
    reference = pickle.loads(reference_bytes)
    out = {}
    for name, (episodes, _) in reference.items():
        out[name] = eq.mjx_rollouts(make_env(impl, len(episodes)), episodes)
    return pickle.dumps(out)


def score():
    reference = pickle.loads(REFERENCE.read_bytes())
    rollouts = pickle.loads(ROLLOUTS.read_bytes())
    results = {}
    for name, (episodes, census) in reference.items():
        rows = eq.compare(episodes, rollouts[name])
        checks = eq.verdict(rows)
        checks.update(census)
        results[name] = {"checks": checks, "episodes": rows}
        print(name, json.dumps(checks, indent=2))
    out = config.ROOT / "outputs" / "gpu_equivalence_warp.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()
