"""Step 5c-B.0: does the privileged PickupExpert (pan-held, sim/pickup_expert.py) pick up the ball when the episode
starts at v7_start (+ jitter) instead of P2? Sim only, native MuJoCo fine cup, 64 draws. Gate: >= 90 %.

Same draws as the other 64-episode gates (experiments/pickup/teacher_cpu.make_job_data(seed): ball place, friction,
sag, delay, ...); only the start pose is replaced by v7_start + uniform START_JITTER (sim/pickup_e2e.v7_episodes).

Run from the repo root:  .venv/bin/python -m experiments.pickup.expert_v7_check
"""

import time
from multiprocessing import Pool

import numpy as np

from experiments.pickup.teacher_cpu import CUP, POLICY, make_job_data
from sim.pickup_e2e import v7_episodes

SEED = 900                 # the expert's validation seed (not the student's held-out 2900)
MAX_STEPS = 300
DAGGER_LABELS = False     # True: the 5c-B labelling mode of PickupExpert
WORKERS = 8
_W = {}


def _init(const):
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_expert import PickupExpert
    _W.update(env=PickupCPU(const, CUP), expert=PickupExpert(POLICY, const, dagger_labels=DAGGER_LABELS))


def run(args):
    draw, seed = args
    env, expert = _W["env"], _W["expert"]
    env.reset(draw, seed)
    expert.reset()
    env.end_on_knock = True
    stages, outcome, refused = {}, "timeout", 0
    for t in range(MAX_STEPS):
        action, phase, stage = expert.act(env)
        key = stage or phase
        stages[key] = stages.get(key, 0) + 1
        goal_before = env.goal.copy()
        result = env.step(action)
        if np.allclose(env.goal, goal_before) and np.abs(action).max() > 0.05:
            refused += 1
        if result is not None:
            outcome = result
            break
    return {"outcome": outcome, "steps": t + 1, "stages": stages, "refused": refused}


def main(seed=SEED):
    t0 = time.time()
    draws, const = make_job_data(seed=seed)
    episodes = v7_episodes(draws, seed)
    with Pool(WORKERS, initializer=_init, initargs=(const,)) as pool:
        rows = pool.map(run, [(e, seed + i) for i, e in enumerate(episodes)])
    names = np.array([r["outcome"] for r in rows])
    ok = names == "success"
    print(f"expert from v7_start (seed {seed}, fine cup, dagger_labels={DAGGER_LABELS}): success {ok.sum()}/{len(ok)} ({ok.mean():.0%}); "
          f"outcomes { {n: int((names == n).sum()) for n in set(names)} }; median steps "
          f"{np.median([r['steps'] for r in rows]):.0f}; refused-step episodes {sum(r['refused'] > 0 for r in rows)}; "
          f"{time.time() - t0:.0f} s")
    for i, r in enumerate(rows):
        if r["outcome"] != "success":
            print(f"  ep {i:2d} {r['outcome']:12s} steps {r['steps']:3d} refused {r['refused']:3d} {r['stages']}")


if __name__ == "__main__":
    main()
