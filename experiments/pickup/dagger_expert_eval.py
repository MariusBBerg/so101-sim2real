"""Step 5c.3: evaluate the state-based DAgger expert (sim/pickup_expert.py) on the teacher's 64 draws. Sim only.

C1 clean: the expert alone from P2. C2 bad student: each step a uniform random action with probability BAD_P, else
the expert's (the expert keeps labelling from wherever that leaves the arm). C3 nudge: at the first step the expert
is in its policy phase, the ball is moved to a free spot 4-8 cm away (at rest), and the knock-away reference moves
with it: the expert must re-approach. Pre-registered in LAB_NOTES 2026-11-22 (the first nudge was an artefact: see
below). noise_s: post-hoc noise sweep.

Run from the repo root:  .venv/bin/python -m experiments.pickup.dagger_expert_eval
"""

import time
from multiprocessing import Pool

import mujoco
import numpy as np

from experiments.pickup.teacher_cpu import CUP, POLICY, SEED, make_job_data

STEPS = {"clean": 300, "bad_student": 300, "nudge": 400, "noise_0.1": 300, "noise_0.3": 300, "noise_0.5": 300}
BAD_P = 0.3
# Pre-registered runs ended an episode when the ball moved > KNOCKED_AWAY_M (all True). That measures "never touch
# the ball", not recovery: post-hoc (after seeing C2 3 %, C3 6 %) C2 / C3 run with False; "pushed" counts those balls.
END_ON_KNOCK = {"clean": True, "bad_student": False, "nudge": False, "noise_0.1": False, "noise_0.3": False,
                "noise_0.5": False}
# The pre-registered nudge teleported the ball 4 cm sideways at the handoff: every one landed INSIDE the cup's
# collision geometry (24 / 24 checked) and the ball was then carried by the cup: an artefact. Now the ball goes to
# the first FREE spot (no overlap except the table) among 8 directions x NUDGE_DISTANCES_M, else the episode is
# counted as "no free spot". noise_s: post-hoc sweep, the expert's action + Gaussian noise of std s (in max-delta
# units, clipped), every step: a less harsh "student" than 30 % uniform random actions.
NUDGE_DISTANCES_M = (0.04, 0.06, 0.08)
WORKERS = 8
_W = {}


def _init(const):
    from sim.pickup_cpu import PickupCPU
    from sim.pickup_expert import PickupExpert
    _W.update(env=PickupCPU(const, CUP), expert=PickupExpert(POLICY, const))


def _nudge_to_free_spot(env, rng):
    """Move the resting ball to the first free table spot (random order of 8 directions x NUDGE_DISTANCES_M);
    the knock-away reference moves with it. True if moved, None if no spot was free."""
    m, d = env.model, env.data
    start = d.qpos[env.ball_q:env.ball_q + 2].copy()
    options = [(a, r) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False) for r in NUDGE_DISTANCES_M]
    for k in rng.permutation(len(options)):
        a, r = options[k]
        d.qpos[env.ball_q:env.ball_q + 2] = start + r * np.array([np.cos(a), np.sin(a)])
        d.qvel[env.ball_v:env.ball_v + 6] = 0
        mujoco.mj_forward(m, d)
        overlap = any(env.ball_geom in (c.geom[0], c.geom[1]) and c.dist < 0
                      and m.geom(c.geom[1] if c.geom[0] == env.ball_geom else c.geom[0]).name != "table"
                      for c in d.contact[:d.ncon])
        if not overlap:
            env.ball0 = d.xpos[env.ball][:2].copy()
            return True
    d.qpos[env.ball_q:env.ball_q + 2] = start
    mujoco.mj_forward(m, d)
    return None


def run(args):
    draw, seed, condition = args
    env, expert = _W["env"], _W["expert"]
    env.reset(draw, seed)
    expert.reset()
    env.end_on_knock = END_ON_KNOCK[condition]
    rng = np.random.default_rng(seed + 10_000)
    nudged, phases, outcome = False, [], "timeout"
    for t in range(STEPS[condition]):
        action, phase, _ = expert.act(env)
        phases.append(phase)
        if condition == "nudge" and phase == "policy" and not nudged:
            nudged = _nudge_to_free_spot(env, rng)
            if nudged is None:
                return {"outcome": "no free spot", "steps": t + 1, "nudged": False, "reapproached": False, "pushed": False}
            action, phase, _ = expert.act(env)
        if condition == "bad_student" and rng.random() < BAD_P:
            action = rng.uniform(-1, 1, 6)
        if condition.startswith("noise_"):
            action = np.clip(action + rng.normal(size=6) * float(condition.split("_")[1]), -1, 1)
        result = env.step(action)
        if result is not None:
            outcome = result
            break
    reapproached = nudged and "approach" in phases[phases.index("policy") + 1:] if "policy" in phases else False
    return {"outcome": outcome, "steps": t + 1, "nudged": nudged, "reapproached": bool(reapproached),
            "pushed": env.knocked}


def run_eval(seed=SEED):
    started = time.time()
    episodes, const = make_job_data(seed=seed)
    print(f"DAgger expert eval: seed={seed}, {len(episodes)} episodes", flush=True)
    with Pool(WORKERS, initializer=_init, initargs=(const,)) as pool:
        for condition in STEPS:
            rows = pool.map(run, [(e, seed + i, condition) for i, e in enumerate(episodes)])
            names = np.array([r["outcome"] for r in rows])
            ok = names == "success"
            extra = f"; ball pushed > knock-away distance in {sum(r['pushed'] for r in rows)}"
            if condition == "nudge":
                extra += f"; nudged {sum(r['nudged'] for r in rows)}, re-approached {sum(r['reapproached'] for r in rows)}"
            print(f"{condition:12s} success {ok.sum()}/{len(ok)} ({ok.mean():.0%}); outcomes "
                  f"{ {n: int((names == n).sum()) for n in set(names)} }; median steps "
                  f"{np.median([r['steps'] for r in rows]):.0f}{extra}", flush=True)
    print(f"total {time.time() - started:.0f} s")


def main():
    run_eval(SEED)


if __name__ == "__main__":
    main()
