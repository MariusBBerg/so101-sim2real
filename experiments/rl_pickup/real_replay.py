"""Step 6 (descriptive, pre-registered in LAB_NOTES 2026-11-23): feed the actor the recorded inputs of the real 5c-A
attempts in data/pickup_5ca_real/20261122_232456/, open loop, and look at its actions where wrist.pt misbehaved.

Inputs per step: encoders = the logged positions (counts -> calibrated angles), qvel = their finite difference,
goal = the logged goal (5c-A's, not the actor's), wrist = the logged raw wrist.pt output (mm, p). The traces have no
per-step C920 output: c920.pt is run once on the trial's saved v7_start frame and fed as a frame at k = 0 that then
ages. The attempts start at P2 (5c-A's start), not v7_start: out of the actor's training distribution.
Criteria (descriptive): at the phantom frames (trial05_a1 k123-125) and in policy-phase dropout runs (p < 0.5),
|arm actions 2-4| <= 0.5; and where 5c-A's own in_cup flag says seated, the jaw action > -0.3 (not closing).
Weak: another controller's states, no closed loop, no C920 stream.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.real_replay
"""

import glob
import json
import warnings

import cv2
import numpy as np

import config

warnings.filterwarnings("ignore", message=".*xFormers.*")

RUN = config.DATA_DIR / "pickup_5ca_real" / "20261122_232456"
ACTOR = config.POLICY_DIR / "rl_pickup" / "sft.npz"
PHANTOM = {"trial05_a1": (123, 124, 125)}
DT = 1.0 / 30.0


def main(actor=ACTOR):
    from experiments.pickup.perception_data import build_const
    from sim.pickup_e2e import c920_input
    from sim.pickup_model import build_pickup_model
    from sim.pickup_rl import ActorInputs, ActorNP
    from sim.pickup_vision import C920PickupEstimator
    from sim.throw_model import counts_to_angles
    const = build_const()
    inputs = ActorInputs(build_pickup_model(), const["rest"])
    policy = ActorNP(str(actor))
    c920 = C920PickupEstimator(config.POLICY_DIR / "pickup_vision" / "c920.pt", device="cpu")
    checks = {"phantom": [], "dropout": [], "seated_jaw": []}
    for f in sorted(glob.glob(str(RUN / "trial*_a*.json"))):
        tag = json.load(open(f))["tag"]
        trace = json.load(open(f))["trace"]
        img = cv2.imread(str(RUN / f"{tag[:7]}_v7start_c920.jpg"))
        c_out = c920(img, order="bgr") if img is not None else None
        policy.reset()
        prev = None
        for i, s in enumerate(trace):
            enc = counts_to_angles({m + 1: float(v) for m, v in enumerate(s["pos"])}, calibrated=True)
            qvel = (enc - prev) / DT if prev is not None else np.zeros(6)
            prev = enc
            raw = s.get("raw_wrist_mm")
            rel = np.asarray(raw, float) / 1000 if raw else np.zeros(3)
            p = float(s["wrist_p"]) if s["wrist_p"] is not None else 0.0
            a, done = policy.step(inputs(rel, p, c920_input(c_out, i), enc, qvel, np.asarray(s["goal"], float)))
            arm = float(np.abs(a[1:4]).max())
            if s["k"] in PHANTOM.get(tag, ()):
                checks["phantom"].append((tag, s["k"], arm, a[5], done))
            elif s["phase"] == "policy" and p < 0.5:
                checks["dropout"].append((tag, s["k"], arm, a[5], done))
            if s["phase"] == "policy" and s["in_cup"]:
                checks["seated_jaw"].append((tag, s["k"], arm, a[5], done))
    for name, rows in checks.items():
        if not rows:
            print(f"{name}: no steps")
            continue
        arm = np.array([r[2] for r in rows])
        jaw = np.array([r[3] for r in rows])
        print(f"{name}: n={len(rows)}; |arm 2-4| <= 0.5 on {np.mean(arm <= 0.5):.0%} (max {arm.max():.2f}); "
              f"jaw > -0.3 on {np.mean(jaw > -0.3):.0%} (min {jaw.min():.2f}); done median {np.median([r[4] for r in rows]):.2f}")
        if name == "phantom":
            for r in rows:
                print(f"   {r[0]} k{r[1]}: |arm| {r[2]:.2f}, jaw {r[3]:+.2f}, done {r[4]:.2f}")


if __name__ == "__main__":
    main()
