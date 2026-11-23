"""Step 6 wrist.pt v3, check 1 (pre-registered, LAB_NOTES Step 6 wrist v3): v2 vs v3 zero-shot on saved real wrist
frames (undistorted 640x480 snapshots -> RGB 160x120, as the real runner feeds wrist.pt). Read-only.

Frame sets (from the traces; "seen seated" = p >= 0.5 and |rel| < 3 cm):
- seated-lift: lift snapshots (cup > 8 cm, k >= 55) of attempts where the ball sat in the cup and was lost to the
  doubtful stretch, up to the step the dump began (commanded tilt > 30 deg after the lift);
- success-lift: lift snapshots (k >= 55) of successful attempts (sessions 2, 6, 7), up to the handoff;
- empty: first-lift snapshots (k 60-100) of missed scoops (session 2 T01 / T02 / T07 a1: jaw at lift-off 2223-2288,
  empty) and session 1 T12 a1 (empty cup in its frames), plus the 5c-A no-ball glare frames (trial05_a1 pol k117,
  k122); "seen seated" there is a false positive;
- approach: k000 / k060 snapshots of all Step 6 sessions: v3's position vs v2's where v2 has p >= 0.8 (within 2 cm).

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.wrist_v3_check
"""

import glob
import json
import pathlib

import cv2
import numpy as np

import config

ROOT = config.DATA_DIR / "pickup_step6_real"
V2 = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
V3 = config.POLICY_DIR / "pickup_vision" / "wrist_v3.pt"
SEATED_LOST = (("20261123_160515", "trial06_a1"), ("20261123_160515", "trial10_a1"), ("20261123_171532", "trial01_a1"),
               ("20261123_171532", "trial02_a1"), ("20261123_185438", "trial01_a1"), ("20261123_185438", "trial01_a2"))
SUCCESS_SESSIONS = ("20261123_165716", "20261123_195611", "20261123_201738")
EMPTY = (("20261123_165716", "trial01_a1"), ("20261123_165716", "trial02_a1"), ("20261123_165716", "trial07_a1"),
         ("20261123_160515", "trial12_nudge_a1"))
PHANTOM = (config.DATA_DIR / "pickup_5ca_real" / "20261122_232456" / "trial05_a1_wrist_pol_k117.jpg",
           config.DATA_DIR / "pickup_5ca_real" / "20261122_232456" / "trial05_a1_wrist_pol_k122.jpg")


def _snap_k(path):
    return int(pathlib.Path(path).stem.rsplit("_k", 1)[-1])


def _lift_snaps(run, tag, k_lo, k_hi):
    return [p for p in sorted(glob.glob(str(ROOT / run / f"{tag}_wrist_lift_k*.jpg"))) if k_lo <= _snap_k(p) <= k_hi]


def _dump_start(run, tag):
    """The first step after the lift where the commanded tilt exceeds 30 deg (the policy dumping)."""
    from sim.pickup_model import build_pickup_model
    from sim.pickup_rl import SeatedRule
    from experiments.pickup.perception_data import build_const
    from sim.throw_model import counts_to_angles
    rule = _dump_start.rule = getattr(_dump_start, "rule", None) or SeatedRule(build_pickup_model(), build_const()["rest"])
    t = json.load(open(ROOT / run / f"{tag}.json"))["trace"]
    k_up = next((s["k"] for s in t if s["k"] > 40 and s["cup_z_cm"] > 18), 999)
    for s in t:
        if s["k"] > k_up:
            q = counts_to_angles({m + 1: float(s["goal"][m]) for m in range(6)}, calibrated=True)
            if rule.tilt_deg(q) > 30:
                return s["k"]
    return t[-1]["k"]


def frame_sets():
    sets = {"seated-lift": [], "success-lift": [], "empty": [], "approach": []}
    for run, tag in SEATED_LOST:
        sets["seated-lift"] += _lift_snaps(run, tag, 55, _dump_start(run, tag))
    for run in SUCCESS_SESSIONS:
        for f in sorted(glob.glob(str(ROOT / run / "trial*_a?.json"))):
            a = json.load(open(f))
            if a.get("trigger") or a["done_triggered"]:
                sets["success-lift"] += _lift_snaps(run, a["tag"], 55, a["trace"][-1]["k"])
    for run, tag in EMPTY:
        sets["empty"] += _lift_snaps(run, tag, 60, 100)
    sets["empty"] += [str(p) for p in PHANTOM if p.exists()]
    for f in sorted(glob.glob(str(ROOT / "*" / "trial*_a?_wrist_k000.jpg")) + glob.glob(str(ROOT / "*" / "trial*_a?_wrist_k060.jpg"))):
        sets["approach"].append(f)
    return sets


def run_model(ckpt, paths):
    from sim.pickup_vision import WRIST_H, WRIST_W, WristBallEstimator
    est = WristBallEstimator(ckpt, device="cpu")
    out = {}
    for p in paths:
        bgr = cv2.imread(p)
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        rel, prob = est(rgb, order="rgb")
        out[p] = (np.asarray(rel), float(prob))
    return out


def seen_seated(r):
    return r[1] >= 0.5 and float(np.linalg.norm(r[0])) < 0.03


def main(models=(("v2", V2), ("v3", V3))):
    sets = frame_sets()
    print({k: len(v) for k, v in sets.items()})
    res = {name: run_model(str(ck), sorted({p for v in sets.values() for p in v})) for name, ck in models if ck.exists()}
    for name, r in res.items():
        line = [f"{name}:"]
        for key in ("seated-lift", "success-lift", "empty"):
            n = len(sets[key])
            hits = sum(seen_seated(r[p]) for p in sets[key])
            line.append(f"{key} seen seated {hits}/{n} ({100 * hits / max(n, 1):.0f} %)")
        print("  " + "; ".join(line))
    if "v2" in res and "v3" in res:
        base = [p for p in sets["approach"] if res["v2"][p][1] >= 0.8]
        agree = sum(np.linalg.norm(res["v3"][p][0] - res["v2"][p][0]) < 0.02 for p in base)
        print(f"  approach: v3 within 2 cm of v2 on {agree}/{len(base)} frames where v2 p >= 0.8 "
              f"({100 * agree / max(len(base), 1):.0f} %)")
        for key in ("empty",):
            for p in sets[key]:
                if seen_seated(res["v3"][p]) and not seen_seated(res["v2"][p]):
                    print(f"  NEW false positive in v3: {p}")
    return sets, res


if __name__ == "__main__":
    main()
