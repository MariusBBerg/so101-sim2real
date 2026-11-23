"""Step 5c-B: zero-shot check of the trained student on saved REAL 5c-A frames (read-only; no arm, no camera).

Pre-registered in LAB_NOTES 2026-11-23 (descriptive criteria):
1. Per frame: the student's per-frame aux ball estimate (its fine-tuned WristBallNet head) vs 5c-A's wrist.pt on every
   saved undistorted wrist frame of FOLDER. Agreement where wrist.pt is confident (p >= 0.8): within 2 cm?
2. Replay: each attempt's recorded encoder / goal stream (trace "pos", "goal") as proprio, the most recent saved wrist
   snapshot as the frame (snapshots exist only at k = 0 / 60 / 120 / 239, close entry and every 5 policy steps, so a
   frame is held for up to ~60 steps: NOT a closed-loop replay), the C920 input from c920.pt on the trial's v7_start
   frame at k = 0 (then aging, as the arm occludes the table from P2). Reported around the flare frames: the student's
   jaw action (closing = negative), arm actions on joints 2-4, done probability and its in-memory ball estimate.
   Caveat: 5c-A starts at P2, the student was trained from v7_start, so the early replay is off its distribution.

Output: printed tables + outputs/e2e_real_check/<frame>.jpg overlays (student aux in green, wrist.pt in red).
Run from the repo root:  .venv/bin/python -m experiments.pickup.check_5cb_real_frames
"""

import json
import math
import re

import cv2
import numpy as np
import torch

import config
from sim.pickup_e2e import AUX_SCALE_M, E2EPolicy, Proprio, c920_input, wrist_tensor
from sim.pickup_model import build_pickup_model
from sim.pickup_vision import WRIST_H, WRIST_W, C920PickupEstimator, WristBallEstimator
from sim.throw_model import counts_to_angles

FOLDER = config.DATA_DIR / "pickup_5ca_real" / "20261122_232456"
STUDENT = config.POLICY_DIR / "pickup_e2e" / "student.pt"
WRIST_PT = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
C920_PT = config.POLICY_DIR / "pickup_vision" / "c920.pt"
FLARE_FRAMES = {"trial05_a2": 105, "trial01_a1": 140}
OUT = config.ROOT / "outputs" / "e2e_real_check"
MAX_DELTA = np.asarray(config.PICKUP_MAX_DELTA_COUNTS, float)


def small_rgb(path):
    bgr = cv2.imread(str(path))
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA), bgr


def per_frame(policy, wrist_est):
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(FOLDER.glob("*wrist*.jpg")):
        small, bgr = small_rgb(path)
        with torch.no_grad():
            aux = policy.net.wrist(wrist_tensor(small)[None])[0]
        s_rel, s_p = (aux[:3] * AUX_SCALE_M).numpy(), float(torch.sigmoid(aux[3]))
        w_rel, w_p = wrist_est(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), order="bgr")
        rows.append((path.stem, s_p, w_p, float(np.linalg.norm(s_rel - w_rel) * 100), s_rel, w_rel))
    conf = [r for r in rows if r[2] >= 0.8]
    d = np.array([r[3] for r in conf])
    print(f"\n1. per frame: {len(rows)} real wrist frames; wrist.pt confident (p >= 0.8) on {len(conf)}: student-aux vs "
          f"wrist.pt distance median {np.median(d):.2f} cm, p90 {np.percentile(d, 90):.2f} cm, within 2 cm "
          f"{(d <= 2).sum()}/{len(d)}; vis agreement (both >= 0.5 or both < 0.5) "
          f"{sum((r[1] >= 0.5) == (r[2] >= 0.5) for r in rows)}/{len(rows)}")
    for name in FLARE_FRAMES:
        for r in rows:
            if r[0].startswith(name + "_wrist_pol") and abs(int(r[0][-3:]) - FLARE_FRAMES[name]) <= 10:
                print(f"   {r[0]}: student p {r[1]:.2f} rel {np.round(r[4] * 1000)} mm | wrist.pt p {r[2]:.2f} "
                      f"rel {np.round(r[5] * 1000)} mm")
    return rows


def replay(policy, c920_est, proprio, tag):
    trace = json.loads((FOLDER / f"{tag}.json").read_text())["trace"]
    trial = tag.split("_")[0]
    c_bgr = cv2.imread(str(FOLDER / f"{trial}_v7start_c920.jpg"))
    c920_out = c920_est(c_bgr, order="bgr") if c_bgr is not None else None
    frames = {}
    for path in FOLDER.glob(f"{tag}_wrist_*.jpg"):
        m = re.search(r"k(\d{3})$", path.stem)
        if m:
            frames[int(m.group(1))] = small_rgb(path)[0]
    policy.reset()
    frame = frames.get(0, np.zeros((WRIST_H, WRIST_W, 3), np.uint8))
    prev_enc, prev_goal = None, None
    rows = []
    for t in trace:
        k = t["k"]
        if k in frames:
            frame = frames[k]
        pos = np.asarray(t["pos"], float)
        enc = counts_to_angles({m + 1: float(pos[m]) for m in range(6)}, calibrated=True)
        qvel = np.zeros(6) if prev_enc is None else (enc - prev_enc) * 30.0
        goal_before = pos.copy() if prev_goal is None else prev_goal
        goal_after = np.asarray(t["goal"], float)
        prev_action = np.zeros(6) if prev_goal is None else rows[-1]["expert_action"]
        prop = proprio(enc, qvel, goal_before, prev_action)
        action, done_p, aux = policy.step(frame, c920_input(c920_out, k), prop)
        rows.append({"k": k, "phase": t["phase"], "tilt": t["tilt"], "wrist_p": t["wrist_p"], "action": action,
                     "done": done_p, "ball_cup_mm": aux["ball_cup_m"] * 1000, "has_frame": k in frames,
                     "expert_action": np.clip((goal_after - goal_before) / MAX_DELTA, -1, 1)})
        prev_enc, prev_goal = enc, goal_after
    return rows


def main():
    policy = E2EPolicy(STUDENT)
    wrist_est = WristBallEstimator(WRIST_PT)
    per_frame(policy, wrist_est)
    c920_est = C920PickupEstimator(C920_PT)
    proprio = Proprio(build_pickup_model())
    print("\n2. replay (recorded proprio, held snapshots): student action / done around the policy phase")
    for path in sorted(FOLDER.glob("trial*_a*.json")):
        tag = path.stem
        rows = replay(policy, c920_est, proprio, tag)
        pol = [r for r in rows if r["phase"] == "policy"]
        if not pol:
            print(f"  {tag}: no policy phase in the 5c-A trace")
            continue
        jaw = np.array([r["action"][5] for r in pol])
        arm = np.array([np.abs(r["action"][1:4]).max() for r in pol])
        agree = np.mean([np.sign(r["action"][5]) == np.sign(r["expert_action"][5]) for r in pol if abs(r["expert_action"][5]) > 0.2] or [math.nan])
        print(f"  {tag}: policy steps {len(pol)} (k {pol[0]['k']}..{pol[-1]['k']}); student jaw action median "
              f"{np.median(jaw):+.2f} (min {jaw.min():+.2f}); max |arm 2-4| median {np.median(arm):.2f}; done max "
              f"{max(r['done'] for r in rows):.2f}; jaw-direction agreement with 5c-A's command {agree:.0%}")
        if tag in FLARE_FRAMES:
            kf = FLARE_FRAMES[tag]
            for r in rows:
                if kf - 15 <= r["k"] <= kf + 15 and r["k"] % 3 == 0:
                    print(f"     k {r['k']:3d} {r['phase']:8s} tilt {r['tilt']:5.1f} 5cA-wrist_p {r['wrist_p']} "
                          f"frame {'new ' if r['has_frame'] else 'held'} | jaw {r['action'][5]:+.2f} arm2-4 "
                          f"{np.round(r['action'][1:4], 2)} done {r['done']:.2f} ball_cup {np.round(r['ball_cup_mm'])} mm")


if __name__ == "__main__":
    main()
