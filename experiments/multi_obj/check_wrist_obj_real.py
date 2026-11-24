"""Step 7 Test 2: zero-shot check of WristObjectNet (wrist_obj.pt) on saved real Step 6 frames. Read-only.

Compares WristObjectNet (trained with HDR auto-exposure + paired occupied/empty frames) directly against Step 5/6's
wrist.pt v2 (and wrist_v3.pt if present) on the exact same saved real frame sets from experiments/rl_pickup/wrist_v3_check:
- seated-lift: doubtful bright-wall & white-monitor lift frames where v2 got 9/34 (26%) and v3 got 10/34 (29%);
- success-lift: lift frames from successful trials;
- empty: missed-scoop empty cups + 5c-A glare phantom frames (false positive check);
- approach: k000 / k060 frames (position agreement vs v2 where v2 p >= 0.8 + predicted diameter on the 40 mm real ball).

Optionally also evaluates any extra wrist photos dropped into EXTRA_DIR (e.g. brand-new desk objects).

Run from the repo root:  .venv/bin/python -m experiments.multi_obj.check_wrist_obj_real
"""

from pathlib import Path

import cv2
import numpy as np

import config
from experiments.rl_pickup.wrist_v3_check import V2, V3, frame_sets, run_model, seen_seated
from sim.multi_object_vision import WristObjectEstimator
from sim.pickup_vision import WRIST_H, WRIST_W

WRIST_OBJ = config.POLICY_DIR / "multi_object_vision" / "wrist_obj.pt"
EXTRA_DIR = config.DATA_DIR / "multi_obj_real_snaps"


def run_obj_model(ckpt, paths):
    est = WristObjectEstimator(ckpt, device="cpu")
    out = {}
    for p in paths:
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        rel, ext, prob = est(rgb, order="rgb")
        out[p] = (np.asarray(rel, float), float(prob), np.asarray(ext, float))
    return out


def main(obj_ckpt=WRIST_OBJ):
    sets = frame_sets()
    all_paths = sorted({p for v in sets.values() for p in v})
    print("Frame counts:", {k: len(v) for k, v in sets.items()})

    baselines = {}
    for name, ck in (("v2", V2), ("v3", V3)):
        if ck.exists():
            baselines[name] = run_model(str(ck), all_paths)

    if not Path(obj_ckpt).exists():
        raise SystemExit(f"Missing {obj_ckpt}. Run render_perception_data and train_wrist_obj first.")
    obj_res = run_obj_model(str(obj_ckpt), all_paths)

    all_res = {**baselines, "wrist_obj": obj_res}
    for name, r in all_res.items():
        parts = [f"{name:9s}:"]
        for key in ("seated-lift", "success-lift", "empty"):
            n = len(sets[key])
            hits = sum(seen_seated(r[p]) for p in sets[key] if p in r)
            parts.append(f"{key} {hits}/{n} ({100 * hits / max(n, 1):.0f}%)")
        print("  " + " | ".join(parts))

    if "v2" in baselines:
        v2 = baselines["v2"]
        base = [p for p in sets["approach"] if p in v2 and p in obj_res and v2[p][1] >= 0.8]
        dists_mm = [float(np.linalg.norm(obj_res[p][0] - v2[p][0]) * 1000) for p in base]
        agree = sum(d < 20.0 for d in dists_mm)
        print(f"  approach vs v2 (v2 p>=0.8, n={len(base)}): within 2 cm {agree}/{len(base)} "
              f"({100 * agree / max(len(base), 1):.0f}%), median diff {np.median(dists_mm) if dists_mm else float('nan'):.1f} mm")

    # Predicted object extents on confident real 40 mm taped-ball frames
    ball_exts = [obj_res[p][2] * 1000 for p in sets["success-lift"] + sets["seated-lift"]
                 if p in obj_res and seen_seated(obj_res[p])]
    if ball_exts:
        arr = np.asarray(ball_exts)
        med = np.median(arr, axis=0)
        print(f"  real 40 mm ball extents (n={len(arr)} seated): median ({med[0]:.1f}, {med[1]:.1f}, {med[2]:.1f}) mm "
              f"(true ~40 mm)")

    # Report any false positives on empty/phantom frames
    fps = [p for p in sets["empty"] if p in obj_res and seen_seated(obj_res[p])]
    if fps:
        print(f"  WARNING — wrist_obj false positives on empty/phantom ({len(fps)}):")
        for p in fps:
            rel, prob, ext = obj_res[p]
            print(f"    {Path(p).name}: p={prob:.2f}, rel={np.round(rel*1000,1)} mm, ext={np.round(ext*1000,1)} mm")
    else:
        print("  empty/phantom false positives: 0 (PASS)")

    # Optional extra real-object snaps
    if EXTRA_DIR.exists():
        extras = sorted(p for p in EXTRA_DIR.glob("*.jpg"))
        if extras:
            print(f"\nExtra snaps in {EXTRA_DIR} ({len(extras)}):")
            ex = run_obj_model(str(obj_ckpt), [str(p) for p in extras])
            for p in extras:
                rel, prob, ext = ex[str(p)]
                print(f"  {p.name:30s}: p={prob:.2f} | rel={np.round(rel*1000,1)} mm | ext={np.round(ext*1000,1)} mm")


if __name__ == "__main__":
    main()
