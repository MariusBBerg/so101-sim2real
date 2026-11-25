"""Step 7: READ-ONLY C920 background-difference check (no servo bus; the arm is not touched). YOU run this.

LAB_NOTES Step 7 PRE-REGISTRATION D' (ruler-free). Leave the arm where it is (torque off is fine), but do not move it
during the check: the reference image includes it.

  1. Homography from the BALL (skipped if config.MULTI_OBJ_C920["homography"] is set). No ruler: with the table
     EMPTY a reference is taken; then you put the 40 mm ball at >= 10 spots spread over the pickup zone (the script
     says which areas are still empty). Per spot: the Step 6 ball net c920.pt gives the ball's cm (real median error
     1.0 cm), the background difference its pixel centre; the cm is pushed down to the table along the camera ray
     (the ball's centre is 2 cm up). A homography pixel -> table cm is fitted; leave-one-out errors are printed.
     Saved as homography.json (never overwritten).
  2. Empty desk: a fresh reference with the pickup zone empty, then `empty_checks` frames: any blob is a false object.
  3. Placements: put an object in the pickup zone (10-25 cm, +-35 deg), hands out of view, type its label ("ball" for
     the 40 mm ball). The locator's (x_cm, y_cm, diam_cm) are printed and logged; an annotated frame is saved. For
     the ball, also the ball net's cm and the expected silhouette size (the ruler-free scale check). Blank ends.
     Rule D': leave-one-out median <= 1.0 cm and max <= 2.5 cm; ball size within +-0.5 cm of expected at every ball
     placement; 0 empty-desk blobs; none missed. Absolute accuracy is bounded by c920.pt's (~1 cm), not better.

Run in your own terminal:  .venv/bin/python -m experiments.multi_obj.c920_bgdiff_check
"""

import json
import time

import hashlib
import math

import cv2
import numpy as np

import config
from experiments.pickup.real_5ca_cam_check import read_fresh
from sim.pickup_env_mjx import ZONE_ANGLE_DEG, ZONE_X_CM
from sim.table_locator import (
    TableLocator, apply_homography, fit_homography, leave_one_out_cm, load_homography, save_homography, sphere_footprint_diameter_cm,
    table_plane_point,
)
from sim.throw_bowl import pan_axis_behind_edge_cm
from so101.cameras import actual_size, open_camera

C = config.MULTI_OBJ_C920


def grab(cap, n=1, wait_s=0.1):
    frames = []
    while len(frames) < n:
        f = read_fresh(cap, flush=3)
        if f is not None and f.size:
            frames.append(f)
        time.sleep(wait_s)
    return frames


def make_locator(H):
    m = C["zone_margin_cm"]
    return TableLocator(H, C["size"], C["camera_cm"], (ZONE_X_CM[0] - m, ZONE_X_CM[1] + m), ZONE_ANGLE_DEG + 5.0,
                        pan_axis_behind_edge_cm())


def ask_float_pair(prompt):
    text = input(prompt).strip()
    if not text:
        return None
    x, y = (float(v) for v in text.replace(",", " ").split())
    return x, y


def load_ball_net():
    """The frozen Step 6 ball net (sha256 checked), CPU."""
    from sim.pickup_vision import C920PickupEstimator
    digest = hashlib.sha256(C["ball_ckpt"].read_bytes()).hexdigest()
    if digest != C["ball_sha256"]:
        raise SystemExit(f"{C['ball_ckpt']} sha256 {digest} != the frozen {C['ball_sha256']}")
    return C920PickupEstimator(C["ball_ckpt"], device="cpu")


def zone_area(x_cm, y_cm):
    """One of 6 areas of the pickup zone (near / far x left / centre / right), to spread the calibration spots."""
    behind = pan_axis_behind_edge_cm()
    r = math.hypot(x_cm + behind, y_cm) - behind
    a = math.degrees(math.atan2(y_cm, x_cm + behind))
    side = "left" if a > 12 else "right" if a < -12 else "centre"
    return ("near " if r < sum(ZONE_X_CM) / 2 else "far ") + side


AREAS = [f"{d} {s}" for d in ("near", "far") for s in ("left", "centre", "right")]
BALL_AREA_PX = (150, 5000)   # the 40 mm ball is ~20-70 px across at 640x360 over the zone (730 px area at ~25 cm)
BALL_ASPECT = (0.6, 1.6)     # bbox width / height: round, a little oblique
BALL_FILL = 0.6              # area / bbox area: a filled ellipse is 0.785; arms, sleeves and cables are lower


def ball_blobs(cal, frame, near_px=None, border_px=14):
    """Calibration has no desk map yet, so the whole frame is watched and a person moving at the edge of the view
    makes blobs. Keep only ball-like ones: round, solid, ball-sized, not touching the frame border."""
    mask, _ = cal.foreground(frame)
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    h, w = mask.shape
    keep, other = [], 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < cal.min_area_px:
            continue
        round_ = BALL_ASPECT[0] <= bw / bh <= BALL_ASPECT[1] and area / (bw * bh) >= BALL_FILL
        inside = x > border_px and y > border_px and x + bw < w - border_px and y + bh < h - border_px
        near = near_px is None or np.hypot(*(centroids[i] - near_px)) <= C["calib_prior_radius_px"]
        if round_ and inside and near and BALL_AREA_PX[0] <= area <= BALL_AREA_PX[1]:
            keep.append((centroids[i], int(area)))
        else:
            other += 1
    return keep, other


def calibrate(cap, folder, net):
    cal = TableLocator.for_calibration(C["size"])
    radius = C["ball_diameter_cm"] / 2
    prior_inv = None
    if C.get("calib_prior_homography"):
        prior_inv = np.linalg.inv(load_homography(C["calib_prior_homography"])[0])
        print(f"  blob picking uses the prior map {C['calib_prior_homography']} (not a fit target)")
    input("\nHOMOGRAPHY (ball, no ruler): REMOVE THE BALL, clear the table, hands out. Enter for the reference. ")
    while True:
        ref = grab(cap, C["reference_frames"])
        ref_vis = max(net(f, "bgr")["ball_vis"] for f in ref)
        if ref_vis < 0.5:
            break
        # A ball in the reference makes every later spot show 0 blobs (same place) or 2 (moved + ghost).
        input(f"    the ball net sees a ball in the reference (visibility {ref_vis:.2f}). "
              "Take it off the table, hands out, Enter. ")
    cal.set_reference(ref)
    cv2.imwrite(str(folder / "calib_reference.jpg"), ref[0])
    px, cm, spots = [], [], []
    while len(px) < C["calib_ball_spots"] or any(spots.count(a) < 2 for a in AREAS):
        missing = [a for a in AREAS if spots.count(a) < 2]  # 2 per area: 1 alone makes leave-one-out extrapolate
        need = max(C["calib_ball_spots"] - len(px), sum(max(0, 2 - spots.count(a)) for a in AREAS))
        text = input(f"  [{len(px)} spots; {need} more; areas still empty: {missing or 'none'}]  Put the ball down "
                     f"(still, hands out of view), Enter (or 'done' once >= {C['calib_ball_spots']} spots). ").strip()
        if text == "done":
            if len(px) >= C["calib_ball_spots"]:
                break
            print(f"    need at least {C['calib_ball_spots']} spots first")
            continue
        frames = grab(cap, 5)
        nets = [net(f, "bgr") for f in frames]
        if prior_inv is None:
            found = [ball_blobs(cal, f) for f in frames]
        else:  # the ball net's cm -> the prior map's pixel: only the blob there can be the ball
            found = [ball_blobs(cal, f, apply_homography(prior_inv, [table_plane_point(n["ball_cm"], C["camera_cm"],
                                                                                       radius)])[0])
                     for f, n in zip(frames, nets)]
        counts = [len(k) for k, _ in found]
        ok = all(c == 1 for c in counts)
        if ok:
            pts = np.array([k[0][0] for k, _ in found])
            ok = float(np.max(np.linalg.norm(pts - np.median(pts, axis=0), axis=1))) < 3.0  # ball still
        vis = min(n["ball_vis"] for n in nets)
        if not ok or vis < 0.5:
            print(f"    rejected: ball-like blobs per frame {counts} (need exactly 1, and still), "
                  f"ignored other blobs {[o for _, o in found]}, ball net visibility {vis:.2f} (need 0.5)")
            print("      0: ball not seen as a change (or it was in the reference). 2+: something else round moved. "
                  "Not still: wait a second after letting go.")
            cv2.imwrite(str(folder / f"calib_rejected_{len(px):02d}_{counts[0]}balls.jpg"), frames[0])
            continue
        p = np.median(pts, axis=0)
        print(f"    ball blob area {found[0][0][0][1]} px; ignored other blobs {[o for _, o in found]}")
        ball = np.median([n["ball_cm"] for n in nets], axis=0)
        spread = float(np.max(np.linalg.norm(np.array([n["ball_cm"] for n in nets]) - ball, axis=1)))
        px.append(p)
        cm.append(table_plane_point(ball, C["camera_cm"], radius))
        spots.append(zone_area(*ball))
        print(f"    ball net ({ball[0]:.1f}, {ball[1]:+.1f}) cm [{spots[-1]}], frame spread {spread:.2f} cm; "
              f"pixel ({p[0]:.1f}, {p[1]:.1f})")
    H, res = fit_homography(px, cm)
    loo = leave_one_out_cm(px, cm)
    print(f"  fit residuals (cm): {np.round(res, 2).tolist()}")
    print(f"  leave-one-out (cm): {np.round(loo, 2).tolist()}  median {np.median(loo):.2f}  max {loo.max():.2f}")
    path = folder / "homography.json"
    save_homography(path, H, C["size"], res, px, cm)
    with open(folder / "calibration.json", "x") as f:
        json.dump({"source": "ball + c920.pt", "leave_one_out_cm": loo.tolist(), "areas": spots,
                   "ball_ckpt_sha256": C["ball_sha256"]}, f, indent=1)
    print(f"  Saved {path}. If rule D' passes, set config.MULTI_OBJ_C920['homography'] to it.")
    return H, loo


def annotate(frame, loc, fix, truth):
    out = frame.copy()
    out[loc.zone] = (0.75 * out[loc.zone] + 0.25 * np.array([0, 255, 0])).astype(np.uint8)
    if fix.get("found"):
        u, v = (int(round(c)) for c in fix["centroid_px"])
        cv2.drawMarker(out, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(out, f"({fix['x_cm']:.1f},{fix['y_cm']:+.1f}) d={fix['diam_cm']:.1f}", (u + 8, v - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    if truth is not None:
        cv2.putText(out, f"truth ({truth[0]:.1f},{truth[1]:+.1f})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
    return out


def main():
    folder = C["dir"] / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Logging to {folder}")
    index = input(f"C920 camera index [{config.THROW_4B_CAMERA_INDEX}]: ").strip()
    cap = open_camera(int(index) if index else config.THROW_4B_CAMERA_INDEX, *C["size"], settle_frames=10)
    if actual_size(cap) != tuple(C["size"]):
        raise SystemExit(f"C920 returned {actual_size(cap)}, need {C['size']}")
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": {k: str(v) for k, v in C.items()},
              "empty": [], "placements": []}
    net = load_ball_net()
    loo = None
    try:
        if C["homography"] is None:
            H, loo = calibrate(cap, folder, net)
            record["homography"] = str(folder / "homography.json")
            record["leave_one_out_cm"] = loo.tolist()
        else:
            H, size = load_homography(C["homography"])
            if tuple(size) != tuple(C["size"]):
                raise SystemExit(f"homography fitted at {size}, camera at {C['size']}")
            record["homography"] = str(C["homography"])
        loc = make_locator(H)

        input("\nEMPTY DESK: pickup zone empty, hands out of view. Enter for the reference. ")
        ref = grab(cap, C["reference_frames"])
        loc.set_reference(ref)
        cv2.imwrite(str(folder / "reference.jpg"), ref[0])
        for i in range(C["empty_checks"]):
            time.sleep(0.5)
            fix = loc.locate(grab(cap)[0])
            record["empty"].append(fix)
            print(f"  empty check {i + 1}: blobs={fix['n_blobs']} gain={fix['gain']:.3f}"
                  + (f"  FALSE OBJECT at ({fix['x_cm']:.1f}, {fix['y_cm']:+.1f})" if fix["found"] else ""))

        print("\nPLACEMENTS: one object at a time in the zone; hands out of view before Enter.")
        while True:
            label = input("\nObject label (blank to finish): ").strip()
            if not label:
                break
            truth = ask_float_pair("  Ruler centre 'x y' in cm (optional, blank = none), then Enter to capture: ")
            frame = grab(cap)[0]
            fix = loc.locate(frame)
            err_mm, ball = None, None
            if fix["found"]:
                if truth is not None:
                    err_mm = float(np.hypot(fix["x_cm"] - truth[0], fix["y_cm"] - truth[1]) * 10)
                raw = fix["raw_cm"]
                print(f"  -> ({fix['x_cm']:.1f}, {fix['y_cm']:+.1f}) cm, diam {fix['diam_cm']:.1f} cm, "
                      f"raw (no parallax) ({raw[0]:.1f}, {raw[1]:+.1f}), blobs {fix['n_blobs']}, gain {fix['gain']:.3f}"
                      + ("" if err_mm is None else f"  ERROR {err_mm:.1f} mm"))
                if fix["touches_zone_edge"]:
                    print("     WARNING: touches the pickup-zone edge (blob clipped). Move it further inside and redo.")
                if label == "ball":
                    n_out = net(frame, "bgr")
                    expected = sphere_footprint_diameter_cm((fix["x_cm"], fix["y_cm"]), C["camera_cm"],
                                                            C["ball_diameter_cm"] / 2)
                    ball = {"net_cm": n_out["ball_cm"], "expected_diam_cm": expected,
                            "size_error_cm": fix["diam_cm"] - expected,
                            "net_vs_locator_cm": float(np.hypot(fix["x_cm"] - n_out["ball_cm"][0],
                                                                fix["y_cm"] - n_out["ball_cm"][1]))}
                    print(f"     ball: size {fix['diam_cm']:.2f} vs expected {expected:.2f} cm "
                          f"({ball['size_error_cm']:+.2f}); ball net ({n_out['ball_cm'][0]:.1f}, "
                          f"{n_out['ball_cm'][1]:+.1f}), {ball['net_vs_locator_cm']:.2f} cm from the locator")
            else:
                print(f"  -> NOT FOUND (blobs {fix['n_blobs']})")
            n = len(record["placements"]) + 1
            cv2.imwrite(str(folder / f"p{n:02d}_{label.replace(' ', '_')}.jpg"), annotate(frame, loc, fix, truth))
            record["placements"].append({"label": label, "truth_cm": truth, "fix": fix, "error_mm": err_mm,
                                         "ball": ball})

        errors = [p["error_mm"] for p in record["placements"] if p["error_mm"] is not None]
        sizes = [p["ball"]["size_error_cm"] for p in record["placements"] if p["ball"]]
        missed = sum(not p["fix"]["found"] for p in record["placements"])
        false_empty = sum(f["found"] for f in record["empty"])
        record["summary"] = {"ruler_n": len(errors), "ruler_median_mm": float(np.median(errors)) if errors else None,
                             "ball_size_errors_cm": sizes, "missed": missed, "empty_false_objects": false_empty,
                             "loo_median_cm": None if loo is None else float(np.median(loo)),
                             "loo_max_cm": None if loo is None else float(np.max(loo))}
        print("\n=== Summary ===", json.dumps(record["summary"], indent=1))
        checks = {"ball placed at least twice": len(sizes) >= 2,
                  "ball size within 0.5 cm of expected": bool(sizes) and max(abs(e) for e in sizes) <= 0.5,
                  "no empty-desk blobs": false_empty == 0, "none missed": missed == 0}
        if loo is not None:
            checks["leave-one-out median <= 1.0 cm, max <= 2.5 cm"] = np.median(loo) <= 1.0 and loo.max() <= 2.5
        for name, ok in checks.items():
            print(f"  {'ok  ' if ok else 'FAIL'} {name}")
        print("Rule D':", "PASS" if all(checks.values()) else "FAIL")
    finally:
        cap.release()
        with open(folder / "check.json", "x") as f:
            json.dump(record, f, indent=1, default=str)
        print("Saved", folder / "check.json")


if __name__ == "__main__":
    main()
