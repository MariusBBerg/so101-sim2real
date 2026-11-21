"""Step 5a.2 (plans/step5_pickup.md): sim reach sweep for table scooping. Sim only; no hardware.

Question: how low can the cup's lip get near the table, at each cup tilt and distance from the base? A scoop needs
the lip low (the 40 mm ball's centre is 2 cm up) and the cup not far from level.

Method: a grid over motors 2, 3, 4 (lift, elbow, wrist flex) in counts, with the pan straight, roll 2048, gripper
3200 (calibrated mapping, the throw model with the cup). Kept: poses where the cup opening is <= opening_max_cm
up and every part except the moving jaw (cup included) is >= floor_cm (touching the table is allowed: the first
run showed the fixed jaw sits ~2.2 cm below a level cup). Per pose: the opening centre's distance (ruler frame, cm
from the base's front edge at pan straight), the cup's tilt from level and which way it leans, the cup's lowest
point and its lip's lowest point (the cup's underside reaches lower than the lip when tilted), and which part
is lowest. Report: per distance bin and tilt limit, the lowest lip reachable.

Assumptions (config.PICKUP_REACH_SWEEP): flat table at z = 0, level base; roll fixed; the real wrist camera is not
modelled; no link-link contact check. The result holds at any pan angle (a rotation about the pan axis).

Run from the repo root:  .venv/bin/python -m experiments.pickup.reach_sweep
Output: outputs/pickup_reach_sweep.json
"""

import json
import time

import mujoco
import numpy as np

import config
from experiments.pickup.pose_probe import OPENING_MM
from sim.arm import load_limits
from sim.throw_cup import CUP_BODY, CUP_VISUAL
from sim.throw_env import model_stop_counts
from sim.throw_frame import to_ruler
from sim.throw_model import build_model, counts_to_angles

S = config.PICKUP_REACH_SWEEP
OTHER_BODIES = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount")
MOVING_JAW = "moving_jaw_so101_v1"


class BodyPoints:
    """Points of every geom on the given bodies (mesh vertices, or bounding-box corners for primitives),
    in each geom's frame. lowest(data) -> lowest world z after kinematics. Same rule as sim/clearance.py."""

    def __init__(self, model, body_ids, only_geoms=None):
        self.geoms, self.points = [], []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] not in body_ids or (only_geoms is not None and g not in only_geoms):
                continue
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                points = model.mesh_vert[start:start + count].copy()
            else:
                center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
                corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
                points = center + half * corners
            self.geoms.append(g)
            self.points.append(points)

    def lowest(self, data):
        return min((p @ data.geom_xmat[g][6:9] + data.geom_xpos[g][2]).min() for g, p in zip(self.geoms, self.points))


def lip_points(model):
    """The cup's lip: visual-mesh vertices within 1 mm of the opening's height (cup body frame)."""
    lip = BodyPoints(model, {model.body(CUP_BODY).id}, only_geoms={model.geom(CUP_VISUAL).id})
    g = lip.geoms[0]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
    in_body = lip.points[0] @ rotation.reshape(3, 3).T + model.geom_pos[g]  # mesh frame -> cup body frame
    lip.points[0] = lip.points[0][in_body[:, 2] >= (OPENING_MM - 1) / 1000]
    return lip


def count_ranges(model):
    """Per motor 2-4: the calibrated range and the model's joint stops, both minus a margin."""
    limits = load_limits()
    ranges = {}
    for motor in (2, 3, 4):
        stop_lo, stop_hi = model_stop_counts(model, motor)
        lo = max(limits[motor][0], stop_lo) + S["limit_margin_counts"]
        hi = min(limits[motor][1], stop_hi) - S["limit_margin_counts"]
        ranges[motor] = np.arange(lo, hi + 1, S["step_counts"])
    return ranges


def main():
    model = build_model(cup=True)
    data = mujoco.MjData(model)
    cup = model.body(CUP_BODY).id
    parts = {name: BodyPoints(model, {model.body(name).id}) for name in OTHER_BODIES + (MOVING_JAW,)}
    parts["cup"] = BodyPoints(model, {cup}, only_geoms={model.geom(CUP_VISUAL).id})  # the exact print surface
    lip = lip_points(model)
    ranges = count_ranges(model)
    edge = config.THROW_F3_EDGE_X
    floor = S["floor_cm"] / 100
    heading = to_ruler(np.array([[1.0, 0.0], [0.0, 0.0]]))  # world +x direction in the ruler frame
    forward = heading[0] - heading[1]
    print("Grid:", {m: (int(r[0]), int(r[-1]), len(r)) for m, r in ranges.items()},
          f"= {np.prod([len(r) for r in ranges.values()]):,} poses")

    started = time.time()
    kept = []
    pose = {1: config.THROW_STRAIGHT_PAN_COUNT, 5: S["roll_count"], 6: S["gripper_count"]}
    for c2 in ranges[2]:
        for c3 in ranges[3]:
            for c4 in ranges[4]:
                pose[2], pose[3], pose[4] = int(c2), int(c3), int(c4)
                data.qpos[:6] = counts_to_angles(pose, calibrated=True)
                mujoco.mj_kinematics(model, data)
                rotation = data.xmat[cup].reshape(3, 3)
                opening = data.xpos[cup] + rotation @ np.array([0, 0, OPENING_MM / 1000])
                if opening[2] > S["opening_max_cm"] / 100:  # cheap filter first
                    continue
                lows = {name: points.lowest(data) for name, points in parts.items()}
                lip_low = lip.lowest(data)
                if min(v for name, v in lows.items() if name != MOVING_JAW) < floor:
                    continue
                x, _ = to_ruler(opening[:2])
                axis = rotation[:, 2]  # the cup's axis (out of the opening), world frame
                # lean: + = the opening faces away from the base (the lip nearest the base is the highest)
                lean = float(np.sign(axis[0] * forward[0] + axis[1] * forward[1]))
                fixed = {name: v for name, v in lows.items() if name not in ("cup", MOVING_JAW)}
                kept.append({"pose": dict(pose), "x_cm": (x - edge) * 100,
                             "tilt_deg": float(np.degrees(np.arccos(np.clip(axis[2], -1, 1)))), "lean": lean,
                             "cup_low_cm": lows["cup"] * 100, "lip_low_cm": lip_low * 100,
                             "jaw_low_cm": lows[MOVING_JAW] * 100,
                             "lowest_other": min(fixed, key=fixed.get), "other_low_cm": min(fixed.values()) * 100})
    print(f"{len(kept):,} poses kept in {time.time() - started:.0f} s")

    width = S["x_bin_cm"]
    xs = [k["x_cm"] for k in kept]
    first, last = int(np.floor(min(xs) / width)) * width, int(np.ceil(max(xs) / width)) * width
    print("\nLowest point of the cup's LIP (cm above the table) per distance (cm from the base edge, cup opening "
          "centre) and tilt limit;\n'-' = no pose. The ball's centre is 2.0 cm up, its top 4.0 cm.")
    print("  x (cm)  " + "".join(f"tilt<={t:<4d}" for t in S["tilt_bins_deg"]))
    table = {}
    for start in range(first, last, width):
        here = [k for k in kept if start <= k["x_cm"] < start + width]
        row = []
        for limit in S["tilt_bins_deg"]:
            ok = [k for k in here if k["tilt_deg"] <= limit]
            row.append(min(ok, key=lambda k: k["lip_low_cm"]) if ok else None)
        if all(r is None for r in row):
            continue
        table[start] = row
        print(f"  {start:3d}-{start + width:<4d}" + "".join(f"{r['lip_low_cm']:>6.1f}    " if r else "     -    "
                                                         for r in row))

    print("\nDetail at tilt <= 20 deg (the best pose per distance bin):")
    print("  x (cm)   lip low  cup low  tilt  lean  lowest other part (cm)   moving jaw low   counts (2, 3, 4)")
    column = S["tilt_bins_deg"].index(20)
    for start, row in table.items():
        r = row[column]
        if r:
            p = r["pose"]
            print(f"  {start:3d}-{start + width:<4d}  {r['lip_low_cm']:5.1f}    {r['cup_low_cm']:5.1f}  {r['tilt_deg']:5.1f}  {r['lean']:+.0f}    "
                  f"{r['lowest_other']:>12s} {r['other_low_cm']:5.1f}      {r['jaw_low_cm']:6.1f}         "
                  f"({p[2]}, {p[3]}, {p[4]})")

    S["out"].parent.mkdir(exist_ok=True)
    S["out"].write_text(json.dumps({"settings": {k: v for k, v in S.items() if k != "out"}, "kept": kept},
                                   default=str))
    print("Saved:", S["out"])


if __name__ == "__main__":
    main()
