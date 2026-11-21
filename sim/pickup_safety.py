"""Step 5a.4: the pickup safety screen for real-arm scripts (plans/step5_pickup.md). Sim only; reads no hardware.

Every commanded pose, and the straight joint-space path to it, is checked in the PICKUP model (calibrated mapping,
the cup, the real wrist camera; sim/pickup_model.py) before anything is sent to the arm. Two zones:
- "transit" (and the throw): every part >= config.MIN_CLEARANCE_M (5 cm) above the table.
- "pickup": the parts that must never touch the table (sim/pickup_model.FORBIDDEN_ON_TABLE: wrist, camera mount, lower
  arm, ...) >= config.PICKUP_FORBIDDEN_MIN_M; the jaws and the cup may touch it, a commanded pose at most
  config.PICKUP_CONTACT_MIN_M "into" it (the press itself is bounded by the torque limit, config.PICKUP_TORQUE_LIMIT).
Every pose is also checked with the lift config.PICKUP_SAG_LIFT_DEG lower (5a.1: the real cup sits up to 1.7 cm
lower at reach than the sim says). Transit: the worse of the two. Pickup: a sagging arm stops when the jaws / cup
reach the table, so a forbidden part is judged by its height above the lowest jaw / cup point when that is below the
table; the press bound applies to the nominal pose (sag adds force, bounded by the torque limit). Counts: calibrated range and the model's joint
stops minus config.PICKUP_LIMIT_MARGIN; the gripper within [PICKUP_GRIPPER_FLOOR, PICKUP_GRIPPER_MAX].
Not checked: link-link collisions other than through the joint stops.
"""

import functools
import math

import mujoco
import numpy as np

import config
from sim.arm import load_limits
from sim.pickup_model import FORBIDDEN_ON_TABLE, build_pickup_model
from sim.throw_cup import CUP_BODY, CUP_VISUAL
from sim.throw_model import counts_to_angles

ALLOWED_ON_TABLE = ("gripper", "moving_jaw_so101_v1", CUP_BODY)


class BodyPoints:
    """Points of every geom on the given bodies (mesh vertices, or bounding-box corners for primitives),
    in each geom's frame. lowest(data) -> lowest world z after kinematics. Same rule as sim/clearance.py.
    (Moved here unchanged from experiments/pickup/reach_sweep.py, 2026-11-21.)"""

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


def _stop_counts(model):
    """The model's joint stops in counts per motor 1-5 (calibrated mapping, numerically: angle is monotonic in
    counts). Motor 6 uses the gripper limits from config."""
    stops = {}
    for motor in range(1, 6):
        counts = np.arange(0, 4096, 4)
        angles = np.array([counts_to_angles({**{m: 2048 for m in range(1, 7)}, motor: int(c)}, calibrated=True)
                           [motor - 1] for c in counts])
        low, high = model.jnt_range[motor - 1]
        inside = counts[(angles >= low) & (angles <= high)]
        stops[motor] = (int(inside.min()), int(inside.max()))
    return stops


@functools.cache
def _screen():
    model = build_pickup_model()
    data = mujoco.MjData(model)
    forbidden = BodyPoints(model, {model.body(n).id for n in FORBIDDEN_ON_TABLE})
    cup_visual = model.geom(CUP_VISUAL).id
    allowed_bodies = {model.body(n).id for n in ALLOWED_ON_TABLE}
    # The cup: its exact print surface only (its collision pieces lie inside it).
    allowed_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in allowed_bodies
                     and (model.geom_bodyid[g] != model.body(CUP_BODY).id or g == cup_visual)}
    allowed = BodyPoints(model, allowed_bodies, only_geoms=allowed_geoms)
    limits = load_limits()
    stops = _stop_counts(model)
    ranges = {m: (max(limits[m][0], stops[m][0]) + config.PICKUP_LIMIT_MARGIN,
                  min(limits[m][1], stops[m][1]) - config.PICKUP_LIMIT_MARGIN) for m in range(1, 6)}
    ranges[6] = (config.PICKUP_GRIPPER_FLOOR, config.PICKUP_GRIPPER_MAX)
    return model, data, forbidden, allowed, ranges


def count_ranges():
    """{motor: (low, high)} allowed goal counts for the pickup (the env uses the same)."""
    return dict(_screen()[4])


def lowest_parts(pose, sag_deg=0.0):
    """(lowest forbidden part, lowest allowed part) in m above the table for a pose {motor 1-6: counts}, with the
    lift sag_deg lower (+ angle lowers the arm, 5a.1)."""
    model, data, forbidden, allowed, _ = _screen()
    q = counts_to_angles(pose, calibrated=True)
    q[1] += math.radians(sag_deg)
    data.qpos[:6] = np.clip(q, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
    mujoco.mj_kinematics(model, data)
    return forbidden.lowest(data), allowed.lowest(data)


def screen_pose(pose, phase):
    """Problems (list of str, empty = OK) and the lowest points {name: m} for one pose; phase 'transit' or 'pickup'."""
    if phase not in ("transit", "pickup"):
        raise ValueError(f"unknown phase {phase!r}")
    problems = []
    for motor, (low, high) in count_ranges().items():
        if not low <= pose[motor] <= high:
            problems.append(f"motor {motor} = {pose[motor]} outside [{low}, {high}]")
    nominal_forbidden, nominal_allowed = lowest_parts(pose)
    sag_forbidden, sag_allowed = lowest_parts(pose, config.PICKUP_SAG_LIFT_DEG)
    if phase == "transit":
        lowest = min(nominal_forbidden, nominal_allowed, sag_forbidden, sag_allowed)
        if lowest < config.MIN_CLEARANCE_M:
            problems.append(f"transit: arm at {lowest * 100:.1f} cm above the table "
                            f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm)")
        worst_forbidden, worst_allowed = min(nominal_forbidden, sag_forbidden), min(nominal_allowed, sag_allowed)
    else:
        # A sagging arm stops when the jaws / cup reach the table: forbidden parts are judged at that height.
        worst_forbidden = min(f - min(a, 0.0) for f, a in ((nominal_forbidden, nominal_allowed),
                                                            (sag_forbidden, sag_allowed)))
        worst_allowed = nominal_allowed      # the commanded press; sag adds force, bounded by the torque limit
        if worst_forbidden < config.PICKUP_FORBIDDEN_MIN_M:
            problems.append(f"pickup: wrist / camera / links at {worst_forbidden * 100:.1f} cm "
                            f"(minimum {config.PICKUP_FORBIDDEN_MIN_M * 100:.0f} cm)")
        if worst_allowed < config.PICKUP_CONTACT_MIN_M:
            problems.append(f"pickup: jaws / cup commanded {-worst_allowed * 100:.1f} cm into the table "
                            f"(maximum {-config.PICKUP_CONTACT_MIN_M * 100:.1f} cm)")
    return problems, {"forbidden_m": worst_forbidden, "allowed_m": worst_allowed}


def screen_path(poses, phase, start=None):
    """Screen a list of poses and the straight joint-space path between consecutive ones (from start, if given).
    Returns a list of problems (empty = OK), each tagged with the pose index."""
    problems = []
    previous = start if start is not None else poses[0]
    for i, pose in enumerate(poses):
        for f in np.linspace(0, 1, config.PICKUP_PATH_POINTS):
            point = {m: int(round((1 - f) * previous[m] + f * pose[m])) for m in range(1, 7)}
            found, _ = screen_pose(point, phase)
            if found:
                problems.extend(f"pose {i} (path {f:.2f}): {p}" for p in found)
                break
        previous = pose
    return problems


def torque_limit_nm():
    """The sim's torque clip that matches the real torque-limit register (config.PICKUP_TORQUE_LIMIT)."""
    return config.PICKUP_STALL_TORQUE_NM * config.PICKUP_TORQUE_LIMIT / 1000
