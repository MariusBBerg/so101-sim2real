"""Throw Step 4a: the target bowl and pan-to-aim (ruler frame, sim/throw_frame.py).

Pan-to-aim: the 1D throw policy throws along the line the pan points at. Rotating the pan about its
axis changes nothing physical (gravity is vertical; the policy keeps seeing the straight pan, see
the real script), so a bowl at (X, Y) from the base edge is hit by:
  - pan angle a = atan2(Y, X + d), d = how far the pan axis sits behind the base edge (2.6 cm);
  - the 1D throw at the "equivalent distance" L = hypot(X + d, Y) - d along that line.
Sign: + pan counts turn the arm to -Y (right, seen from behind the robot), checked in MuJoCo
(tests/test_throw_bowl.py). So pan = THROW_STRAIGHT_PAN_COUNT - a / COUNTS_TO_RAD.
L -> policy target: config.THROW_BOWL_AIM_TABLE (frozen from experiments/throw/bowl_check.py).

Bowl safety footprint: a circle around the bowl centre with the outer square's half-diagonal as
radius (any rotation of the bowl is covered). Every arm point above it must be rim + MIN_CLEARANCE_M
above the table.
"""

import functools
import math

import numpy as np

import config
from sim.arm import COUNTS_TO_RAD
from sim.throw_frame import ruler_heading, to_ruler


@functools.cache
def pan_axis_behind_edge_cm():
    """How far the pan axis sits behind the base's front edge, along the ruler line (cm)."""
    axis, _ = ruler_heading()
    return float((config.THROW_F3_EDGE_X - to_ruler(axis)[0]) * 100)


def aim(x_cm, y_cm):
    """Bowl centre (x cm from the base edge, y cm, + = left) -> pan count, pan angle (deg, + = left)
    and the equivalent distance along the aimed line (cm from the base edge)."""
    d = pan_axis_behind_edge_cm()
    angle = math.atan2(y_cm, x_cm + d)
    return {"pan_count": int(round(config.THROW_STRAIGHT_PAN_COUNT - angle / COUNTS_TO_RAD)),
            "angle_deg": math.degrees(angle),
            "line_cm": math.hypot(x_cm + d, y_cm) - d}


def bowl_xy_cm(line_cm, angle_deg):
    """Inverse of aim: the bowl centre (x, y cm from the base edge) at line_cm along angle_deg."""
    d = pan_axis_behind_edge_cm()
    r = line_cm + d
    a = math.radians(angle_deg)
    return r * math.cos(a) - d, r * math.sin(a)


def policy_target_cm(line_cm, table=None):
    """Equivalent distance -> policy target (cm): the row with the nearest distance (no interpolation:
    every target in the table was tested in the sim). Refuses a distance more than half a row step
    outside the table (the policy cannot reach it at rim height)."""
    table = table if table is not None else config.THROW_BOWL_AIM_TABLE
    if table is None:
        raise RuntimeError("config.THROW_BOWL_AIM_TABLE is not set (bowl_check.py result).")
    lines = np.array([row[0] for row in table], float)
    half_step = (lines[1] - lines[0]) / 2
    if not lines[0] - half_step <= line_cm <= lines[-1] + half_step:
        raise ValueError(f"Bowl at {line_cm:.1f} cm along the line: outside the reachable "
                         f"{lines[0]}-{lines[-1]} cm.")
    return float(table[int(np.argmin(np.abs(lines - line_cm)))][1])


def footprint_radius_m():
    return (config.THROW_BOWL_INNER_M / 2 + config.THROW_BOWL_WALL_M) * math.sqrt(2)


def lowest_over_bowl(world_points, bowl_cm):
    """Lowest z (m) of world points (n x 3, sim world) above the bowl's footprint, or inf.
    bowl_cm: (x cm from the base edge, y cm)."""
    centre = np.array([bowl_cm[0] / 100 + config.THROW_F3_EDGE_X, bowl_cm[1] / 100])
    xy = to_ruler(world_points[:, :2])
    over = np.linalg.norm(xy - centre, axis=1) < footprint_radius_m()
    return float(world_points[over, 2].min()) if over.any() else math.inf


def bowl_clear_m():
    """Minimum height (m) of any arm point above the bowl's footprint."""
    return config.THROW_BOWL_RIM_M + config.MIN_CLEARANCE_M
