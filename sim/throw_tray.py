"""The flour tray in the sim (ruler frame), for the throw env's rules (audit 2026-11-19: the env
had no tray, so throws through its wall scored and the arm could pass 6 cm above it).

Tray: config.THROW_F3_TRAY_X (ruler frame, sim origin), +-THROW_F3_TRAY_HALF_WIDTH, idealized thin
vertical walls of height THROW_F3_TRAY_RIM_M. The real-arm screen (experiments/throw/f3_plan.py)
uses the same footprint. rim_clearance is the formula of experiments/throw/check_cup.py (Astra),
copied so library code does not import experiments/.
"""

import numpy as np

import config
from sim.throw_frame import to_ruler
from sim.throw_model import BALL_RADIUS


def rim_clearance(x, y, z):
    """Ball clearance (m) from the tray's four walls and the near handle (a solid block from
    THROW_F3_TRAY_HANDLE_X to the near wall, rim high); < 0 = the ball overlaps it.
    x, y, z: ball centre in the ruler frame (arrays or scalars)."""
    walls = _wall_clearance(x, y, z)
    near = config.THROW_F3_TRAY_X[0]
    handle = getattr(config, "THROW_F3_TRAY_HANDLE_X", near)
    if handle >= near:
        return walls
    dx = np.maximum(np.maximum(handle - x, x - near), 0)
    dy = np.maximum(abs(y) - config.THROW_F3_TRAY_HALF_WIDTH, 0)
    dz = np.maximum(z - config.THROW_F3_TRAY_RIM_M, 0)
    return min(walls, np.min(np.sqrt(dx ** 2 + dy ** 2 + dz ** 2) - BALL_RADIUS))


def _wall_clearance(x, y, z):
    """The four thin walls only (the formula of experiments/throw/check_cup.py)."""
    near, far = config.THROW_F3_TRAY_X
    half_width = config.THROW_F3_TRAY_HALF_WIDTH
    distance_x = np.minimum(abs(x - near), abs(x - far))
    distance_y = abs(abs(y) - half_width)
    outside_x = np.maximum(np.maximum(near - x, x - far), 0)
    outside_y = np.maximum(abs(y) - half_width, 0)
    horizontal = np.minimum(np.hypot(distance_x, outside_y), np.hypot(distance_y, outside_x))
    above_rim = np.maximum(z - config.THROW_F3_TRAY_RIM_M, 0)
    return np.min(np.hypot(horizontal, above_rim) - BALL_RADIUS)


def inside_footprint(xy_ruler):
    """Over the tray, handle included (the arm's safety zone)."""
    near, far = config.THROW_F3_TRAY_X
    near = min(near, getattr(config, "THROW_F3_TRAY_HANDLE_X", near))
    x, y = xy_ruler[..., 0], xy_ruler[..., 1]
    return (near < x) & (x < far) & (abs(y) < config.THROW_F3_TRAY_HALF_WIDTH)


def gripper_lowest(clearance, data):
    """(lowest gripper point above the table, lowest gripper point above the tray footprint or
    inf), both m, from the clearance object's vertices (sim/clearance.py geometry)."""
    lowest, over_tray = np.inf, np.inf
    for geom, local in zip(clearance.geoms, clearance.points):
        world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        lowest = min(lowest, world[:, 2].min())
        inside = inside_footprint(to_ruler(world[:, :2]))
        if inside.any():
            over_tray = min(over_tray, world[inside, 2].min())
    return lowest, over_tray


def arm_clear(clearance, data):
    """None if the gripper clears the table (MIN_CLEARANCE_M) and the tray (rim + MIN_CLEARANCE_M),
    else the failure name."""
    lowest, over_tray = gripper_lowest(clearance, data)
    if lowest < config.MIN_CLEARANCE_M:
        return "clearance"
    if over_tray < config.THROW_F3_TRAY_RIM_M + config.MIN_CLEARANCE_M:
        return "tray_clearance"
    return None
