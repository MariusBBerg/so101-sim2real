"""Shared millimetre geometry for the throw cup STL and MuJoCo model."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import hyp2f1

from config import THROW_CUP

RADIUS = THROW_CUP["opening_diameter_mm"] / 2
THICKNESS = THROW_CUP["wall_mm"]
LIP_SLOPE = np.deg2rad(THROW_CUP["lip_slope_deg"])
FLOOR = THROW_CUP["bowl_floor_mm"]
PLATE_TOP = THROW_CUP["plate_top_mm"]
U_MIN, U_MAX = THROW_CUP["plate_length_limits_mm"]
V_MAX = THROW_CUP["plate_width_mm"] / 2
SEAT_STEPS = THROW_CUP["jaw_steps_mm"]
SEAT_LEVELS = THROW_CUP["jaw_step_heights_mm"]
TIE_CUTS = tuple((centre - THROW_CUP["tie_width_mm"] / 2, centre + THROW_CUP["tie_width_mm"] / 2)
                 for centre in THROW_CUP["tie_centres_mm"])
TIE_BOTTOMS = tuple(SEAT_LEVELS[np.searchsorted(SEAT_STEPS, c)] + THROW_CUP["tie_floor_mm"]
                    for c in THROW_CUP["tie_centres_mm"])
TIE_LEVELS = tuple((bottom, bottom + THROW_CUP["tie_height_mm"]) for bottom in TIE_BOTTOMS)

LIP_ROUND = THICKNESS / 2
STEEPNESS = np.sin(LIP_SLOPE)
WALL_RISE = THROW_CUP["depth_mm"] - LIP_ROUND * (1 - np.cos(LIP_SLOPE))


def _rise(t, exponent):
    # Integral of tan(slope), with sin(slope) rising as a power of radius.
    q = (exponent + 1) / (2 * exponent)
    return (RADIUS * STEEPNESS * t ** (exponent + 1) / (exponent + 1)
            * hyp2f1(0.5, q, 1 + q, (STEEPNESS * t ** exponent) ** 2))

EXPONENT = brentq(lambda power: _rise(1.0, power) - WALL_RISE, 0.1, 8)


def wall(t, thickness=0):
    """Meridian (radius, height), with an optional outward normal offset."""
    sine = STEEPNESS * t ** EXPONENT
    cosine = np.sqrt(1 - sine**2)
    return np.stack([RADIUS * t + thickness * sine,
                     FLOOR + _rise(t, EXPONENT) - thickness * cosine], axis=-1)


ATTACH = brentq(lambda t: wall(t, THICKNESS)[1] - PLATE_TOP, 0, 1)


def rim(samples):
    """Rounded lip meridian, from the exterior to the interior wall."""
    centre = wall(1) + LIP_ROUND * np.array([np.sin(LIP_SLOPE), -np.cos(LIP_SLOPE)])
    angles = np.linspace(LIP_SLOPE - np.pi / 2, LIP_SLOPE + np.pi / 2, samples)
    return centre + LIP_ROUND * np.column_stack([np.cos(angles), np.sin(angles)])


def plate_grid():
    u = sorted({U_MIN, U_MAX, *SEAT_STEPS, *(x for pair in TIE_CUTS for x in pair)})
    z = sorted({*SEAT_LEVELS, *(height for pair in TIE_LEVELS for height in pair), PLATE_TOP})
    return u, np.array(z)


def plate_solid(u, z):
    """Solid cells in the plate's length-height section, extruded across its width."""
    mids_u = (u[1:] + u[:-1]) / 2
    mids_z = (z[1:] + z[:-1]) / 2
    step_z = np.asarray(SEAT_LEVELS)[np.searchsorted(SEAT_STEPS, mids_u)]
    solid = mids_z[None, :] > step_z[:, None]
    for (left, right), (bottom, top) in zip(TIE_CUTS, TIE_LEVELS):
        solid &= ~(((mids_u > left) & (mids_u < right))[:, None]
                   & ((mids_z > bottom) & (mids_z < top))[None, :])
    return solid


def resting_center(gravity, ball_radius_mm):
    """Centre of a ball tangent to the cavity in the downhill direction."""
    if gravity[2] >= 0:
        return None
    downhill = np.linalg.norm(gravity[:2])
    if downhill == 0:
        return np.array([0.0, 0.0, FLOOR + ball_radius_mm])
    downhill_sine = downhill / np.linalg.norm(gravity)
    if downhill_sine >= STEEPNESS:
        return None
    radius, height = wall((downhill_sine / STEEPNESS) ** (1 / EXPONENT))
    centre_r = radius - ball_radius_mm * downhill_sine
    centre_z = height + ball_radius_mm * np.sqrt(1 - downhill_sine**2)
    return np.r_[centre_r * gravity[:2] / downhill, centre_z]


def make_mesh():
    """Watertight boundary with shared vertices at the plate and bowl seam."""
    u, z = plate_grid()
    v = [-V_MAX, V_MAX]
    # Give the bowl regular azimuthal subdivisions and share the plate edge
    # vertices with its circular attachment perimeter.
    for angle in np.linspace(0, 2*np.pi, 144, endpoint=False):
        du, dv = np.cos(angle), np.sin(angle)
        scale_u = (U_MAX if du > 0 else U_MIN) / du if abs(du) > 1e-8 else np.inf
        scale_v = V_MAX / abs(dv) if abs(dv) > 1e-8 else np.inf
        if scale_u < scale_v:
            v.append(scale_u * dv)
        else:
            u.append(scale_v * du)
    u = np.unique(np.round(u, 9))
    v = np.unique(np.round(v, 9))
    vertices, faces, vertices_by_point = [], [], {}

    def index(point):
        key = tuple(np.round(point, 8))
        if key not in vertices_by_point:
            vertices_by_point[key] = len(vertices)
            vertices.append(key)
        return vertices_by_point[key]

    def quad(points, proper_normal):
        p = np.asarray(points)
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), proper_normal) < 0:
            p = p[::-1]
        a, b, c, d = (index(pos) for pos in p)
        faces.extend([(a, b, c), (a, c, d)])

    def connect(a, b):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            faces.extend([(a[i], a[j], b[j]), (a[i], b[j], b[i])])

    # Emit only outer faces of the stepped, perforated plate. Its top surface
    # is completed with the annulus where the bowl blends into the base.
    solid = plate_solid(u, z)
    columns, layers = solid.shape
    for i in range(columns):
        left, right = u[i:i+2]
        for k in range(layers):
            if not solid[i, k]:
                continue
            lower, upper = z[k:k+2]
            for edge in [-V_MAX, V_MAX]:
                quad([(left, edge, lower), (right, edge, lower),
                      (right, edge, upper), (left, edge, upper)], [0, np.sign(edge), 0])
            for side, edge in [(-1, left), (1, right)]:
                neighbor = i + side
                if neighbor < 0 or neighbor >= columns or not solid[neighbor, k]:
                    for low_v, high_v in zip(v[:-1], v[1:]):
                        quad([(edge, low_v, lower), (edge, high_v, lower),
                              (edge, high_v, upper), (edge, low_v, upper)], [side, 0, 0])
            for side, height in [(-1, lower), (1, upper)]:
                neighbor = k + side
                if neighbor < 0 or (neighbor < layers and not solid[i, neighbor]):
                    for low_v, high_v in zip(v[:-1], v[1:]):
                        quad([(left, low_v, height), (right, low_v, height),
                              (right, high_v, height), (left, high_v, height)], [0, 0, side])

    perimeter = np.array([*((x, -V_MAX) for x in u[:-1]),
                          *((U_MAX, y) for y in v[:-1]),
                          *((x, V_MAX) for x in u[:0:-1]),
                          *((U_MIN, y) for y in v[:0:-1])])
    direction = perimeter / np.linalg.norm(perimeter, axis=1)[:, None]
    base = [index([x, y, PLATE_TOP]) for x, y in perimeter]

    def ring(radius, height):
        return [index((radius * dx, radius * dy, height)) for dx, dy in direction]

    profile = np.concatenate([wall(np.linspace(ATTACH, 1, 39), THICKNESS),
                              rim(21)[1:], wall(np.linspace(1, 0, 57)[1:-1])])
    profile[0, 1] = PLATE_TOP
    for radius, height in profile:
        next_ring = ring(radius, height)
        connect(base, next_ring)
        base = next_ring
    centre = index([0, 0, FLOOR])
    faces.extend((a, b, centre) for a, b in zip(base, base[1:] + base[:1]))

    return np.asarray(vertices, dtype=np.float32), np.asarray(faces)
