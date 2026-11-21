"""MuJoCo attachment for the SO-101 fixed-jaw cup."""

import mujoco
import numpy as np

from config import THROW_CUP
from hardware.throw_cup.geometry import ATTACH, FLOOR, PLATE_TOP, THICKNESS, V_MAX
from hardware.throw_cup.geometry import make_mesh, plate_grid, plate_solid, rim, wall

CUP_BODY = "throw_cup"
CUP_VISUAL = "throw_cup_visual"
CUP_COLLISION_BIT = 8
MOVING_JAW = "moving_jaw_so101_v1"
MOVING_JAW_MESHES = ("moving_jaw_so101_gripper_part0_v1", "moving_jaw_so101_gripper_part1_v1")
# The pitch of these sections sets the chord error on the concave wall.
AZIMUTH_SECTORS = 56
RADIAL_BANDS = 24


def _bowl_pieces():
    # Each meridian section spans one wall thickness. Below the round-to-plate
    # seam the exterior is already inside the plate, so end it at the plate top.
    stations = np.unique(np.r_[np.linspace(0, 1, RADIAL_BANDS + 1), ATTACH])
    inner = wall(stations)
    outer = wall(stations, THICKNESS)
    outer[:, 1] = np.maximum(outer[:, 1], PLATE_TOP)
    meridians = [np.array([inner[i], inner[i + 1], outer[i], outer[i + 1]])
                 for i in range(len(stations) - 1)]
    meridians.append(rim(21))
    angles = np.linspace(0, 2 * np.pi, AZIMUTH_SECTORS, endpoint=False)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    for meridian in meridians:
        for left, right in zip(directions, np.roll(directions, -1, axis=0)):
            sides = [np.column_stack([meridian[:, :1] * ray, meridian[:, 1]])
                     for ray in (left, right)]
            yield np.unique(np.vstack(sides), axis=0) / 1000


def _add_coarse_bowl(spec, cup, contact):
    """Capsules along the wall and convex sections of the printed rounded lip."""
    radius = THICKNESS / 2
    cup.add_geom(name="throw_cup_floor", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                 pos=[0, 0, (FLOOR - radius) / 1000], size=[radius / 1000, 0, 0], **contact)

    # Sample the steeper outer wall more densely. Offset each chord along its
    # radius to reduce the error introduced by replacing a circular arc.
    rings = ((0.16, 6), (0.31, 8), (0.46, 8), (0.59, 10), (0.71, 14), (0.82, 20), (0.92, 26))
    for ring, (station, sectors) in enumerate(rings):
        r, height = wall(station, radius)
        half_sector = np.pi / sectors
        angle = np.linspace(0, 2 * np.pi, sectors, endpoint=False) + half_sector
        radial = np.column_stack([np.cos(angle), np.sin(angle)])
        tangent = np.column_stack([-np.sin(angle), np.cos(angle)])
        chord_radius = r * (1 - 0.7 * (1 - np.cos(half_sector)))
        half_chord = tangent * r * np.sin(half_sector)
        lo = np.column_stack([radial * chord_radius - half_chord, np.full(sectors, height)])
        hi = np.column_stack([radial * chord_radius + half_chord, np.full(sectors, height)])
        for j, (start, end) in enumerate(zip(lo / 1000, hi / 1000)):
            cup.add_geom(name=f"throw_cup_ring_{ring}_{j}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                         fromto=np.r_[start, end], size=[radius / 1000, 0, 0], **contact)

    # Use the CAD meridian at the lip, where release is sensitive to the shape.
    profile = rim(21)
    angles = np.linspace(0, 2 * np.pi, 49)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    for i, (left, right) in enumerate(zip(directions[:-1], directions[1:])):
        sides = [np.column_stack([profile[:, :1] * ray, profile[:, 1]]) for ray in (left, right)]
        points = np.unique(np.vstack(sides), axis=0) / 1000
        name = f"throw_cup_lip_{i}"
        spec.add_mesh(name=name, uservert=points.ravel().tolist())
        cup.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **contact)


def add_cup(spec, collision):
    """Attach the generated print surface and its convex collision pieces."""
    cup = spec.body("gripper").add_body(
        name=CUP_BODY, pos=np.asarray(THROW_CUP["mount_origin_mm"]) / 1000,
        quat=[2**-0.5, 0, 2**-0.5, 0],
    )
    vertices, faces = make_mesh()
    spec.add_mesh(name=CUP_VISUAL, uservert=(vertices.astype(float) / 1000).ravel().tolist(),
                  userface=faces.ravel().tolist(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT)
    cup.add_geom(name=CUP_VISUAL, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=CUP_VISUAL,
                 density=THROW_CUP["pla_density_kg_m3"], contype=0, conaffinity=0, group=2,
                 rgba=[1, 0.45, 0.1, 1])

    spec.geom("ball").conaffinity |= CUP_COLLISION_BIT
    contact = dict(mass=0, contype=CUP_COLLISION_BIT, conaffinity=0, group=4, priority=2,
                   solref=[0.006, 1], friction=[THROW_CUP["friction"], 0.001, 0.00005], condim=6)
    if collision == "fine":
        spec.geom("table").conaffinity |= CUP_COLLISION_BIT
        for i, points in enumerate(_bowl_pieces()):
            name = f"throw_cup_bowl_{i}"
            spec.add_mesh(name=name, uservert=points.ravel().tolist())
            cup.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **contact)
    else:
        _add_coarse_bowl(spec, cup, contact)

    # Each column is either solid or has one tunnel through it. Merge adjacent
    # solid heights into a single box so the internal grid has no collision seams.
    u, z = plate_grid()
    for i, column in enumerate(plate_solid(np.asarray(u), z)):
        edges = np.flatnonzero(np.diff(np.r_[False, column, False]))
        for j, (low, high) in enumerate(edges.reshape(-1, 2)):
            lo, hi = np.array([u[i], -V_MAX, z[low]]), np.array([u[i + 1], V_MAX, z[high]])
            cup.add_geom(name=f"throw_cup_plate_{i}_{j}", type=mujoco.mjtGeom.mjGEOM_BOX,
                         pos=(lo + hi) / 2000, size=(hi - lo) / 2000, **contact)

    if collision != "fine":
        return
    # Keep the moving-jaw contacts for the original model and its fit diagnosis.
    # MuJoCo filters contacts between a child link and its parent by default.
    # Use explicit pairs for the original convex moving-jaw meshes only.
    jaws = [g for g in spec.body(MOVING_JAW).geoms if g.meshname in MOVING_JAW_MESHES]
    for i, jaw in enumerate(jaws):
        jaw.name = f"throw_cup_moving_jaw_{i}"
        for geom in cup.geoms:
            if geom.contype == CUP_COLLISION_BIT:
                spec.add_pair(geomname1=jaw.name, geomname2=geom.name, condim=3)


# ---- Step 5 pickup (opt-in; the throw models above are unchanged) ----
# The coarse cup's ~150 ball pieces never touch the table in the throw. For scooping the cup's OUTSIDE must collide with
# the table, and the moving jaw with the cup. Instead of colliding all ball pieces with the table (~150 extra pairs,
# too many for the Warp buffers), a few capsules trace the outer surface: the lip torus (exact: capsule radius = the
# lip's rounding) and three rings on the outer wall (capsule radius 1 mm, centred 1 mm inside the outer surface).
TABLE_PROXY_RINGS = ((None, 16), (0.9, 12), (0.75, 12), (0.6, 8))   # (wall station or None = lip, sectors)


def add_table_proxies(spec, conaffinity):
    """Capsules on the cup's outer surface that collide with the table only (no mass, no ball contact).
    Returns their names; the lip ring's names start with 'throw_cup_tlip_'."""
    from hardware.throw_cup.geometry import LIP_ROUND, LIP_SLOPE
    cup = spec.body(CUP_BODY)
    names = []
    for station, sectors in TABLE_PROXY_RINGS:
        if station is None:   # the lip's rounding centre circle; capsule radius = the rounding
            r, height = wall(1) + LIP_ROUND * np.array([np.sin(LIP_SLOPE), -np.cos(LIP_SLOPE)])
            radius, tag = LIP_ROUND, "tlip"
        else:
            r, height = wall(station, THICKNESS - 1.0)
            radius, tag = 1.0, f"twall{int(station * 100)}"
        angle = np.linspace(0, 2 * np.pi, sectors, endpoint=False)
        points = np.column_stack([np.cos(angle) * r, np.sin(angle) * r, np.full(sectors, height)]) / 1000
        for j, (start, end) in enumerate(zip(points, np.roll(points, -1, axis=0))):
            name = f"throw_cup_{tag}_{j}"
            cup.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.r_[start, end],
                         size=[radius / 1000, 0, 0], mass=0, contype=0, conaffinity=conaffinity, group=4,
                         priority=2, friction=[THROW_CUP["friction"], 0.001, 0.00005], condim=3)
            names.append(name)
    return names


def add_jaw_cup_pairs(spec, lip_names):
    """Explicit moving-jaw / cup-lip contact pairs (MuJoCo filters parent-child contacts; the moving jaw is a child
    of the gripper, the cup a sibling body, so the pairs are listed explicitly as in the fine cup)."""
    jaws = [g for g in spec.body(MOVING_JAW).geoms if g.meshname in MOVING_JAW_MESHES]
    names = []
    for i, jaw in enumerate(jaws):
        if not jaw.name:
            jaw.name = f"pickup_moving_jaw_{i}"
        for lip in lip_names:
            spec.add_pair(geomname1=jaw.name, geomname2=lip, condim=3)
        names.append(jaw.name)
    return names
