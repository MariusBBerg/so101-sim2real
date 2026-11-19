"""MuJoCo attachment for the SO-101 fixed-jaw cup."""

import mujoco
import numpy as np

from config import THROW_CUP
from hardware.throw_cup.geometry import ATTACH, PLATE_TOP, THICKNESS, V_MAX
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


def add_cup(spec):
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
    spec.geom("table").conaffinity |= CUP_COLLISION_BIT
    contact = dict(mass=0, contype=CUP_COLLISION_BIT, conaffinity=0, group=4, priority=2,
                   solref=[0.006, 1], friction=[THROW_CUP["friction"], 0.001, 0.00005], condim=6)
    for i, points in enumerate(_bowl_pieces()):
        name = f"throw_cup_bowl_{i}"
        spec.add_mesh(name=name, uservert=points.ravel().tolist())
        cup.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **contact)

    # Each column is either solid or has one tunnel through it. Merge adjacent
    # solid heights into a single box so the internal grid has no collision seams.
    u, z = plate_grid()
    for i, column in enumerate(plate_solid(np.asarray(u), z)):
        edges = np.flatnonzero(np.diff(np.r_[False, column, False]))
        for j, (low, high) in enumerate(edges.reshape(-1, 2)):
            lo, hi = np.array([u[i], -V_MAX, z[low]]), np.array([u[i + 1], V_MAX, z[high]])
            cup.add_geom(name=f"throw_cup_plate_{i}_{j}", type=mujoco.mjtGeom.mjGEOM_BOX,
                         pos=(lo + hi) / 2000, size=(hi - lo) / 2000, **contact)

    # MuJoCo filters contacts between a child link and its parent by default.
    # Use explicit pairs for the original convex moving-jaw meshes only.
    jaws = [g for g in spec.body(MOVING_JAW).geoms if g.meshname in MOVING_JAW_MESHES]
    for i, jaw in enumerate(jaws):
        jaw.name = f"throw_cup_moving_jaw_{i}"
        for geom in cup.geoms:
            if geom.contype == CUP_COLLISION_BIT:
                spec.add_pair(geomname1=jaw.name, geomname2=geom.name, condim=3)
