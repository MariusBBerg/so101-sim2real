"""Step 7 object draws and fixed-topology pickup model. Lengths are full extents in metres.

Each primitive has its own free body. Three gravity-compensated bodies start high above
the workspace. Only the selected body starts on the table. Contact masks are static
on both backends, and no candidate can collide with another candidate.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from config import THROW_CUP
from sim.pickup_model import BALL_BIT, pickup_spec, set_pickup_contacts, widen_to_calibration
from sim.servo_v2 import ArmServos
from sim.throw_model import AIR_DENSITY, BALL_MASS

SHAPES = ("sphere", "box", "cylinder", "capsule")
NAMES = ("ball", *SHAPES[1:])
TYPES = tuple(getattr(mujoco.mjtGeom, "mjGEOM_" + name.upper()) for name in SHAPES)
OPENING = THROW_CUP["opening_diameter_mm"] * 0.001
CYLINDER_BIT = 32


class Object(NamedTuple):
    shape_id: jax.Array
    extents_xyz: jax.Array
    bounding_radius: jax.Array
    mass: jax.Array
    drag_coeff: jax.Array  # dimensionless Cd; zero disables drag
    torsional: jax.Array  # slide and roll live in the Step 6 plant draw

    @property
    def z0(self):
        return self.extents_xyz[2] * 0.5


def make_object(shape_id, extent, aspect, mass, drag_coeff=0.0, torsional=0.005):
    """Longest dimension is vertical at reset. Square prisms can also be cubes.

    Explicit sphere sizes allow oversized parity/stress fixtures. Training draws cap
    spheres at the opening. For taller families cap the transverse section (box
    diagonal) independently, preserving up to 48 mm height.
    """
    shape_id = jnp.asarray(shape_id, jnp.int32)
    transverse = jnp.minimum(extent / aspect, OPENING / jnp.where(shape_id == 1, jnp.sqrt(2.0), 1.0))
    width = jnp.where(shape_id == 0, extent, transverse)
    height = jnp.where(shape_id == 0, width, extent)
    extents = jnp.stack([width, width, height])
    radius = jnp.choose(
        shape_id,
        jnp.stack([width / 2, jnp.linalg.norm(extents) / 2, jnp.hypot(width, height) / 2, height / 2]),
        mode="clip",
    )
    return Object(shape_id, extents, radius, jnp.asarray(mass), jnp.asarray(drag_coeff), jnp.asarray(torsional))


def sample_object(key, drag_probability, min_extent=0.018):
    """min_extent: the smallest longest-extent (m); Step 7 run 2 uses 0.025 (the cup lip hides smaller objects)."""
    k, ukey = jax.random.split(key)
    u = jax.random.uniform(ukey, (6,))
    shape = jax.random.randint(k, (), 0, 4)
    extent = min_extent + (jnp.where(shape == 0, OPENING, 0.048) - min_extent) * u[0]
    return make_object(
        shape,
        extent,
        1.0 + 0.8 * u[1],
        0.003 + 0.057 * u[2],
        jnp.where(u[3] < drag_probability, 0.35 + 0.95 * u[4], 0.0),
        0.001 + 0.008 * u[5],
    )


def properties(obj):
    """MuJoCo geom size, local AABB half-extents and principal inertia at the COM."""
    x, y, z = obj.extents_xyz
    r, h, m = x / 2, z / 2, obj.mass
    length = z - 2 * r
    # Capsule = solid cylinder and two solid hemispheres. The hemisphere centroid
    # is 3r/8 from its base; translate each transverse moment to the capsule COM.
    mc = m * length / (length + 4 * r / 3)
    ms = m - mc
    cyl_t = m * (3 * r * r + z * z) / 12
    cap_t = mc * (3 * r * r + length**2) / 12 + ms * (0.4 * r * r + length**2 / 4 + 3 * length * r / 8)
    inertia = jnp.stack(
        [
            jnp.full(3, 0.4 * m * r * r),
            m / 12 * jnp.array([y * y + z * z, x * x + z * z, x * x + y * y]),
            jnp.array([cyl_t, cyl_t, m * r * r / 2]),
            jnp.array([cap_t, cap_t, mc * r * r / 2 + 0.4 * ms * r * r]),
        ]
    )[obj.shape_id]
    sizes = jnp.array([[r, 0.0, 0.0], [x / 2, y / 2, h], [r, h, 0.0], [r, length / 2, 0.0]])
    return sizes[obj.shape_id], obj.extents_xyz / 2, inertia


def drag_force(obj, velocity, rotation):
    """Quadratic drag using the silhouette normal to velocity, including body attitude."""
    speed = jnp.sqrt(jnp.maximum(jnp.dot(velocity, velocity), 1e-20))
    u = jnp.abs(rotation.T @ velocity) / speed
    x, y, z = obj.extents_xyz
    disk = jnp.pi * (x / 2) ** 2
    side = jnp.hypot(u[0], u[1])
    areas = jnp.array(
        [disk, jnp.dot(u, jnp.array([y * z, x * z, x * y])), disk * u[2] + x * z * side, disk + x * (z - x) * side]
    )
    return -0.5 * AIR_DENSITY * obj.drag_coeff * areas[obj.shape_id] * speed * velocity


def build_model():
    """Compile masks before put_model so native/Warp body masks agree with geom masks.

    The coarse wall rings and existing 16 capsule lip proxies contact every family.
    Cylinder uses rounded jaw proxies because MJX-JAX lacks cylinder-box/mesh.
    Keep table and jaw/lip arm contacts as in pickup_spec. JAX caps candidates per
    kernel and contacts per condim. Warp uses its own explicitly sized buffers.
    """
    spec = pickup_spec()
    spec.add_numeric(name="max_geom_pairs", data=[12])
    spec.add_numeric(name="max_contact_points", data=[12])
    # Start non-spherical bodies well away from all collision partners. Compile
    # with gravcomp enabled so the backend includes gravity compensation code.
    for i, name in enumerate(NAMES):
        if i:
            b = spec.worldbody.add_body(name=name, pos=[i, 0, 2], gravcomp=1)
            b.add_freejoint(name=name)
            b.add_geom(
                name=name,
                type=TYPES[i],
                size=[0.014, 0.018, 0.014],
                mass=BALL_MASS,
                condim=6,
                friction=[0.6, 0.005, 0.0001],
            )
        else:
            spec.body(name).gravcomp = 1
    for jaw, first, last in (
        ("moving_jaw_so101_v1", "moving_jaw_box2", "moving_jaw_box3"),
        ("gripper", "fixed_jaw_sph_tip1", "fixed_jaw_box7"),
    ):
        spec.body(jaw).add_geom(
            name=jaw + "_cylinder_pad",
            type=TYPES[3],
            size=[0.003, 0, 0],
            fromto=np.r_[spec.geom(first).pos, spec.geom(last).pos],
            mass=0,
            condim=6,
            group=4,
        )
    probe = set_pickup_contacts(spec.compile())
    for g in spec.geoms:
        i = g.id
        ct, ca = int(probe.geom_contype[i]), int(probe.geom_conaffinity[i])
        if g.name in NAMES:
            ct, ca = (CYLINDER_BIT if g.name == "cylinder" else BALL_BIT), 0
        elif g.name.endswith("_cylinder_pad"):
            ct, ca = 0, CYLINDER_BIT
        elif g.name.startswith("throw_cup_lip_"):
            ca &= ~BALL_BIT  # the 16 rounded lip proxies replace 48 mesh pieces
        elif g.name.startswith("throw_cup_tlip_"):
            ca |= BALL_BIT
        if ca & BALL_BIT and g.type in (mujoco.mjtGeom.mjGEOM_PLANE, TYPES[0], TYPES[3]):
            ca |= CYLINDER_BIT
        g.contype, g.conaffinity = ct, ca
    model = widen_to_calibration(spec.compile())
    ArmServos(model, range(6), 32)
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.geom_friction[model.geom("table").id] = [0.05, 0.0001, 1e-6]
    return model
