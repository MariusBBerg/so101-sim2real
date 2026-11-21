"""Step 5 pickup model (plans/step5_pickup.md): the throw model with the coarse cup, the REAL wrist camera, and the
contacts a table scoop needs. Library code shared by the GPU env, the safety screen and tests.

Built on sim/throw_model.throw_spec (unchanged, so every throw result reproduces). Changes, all opt-in here:
1. Wrist camera (5a.3): the real mount is the ANHOYA 38 mm holder (hardware/wrist_cam/, its STL is in its own CAD
   frame, not the SO-101 assembly) with a DECXIN OV9732 board + M12 lens. Placed like the Menagerie mount (checked
   against data/throw_4b_throws_v4/throw00.jpg rendered from the calibrated C920 pose: same side and height, within
   ~2-4 cm; not registered by screw holes). Mass 30 g in total (user's estimate 25-35 g; Menagerie mount 13.4 g); the
   camera collision box thickened to cover the PCB + an ~18 mm lens.
2. Cup contacts (5a.8): table proxies on the cup's outside (sim/throw_cup.add_table_proxies) + the plate, and
   explicit moving-jaw / lip pairs (sim/throw_cup.add_jaw_cup_pairs).
3. Contact groups, set explicitly (no MuJoCo defaults; the same model for CPU and MJX):
   BALL: the ball against the table, the cup's ball pieces, both jaws, the wrist and the camera mount.
   TABLE: the table against the cup proxies + plate, both jaws, the camera mount, the wrist, the lower arm.
   SELF: the shoulder against lower arm / wrist / gripper / mount / moving jaw (the throw env's census).
   PAIRS: moving jaw vs the cup lip.
"""

import functools

import mujoco
import numpy as np

import config
from sim.throw_cup import (CUP_BODY, CUP_COLLISION_BIT, MOVING_JAW, add_jaw_cup_pairs, add_table_proxies)
from sim.throw_model import BALL_RADIUS, throw_spec

BALL_BIT, SELF_BIT, TABLE_BIT = 4, 2, 16
WRIST_CAM_MASS = 0.030              # kg, mount + board + lens (user's estimate 25-35 g)
LENS_DEPTH = 0.018                  # m, PCB to lens tip (M12 lens, estimate)
SELF_A = ("shoulder",)
SELF_B = ("lower_arm", "wrist", "gripper", "camera_mount", MOVING_JAW)
BALL_PARTNERS = ("gripper", MOVING_JAW, "camera_mount", "wrist")
TABLE_PARTNERS = ("gripper", MOVING_JAW, "camera_mount", "wrist", "lower_arm")
# Parts that must never touch the table (the safety screen and the env's failure rule).
FORBIDDEN_ON_TABLE = ("camera_mount", "wrist", "lower_arm", "upper_arm")   # the shoulder sits 1.6 cm up always


def apply_real_wrist_cam(spec):
    """The real wrist camera on the Menagerie mount's place: total mass and a lens-deep collision box."""
    mount = spec.body("camera_mount")
    geoms = list(mount.geoms)
    mesh = next(g for g in geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH)
    for g in geoms:            # the PCB / lens visuals would add mass by density: the mesh carries all of it
        g.mass = 0
    mesh.mass = WRIST_CAM_MASS
    box = spec.geom("camera_box2")
    pcb = spec.geom("wrist_camera_pcb")
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(pcb.quat, float))
    normal = rotation.reshape(3, 3)[:, 2]                     # the PCB's normal; the lens points along -normal
    box.pos = np.asarray(pcb.pos, float) - normal * (LENS_DEPTH / 2 - 0.001)
    box.quat = pcb.quat
    box.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT   # the XML gave it as euler: use the quat set here
    box.size = [0.022, 0.022, LENS_DEPTH / 2 + 0.001]


def pickup_spec(timestep=0.001, cup_collision="coarse"):
    """The pickup MjSpec (uncompiled): throw model + coarse cup (or "fine", CPU checks) + real wrist cam + scoop
    contacts."""
    spec = throw_spec(timestep, cup=True, cup_collision=cup_collision)
    apply_real_wrist_cam(spec)
    lips = [n for n in add_table_proxies(spec, conaffinity=TABLE_BIT) if n.startswith("throw_cup_tlip_")]
    add_jaw_cup_pairs(spec, lips)
    return spec


def _bodies(model, names):
    return {model.body(n).id for n in names}


def set_pickup_contacts(model):
    """Overwrite every geom's contype / conaffinity with the groups in the module docstring (in place)."""
    ball, table = model.geom("ball").id, model.geom("table").id
    cup = model.body(CUP_BODY).id
    ball_partner_bodies = _bodies(model, BALL_PARTNERS)
    table_partner_bodies = _bodies(model, TABLE_PARTNERS)
    self_a, self_b = _bodies(model, SELF_A), _bodies(model, SELF_B)
    original_contype = model.geom_contype.copy()
    original_conaffinity = model.geom_conaffinity.copy()
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        collides = bool(original_contype[g] or original_conaffinity[g])
        contype, conaffinity = 0, 0
        if g == ball:
            contype = BALL_BIT
        elif g == table:
            contype, conaffinity = TABLE_BIT, BALL_BIT
        elif body == cup:
            name = model.geom(g).name
            if name.startswith(("throw_cup_tlip_", "throw_cup_twall")):
                conaffinity = TABLE_BIT                                   # table proxies
            elif original_contype[g] == CUP_COLLISION_BIT:
                conaffinity = BALL_BIT                                    # the ball pieces
                if name.startswith("throw_cup_plate_"):
                    conaffinity |= TABLE_BIT                              # the plate also meets the table
        elif collides:
            if body in ball_partner_bodies:
                conaffinity |= BALL_BIT
            if body in table_partner_bodies:
                conaffinity |= TABLE_BIT
            if body in self_a:
                contype |= SELF_BIT
            if body in self_b:
                conaffinity |= SELF_BIT
        model.geom_contype[g], model.geom_conaffinity[g] = contype, conaffinity
    return model


def widen_to_calibration(model):
    """Joint ranges of lift / elbow / wrist widened to cover the real calibrated count range (in place). The Menagerie
    ranges are ~10 deg narrower than the real arm: all three real teleop pickups (2026-11-21) drove the lift to
    814-816 counts, past the model's stop at ~924 (the replay's lift lagged the real follower by 6.9 deg median)."""
    from sim.arm import load_limits
    from sim.throw_model import counts_to_angles
    limits = load_limits()
    for motor in (2, 3, 4):
        ends = [counts_to_angles({**{m: 2048 for m in range(1, 7)}, motor: c}, calibrated=True)[motor - 1]
                for c in limits[motor]]
        low, high = sorted(ends)
        model.jnt_range[motor - 1] = [min(low, model.jnt_range[motor - 1][0]), max(high, model.jnt_range[motor - 1][1])]
    return model


def build_pickup_model(timestep=0.001, cup_collision="coarse"):
    return widen_to_calibration(set_pickup_contacts(pickup_spec(timestep, cup_collision).compile()))


@functools.cache
def ball_rest_in_cup():
    """The ball's rest position in the cup body frame (m): dropped into the level cup on the CPU, settled 2 s."""
    model = build_pickup_model()
    data = mujoco.MjData(model)
    from sim.throw_model import counts_to_angles
    pose = {1: config.THROW_STRAIGHT_PAN_COUNT, 2: 2000, 3: 2900, 4: 1250, 5: 2048, 6: 3200}  # cup ~level, high
    q = counts_to_angles(pose, calibrated=True)
    data.qpos[:6] = q
    mujoco.mj_kinematics(model, data)
    cup = model.body(CUP_BODY).id
    rotation = data.xmat[cup].reshape(3, 3)
    ball_q = model.jnt_qposadr[model.joint("ball").id]
    data.qpos[ball_q:ball_q + 3] = data.xpos[cup] + rotation @ np.array([0, 0, 0.030])
    data.qpos[ball_q + 3:ball_q + 7] = [1, 0, 0, 0]
    model.dof_damping[:6] = 1e3     # hold the arm still (no servos here)
    model.opt.gravity[:] = [0, 0, -9.81]
    for _ in range(2000):
        data.qpos[:6] = q
        data.qvel[:6] = 0
        mujoco.mj_step(model, data)
    rotation = data.xmat[cup].reshape(3, 3)
    return (data.qpos[ball_q:ball_q + 3] - data.xpos[cup]) @ rotation


__all__ = ["BALL_BIT", "BALL_RADIUS", "FORBIDDEN_ON_TABLE", "SELF_BIT", "TABLE_BIT", "apply_real_wrist_cam",
           "ball_rest_in_cup", "build_pickup_model", "pickup_spec", "set_pickup_contacts"]
