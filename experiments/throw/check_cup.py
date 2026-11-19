"""Reproduce the cup fit and throw checks with python -m experiments.throw.check_cup."""

import mujoco
import numpy as np

import config
from experiments.throw.f3_plan import load_forecast, screen_path
from hardware.throw_cup.geometry import RADIUS
from sim.arm import COUNTS_TO_RAD
from sim.servo_v2 import ArmServos
from sim.throw_cup import CUP_BODY, MOVING_JAW
from sim.throw_frame import to_ruler
from sim.throw_model import BALL_RADIUS, counts_to_angles, gripper_count_to_rad, gripper_rad_to_count
from sim.throw_sim import OPEN_GOAL_COUNT, P_GAIN, ThrowSim

# Goal counts for lift, elbow, wrist. Aim each motion straight and to both sides
# with the given pan offset applied before the throw. The moving jaw stays open.
TRAY_MOTIONS = {
    "near": ((1358, 2393, 3150), 155, 0.225),
    "middle": ((1608, 1743, 3200), 115, 0.29),
    "far": ((1958, 2043, 2900), 100, 0.355),
}


def check_seating(start):
    normal = ThrowSim(cup=True, calibrated=True)
    low_friction = ThrowSim(cup=True, calibrated=True, jaw_friction_scale=0.6)
    whole_tilt = round(np.deg2rad(10) / COUNTS_TO_RAD)
    rests = []
    for sim, delta in [(normal, 0), (low_friction, -whole_tilt),
                       (low_friction, 0), (low_friction, whole_tilt)]:
        pose = {**start, 4: start[4] + delta}
        result = sim.seat_cup(pose)
        assert result["ok"], (delta, result)
        assert sim.mount_distance() >= 0.02
        rests.append(result["rest_in_gripper_m"])
        friction = "nominal" if sim is normal else "0.6x friction"
        print(f"Seat {np.rad2deg(delta * COUNTS_TO_RAD):+.1f}° ({friction})",
              (rests[-1] * 1000).round(2), "mm in gripper frame")
    assert np.max(np.linalg.norm(np.asarray(rests) - rests[0], axis=1)) < 0.002
    return normal


def jaw_closure(sim, start):
    """Sweep the real joint range with the ball pinned at its simulated seat."""
    seated = sim.seat_cup(start)
    assert seated["ok"], seated
    m, d = sim.model, sim.data
    jaw = m.body(MOVING_JAW).id
    joint = m.joint("gripper")
    lower_count = int(np.ceil(gripper_rad_to_count(joint.range[0])))
    first_touch = {}
    for count in range(OPEN_GOAL_COUNT, lower_count - 1, -1):
        d.qpos[joint.qposadr[0]] = gripper_count_to_rad(count)
        mujoco.mj_forward(m, d)
        for contact in d.contact:
            first, second = m.geom_bodyid[contact.geom]
            if jaw in (first, second) and contact.dist <= 0:
                other = second if first == jaw else first
                first_touch.setdefault(other, count)
        if sim.ball_body in first_touch and sim.cup_body in first_touch:
            break

    ball_count = first_touch[sim.ball_body]
    cup_count = first_touch[sim.cup_body]
    d.qpos[joint.qposadr[0]] = gripper_count_to_rad(ball_count)
    mujoco.mj_forward(m, d)
    jaw_meshes = [g for g in range(m.ngeom) if m.geom_bodyid[g] == jaw
                  and m.geom_group[g] == 4 and m.geom_contype[g]]
    clearance = min(mujoco.mj_geomDistance(m, d, g, c, 0.1, None)
                    for g in jaw_meshes for c in sim.cup_geoms)
    assert ball_count > cup_count and clearance > 0.015
    print(f"Closure first reaches ball at {ball_count} counts with {clearance * 1000:.1f} mm "
          f"cup clearance. First cup contact at {cup_count} counts.")
    return ball_count, cup_count


def check_pickup(sim, start, ball_count, cup_count):
    """Close within the contact-free travel, then lift the clamped ball in sim."""
    seated = sim.seat_cup(start)
    assert seated["ok"], seated
    m, d = sim.model, sim.data
    jaw = m.body(MOVING_JAW).id
    clamp = ball_count - 16  # small preload past first ball contact
    assert clamp > cup_count + 30
    initial_height = d.xpos[sim.ball_body, 2]
    q = d.qpos[:6].copy()
    servo = ArmServos(m, range(6), P_GAIN, sim.params)
    servo.reset(q)
    closed = counts_to_angles({**start, 6: clamp}, calibrated=True)
    speed = config.THROW_F3_GRIPPER_COUNTS_PER_S * COUNTS_TO_RAD
    ramp_s = (q[5] - closed[5]) / speed
    lifted = counts_to_angles({**start, 2: start[2] - 100, 6: clamp}, calibrated=True)
    for tick in range(round((ramp_s + 1.2) / m.opt.timestep)):
        t = tick * m.opt.timestep
        if t < ramp_s + 0.2:
            target = closed.copy()
            target[5] = max(closed[5], q[5] - speed * t)
        else:
            target = lifted
        sim._step(servo, target)
        assert all({jaw, sim.cup_body} != set(m.geom_bodyid[c.geom]) for c in d.contact)
    assert sim._ball_contacts() == {jaw, sim.cup_body}
    height_gain = d.xpos[sim.ball_body, 2] - initial_height
    assert height_gain > 0.01
    print(f"Limited close and lift held the ball through {height_gain * 1000:.1f} mm of rise.")


def rim_clearance(x, y, z):
    """Ball clearance from the tray's four idealized vertical walls."""
    near, far = config.THROW_F3_TRAY_X
    half_width = config.THROW_F3_TRAY_HALF_WIDTH
    distance_x = np.minimum(abs(x - near), abs(x - far))
    distance_y = abs(abs(y) - half_width)
    outside_x = np.maximum(np.maximum(near - x, x - far), 0)
    outside_y = np.maximum(abs(y) - half_width, 0)
    horizontal = np.minimum(np.hypot(distance_x, outside_y), np.hypot(distance_y, outside_x))
    above_rim = np.maximum(z - config.THROW_F3_TRAY_RIM_M, 0)
    return np.min(np.hypot(horizontal, above_rim) - BALL_RADIUS)


def check_tray(sim, start):
    x_near, x_far = config.THROW_F3_TRAY_X
    y_edge = config.THROW_F3_TRAY_HALF_WIDTH
    for zone, (arm_goals, offset, expected_x) in TRAY_MOTIONS.items():
        goal = dict(zip((2, 3, 4), arm_goals))
        for aim, pan in (("left", -offset), ("centre", 0), ("right", offset)):
            pose = {**start, 1: start[1] + pan}
            result = sim.run_cup(pose, goal, record=True)
            assert result["ok"] and result["landing"] is not None, (zone, aim, result["ok"])
            assert result["touched"] == [CUP_BODY] and result["min_mount_distance_m"] >= 0.02
            tipward, lateral, _ = result["release_in_cup_m"]
            assert tipward >= 0.8 * RADIUS / 1000 and abs(lateral) < 0.006
            assert result["lowest_gripper_m"] >= config.THROW_F3_TRAY_RIM_M + config.MIN_CLEARANCE_M
            _, _, issues = screen_path(pose, {**pose, **goal}, "cup trial")
            assert not issues, issues

            trajectory = result["trace"]["ball"]
            x, y = to_ruler(trajectory[:, :2]).T
            assert x_near + BALL_RADIUS < x[-1] < x_far - BALL_RADIUS
            assert abs(y[-1]) < y_edge - BALL_RADIUS and abs(x[-1] - expected_x) < 0.015
            min_y, max_y = {"left": (0.025, y_edge), "centre": (-0.015, 0.015),
                            "right": (-y_edge, -0.025)}[aim]
            assert min_y < y[-1] < max_y
            gap = rim_clearance(x, y, trajectory[:, 2])
            assert gap >= 0.005, (zone, aim, gap)
            print(f"{zone} {aim}: landed {(x[-1] - config.THROW_F3_EDGE_X) * 100:.1f} cm "
                  f"from the base edge, y {y[-1] * 100:+.1f} cm, rim gap {gap * 1000:.1f} mm.")


def main():
    start = {**load_forecast("throw_f3c")["start"], 6: OPEN_GOAL_COUNT}
    sim = check_seating(start)
    contacts = jaw_closure(sim, start)
    check_pickup(sim, start, *contacts)
    check_tray(sim, start)


if __name__ == "__main__":
    main()
