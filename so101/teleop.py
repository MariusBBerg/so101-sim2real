"""Leader -> follower teleoperation for the SO-101, all six joints.

Run from the repo root:  python -m so101.teleop
Stop with Ctrl+C. The follower's torque is switched off on exit.
"""

import json
import signal
import time

import serial

import config
from so101.servo_bus import BAUDRATE, ServoBus, ServoStatusError, word

LEADER_PORT = config.LEADER_PORT
FOLLOWER_PORT = config.FOLLOWER_PORT
STOP_FILE = config.STOP_FILE
COMMAND_HZ = config.COMMAND_HZ
MAX_COUNTS_PER_SECOND = config.MAX_COUNTS_PER_SECOND
MAX_TRACKING_ERROR = config.MAX_TRACKING_ERROR
LEADER_VOLTAGE_GRACE = config.LEADER_VOLTAGE_GRACE
GRIPPER = 6
JOINTS = tuple(range(1, 7))


def load_limits(path):
    calibration = json.loads(path.read_text())
    return {item["id"]: (item["range_min"], item["range_max"]) for item in calibration.values()}


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def read_positions(bus):
    readings = bus.positions()
    return {
        motor: -(raw & 0x7fff) if raw & 0x8000 else raw
        for motor, raw in readings.items()
    }


def map_position(position, source_start, target_start, source_limits, target_limits):
    position = clamp(position, *source_limits)
    if position >= source_start:
        source_end, target_end = source_limits[1], target_limits[1]
    else:
        source_end, target_end = source_limits[0], target_limits[0]
    source_span = source_end - source_start
    if source_span == 0:
        return target_start
    fraction = (position - source_start) / source_span
    return target_start + fraction * (target_end - target_start)


def stop_on_signal(_signum, _frame):
    STOP_FILE.touch()


def run(leader, follower, max_speed=MAX_COUNTS_PER_SECOND, acceleration=8,
        max_tracking_error=MAX_TRACKING_ERROR, log=None):
    """Teleoperate until STOP_FILE exists. Defaults = normal teleop. so101/teleop_fast.py passes
    higher caps for throwing. log: a dict to fill with 30 Hz samples (t, leader, follower, goal)."""
    leader_limits = load_limits(config.LEADER_CALIBRATION)
    follower_limits = load_limits(config.FOLLOWER_CALIBRATION)
    leader.verify_torque(0)
    follower.verify_torque(0)
    for motor in JOINTS:
        low, high = config.LEADER_VOLTAGE_RANGE
        if not low <= leader.read(motor, 62, 1)[0] <= high:
            raise RuntimeError(f"Unexpected Leader voltage at joint {motor}")
        low, high = config.FOLLOWER_VOLTAGE_RANGE
        if not low <= follower.read(motor, 62, 1)[0] <= high:
            raise RuntimeError(f"Unexpected Follower voltage at joint {motor}")
        if follower.read(motor, 33, 1) != b"\x00":
            raise RuntimeError(f"Follower joint {motor} is not in position mode")
    original = {motor: follower.read(motor, 41, 9) for motor in JOINTS}
    leader_start = read_positions(leader)
    follower_start = read_positions(follower)
    for motor in JOINTS:
        if not follower_limits[motor][0] <= follower_start[motor] <= follower_limits[motor][1]:
            raise RuntimeError(f"Follower joint {motor} starts outside its calibrated range")
        leader_start[motor] = clamp(leader_start[motor], *leader_limits[motor])
    previous = follower_start.copy()
    try:
        follower.sync_write(41, {motor: bytes((acceleration,)) for motor in JOINTS})
        follower.sync_write(44, {
            motor: word(0) + word(max_speed) + (
                word(min(config.GRIPPER_TORQUE_LIMIT, int.from_bytes(data[7:9], "little")))
                if motor == GRIPPER else data[7:9]
            )
            for motor, data in original.items()
        })
        follower.goals(follower_start)
        follower.torque(1)
        follower.verify_torque(1)
        print("Teleoperation active: all six joints.", flush=True)
        previous_time = time.monotonic()
        peak_motion = {motor: 0 for motor in JOINTS}
        last_report = previous_time
        voltage_error_since = None
        while not STOP_FILE.exists():
            tick = time.monotonic()
            step = max(1.0, min(0.07, tick - previous_time) * max_speed)
            previous_time = tick
            try:
                leader_positions = read_positions(leader)
            except ServoStatusError as error:
                if error.status != 0x01:
                    raise
                now = time.monotonic()
                if voltage_error_since is None:
                    print(f"Pausing commands after voltage alert on Leader joint {error.motor}.", flush=True)
                    voltage_error_since = now
                if now - voltage_error_since >= LEADER_VOLTAGE_GRACE:
                    raise RuntimeError("Leader voltage alert persisted") from error
                time.sleep(max(0.0, 1 / COMMAND_HZ - (now - tick)))
                continue
            if voltage_error_since is not None:
                print("Leader voltage alert cleared; following resumed.", flush=True)
                voltage_error_since = None
            follower_positions = read_positions(follower)
            for motor in JOINTS:
                goal = map_position(
                    leader_positions[motor],
                    leader_start[motor],
                    follower_start[motor],
                    leader_limits[motor],
                    follower_limits[motor],
                )
                current = follower_positions[motor]
                goal = clamp(goal, current - max_tracking_error, current + max_tracking_error)
                previous[motor] = clamp(goal, previous[motor] - step, previous[motor] + step)
                peak_motion[motor] = max(peak_motion[motor], abs(current - follower_start[motor]))
            goals = {motor: round(clamp(previous[motor], *follower_limits[motor])) for motor in JOINTS}
            follower.goals(goals)
            if log is not None:
                log["t"].append(tick)
                log["leader"].append(leader_positions)
                log["follower"].append(follower_positions)
                log["goal"].append(goals)
            if tick - last_report >= 3:
                print("Follower movement from start, max counts:", peak_motion, flush=True)
                last_report = tick
            time.sleep(max(0.0, 1 / COMMAND_HZ - (time.monotonic() - tick)))
    finally:
        follower.torque(0)
        try:
            follower.sync_write(41, {motor: data[:1] for motor, data in original.items()})
            follower.sync_write(44, {motor: data[3:] for motor, data in original.items()})
        finally:
            follower.torque(0)
            follower.verify_torque(0)
        print("Teleoperation stopped. All Follower motors are off.", flush=True)


def main():
    STOP_FILE.unlink(missing_ok=True)
    signal.signal(signal.SIGINT, stop_on_signal)
    signal.signal(signal.SIGTERM, stop_on_signal)
    with (
        serial.Serial(LEADER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as leader_port,
        serial.Serial(FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as follower_port,
    ):
        run(ServoBus(leader_port), ServoBus(follower_port))


if __name__ == "__main__":
    main()
