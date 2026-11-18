"""Building blocks for real-arm sessions: readiness check, Enter prompts, safety screening of
commanded poses, slow ramps, and the timed goal-streaming loop.

Moved here unchanged from experiments/pan_step_real.py, stream_test_commands.py and
stream_test_real.py (stage 3 cleanup, 2026-11-18); those files re-export them.

Exp 9 specifics still baked in (generalize when a new project needs it, with a test that the
old behaviour stays identical): ramp() runs at REACH_CONTROL_HZ, and check_sequence() checks
REACH_GOAL_BOX.
"""

import math
import time

import numpy as np

import config
from sim.arm import counts_to_sim_angles, load_limits
from sim.clearance import lowest_gripper_point
from so101.servo_bus import (ARM, GOAL_POSITION, MODE, MOTORS, PRESENT_POSITION, VOLTAGE,
                             signed, word)

RATE = config.REACH_CONTROL_HZ
LIMIT_MARGIN = 50  # counts from the calibrated range ends
HALF_COUNT_DEG = 0.5 * 360 / 4096  # rounding a goal to whole counts moves it this much at most


def check_ready(bus):
    """Before any torque-on: torque off, supply voltage in range, position mode on all joints."""
    bus.verify_torque(0)
    low, high = config.FOLLOWER_VOLTAGE_RANGE
    for motor in MOTORS:
        if not low <= bus.read(motor, VOLTAGE, 1)[0] <= high:
            raise RuntimeError(f"Unexpected follower voltage at joint {motor}")
        if bus.read(motor, MODE, 1) != b"\x00":
            raise RuntimeError(f"Joint {motor} is not in position mode")


def ask(message):
    """Wait for Enter. Returns False on Ctrl+C, so the caller can stop cleanly."""
    try:
        input(f"\n>>> {message} Press Enter (Ctrl+C to stop). ")
        return True
    except (KeyboardInterrupt, EOFError):
        print()
        return False


def check_sequence(poses, hold56):
    """Safety checks for a list of 4-motor goal poses (counts), including the straight
    joint-space path between consecutive poses. Returns (lowest gripper point m, problems)."""
    limits = load_limits()
    box = np.array(config.REACH_GOAL_BOX)
    problems, lowest = [], np.inf
    for i, pose in enumerate(poses):
        angles = np.degrees(counts_to_sim_angles({**dict(zip(ARM, pose)), **hold56}))[:4]
        for motor, count, angle, (low, high) in zip(ARM, pose, angles, box):
            lo, hi = limits[motor]
            if not lo + LIMIT_MARGIN <= count <= hi - LIMIT_MARGIN:
                problems.append(f"pose {i}: motor {motor} = {count} outside calibrated range")
            if not low - HALF_COUNT_DEG <= angle <= high + HALF_COUNT_DEG:  # goals are rounded to counts
                problems.append(f"pose {i}: motor {motor} = {angle:.1f} deg outside REACH_GOAL_BOX")
    for i in range(len(poses)):
        previous = poses[i - 1] if i > 0 else poses[i]
        for f in np.linspace(0, 1, config.STREAM_PATH_CHECK_POINTS):
            point = np.round((1 - f) * np.array(previous) + f * np.array(poses[i])).astype(int)
            z, _ = lowest_gripper_point({**dict(zip(ARM, point.tolist())), **hold56})
            lowest = min(lowest, z)
    if lowest < config.MIN_CLEARANCE_M:
        problems.append(f"gripper comes to {lowest * 100:.1f} cm of the table "
                        f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm)")
    return lowest, problems


def ramp(from_goal, to_goal):
    """Slow straight move between tests at STREAM_RAMP_COUNTS_PER_S (fastest joint), one goal
    per control step, ending exactly at to_goal. Deterministic, so a model can replay it."""
    from_goal, to_goal = np.array(from_goal), np.array(to_goal)
    steps = math.ceil(np.max(np.abs(to_goal - from_goal)) / (config.STREAM_RAMP_COUNTS_PER_S / RATE))
    return [np.round(from_goal + (to_goal - from_goal) * (k + 1) / steps).astype(int).tolist()
            for k in range(steps)]


def write_goals(bus, goal):
    """Single-servo writes (~1 ms each, reply read). sync_write sleeps 20 ms: too slow at 30 Hz.
    Returns the time each write finished."""
    times = []
    for motor, value in zip(ARM, goal):
        bus.write(motor, GOAL_POSITION, word(int(value)))
        times.append(time.monotonic())
    return times


def play(bus, schedule, t0, log):
    """schedule: list of (t, goal, phase), t relative to t0. Reads all joints between writes
    until the last entry's time. Last entry may have goal None (end marker)."""
    # The schedule is checked before EVERY single-joint read (~1 ms), so a goal is written
    # at most ~1 ms late. Checking only after reading all 6 joints would allow ~7 ms.
    index, cycle = 0, 0
    while index < len(schedule):
        due_t, goal, phase = schedule[index]
        if time.monotonic() - t0 >= due_t:
            if goal is not None:
                times = write_goals(bus, goal)
                log["goal_writes"].append({"t_due": due_t, "t": [x - t0 for x in times],
                                           "goal": list(goal), "phase": phase})
            index += 1
            continue
        motor = MOTORS[cycle % len(MOTORS)]
        cycle += 1
        data = bus.read(motor, PRESENT_POSITION, 6)
        s = log["samples"][str(motor)]
        s["t"].append(time.monotonic() - t0)  # after the reply: ~0.5 ms after the servo sampled
        s["position"].append(signed(int.from_bytes(data[0:2], "little"), 15))
        s["speed"].append(signed(int.from_bytes(data[2:4], "little"), 15))
        s["load"].append(signed(int.from_bytes(data[4:6], "little"), 10))
