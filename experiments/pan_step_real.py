"""Step response of one follower joint on the real arm.

Works in any pose, including raised ones where the arm falls without torque.
The script waits for Enter before switching torque on, before stepping, and before
switching torque off, so you can hold the arm at those moments.
Every joint holds its pose; only STEP_MOTOR moves: hold -> start + amplitude -> back.
This repeats for every P value and amplitude. Original servo settings are restored.

Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.pan_step_real
Output: config.STEP_DATA_DIR/pan_step_real_P<P>_A<amplitude>.json
"""

import json
import time

import serial

import config
from sim.clearance import lowest_gripper_point
from so101.servo_bus import BAUDRATE, MOTORS, ServoBus, word

# Register addresses (Feetech STS3215)
P_GAIN = 21
MODE = 33
ACCELERATION = 41
GOAL_POSITION = 42
GOAL_SPEED = 46
PRESENT_POSITION = 56  # followed by present speed (58) and present load (60)
VOLTAGE = 62


def signed(raw, sign_bit):
    """Feetech stores signed values as sign bit + magnitude, not two's complement."""
    magnitude = raw & ((1 << sign_bit) - 1)
    return -magnitude if raw & (1 << sign_bit) else magnitude


def load_limits():
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    return {item["id"]: (item["range_min"], item["range_max"]) for item in calibration.values()}


def check_ready(bus):
    bus.verify_torque(0)
    low, high = config.FOLLOWER_VOLTAGE_RANGE
    for motor in MOTORS:
        if not low <= bus.read(motor, VOLTAGE, 1)[0] <= high:
            raise RuntimeError(f"Unexpected follower voltage at joint {motor}")
        if bus.read(motor, MODE, 1) != b"\x00":
            raise RuntimeError(f"Joint {motor} is not in position mode")


def run_step(bus, motor, commanded_start, p_gain, amplitude):
    """Hold the pose, step one motor, log its position. Assumes torque is on.
    commanded_start is the goal where the user held the arm, NOT the sagged position
    measured after letting go: re-using the sagged position as goal would sag again."""
    bus.sync_write(P_GAIN, {motor: bytes((p_gain,))})
    if bus.read(motor, P_GAIN, 1)[0] != p_gain:
        raise RuntimeError("P gain did not take effect")
    time.sleep(0.5)  # settle at the new gain

    start = commanded_start
    schedule = [
        (0.0, start),
        (config.STEP_HOLD_BEFORE, start + amplitude),
        (config.STEP_HOLD_BEFORE + config.STEP_HOLD_UP, start),
    ]
    duration = config.STEP_HOLD_BEFORE + config.STEP_HOLD_UP + config.STEP_HOLD_BACK

    log = {"t": [], "goal": [], "position": [], "speed": [], "load": [], "snapshots": []}
    # Full-pose snapshots during holds (a ~3 ms gap in logging while nothing moves):
    # shows how much the OTHER joints sag or get pushed.
    snapshot_times = [config.STEP_HOLD_BEFORE - 0.1,
                      config.STEP_HOLD_BEFORE + config.STEP_HOLD_UP - 0.1, duration - 0.1]
    next_index = 0
    goal = start
    t0 = time.monotonic()
    while True:
        t = time.monotonic() - t0
        if t >= duration:
            break
        if next_index < len(schedule) and t >= schedule[next_index][0]:
            goal = schedule[next_index][1]
            # Single-servo write: waits ~1 ms for the status reply instead of
            # sync_write's 20 ms sleep, so logging continues right through the step.
            bus.write(motor, GOAL_POSITION, word(goal))
            next_index += 1
        if snapshot_times and t >= snapshot_times[0]:
            snapshot_times.pop(0)
            log["snapshots"].append({"t": t, "pose": {m: signed(p, 15) for m, p in bus.positions().items()}})
        data = bus.read(motor, PRESENT_POSITION, 6)
        log["t"].append(t)
        log["goal"].append(goal)
        log["position"].append(signed(int.from_bytes(data[0:2], "little"), 15))
        log["speed"].append(signed(int.from_bytes(data[2:4], "little"), 15))
        log["load"].append(signed(int.from_bytes(data[4:6], "little"), 10))
    return log


def ask(message):
    """Wait for Enter. A Ctrl+C here counts as Enter, so the shutdown still runs."""
    try:
        input(f"\n>>> {message} Press Enter. ")
    except (KeyboardInterrupt, EOFError):
        print()


def main():
    motor = config.STEP_MOTOR
    limits = load_limits()
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}  # accel, goal pos, time, speed
        original_p = bus.read(motor, P_GAIN, 1)
        ask("Hold the arm in the test pose.")
        held_pose = {m: signed(p, 15) for m, p in bus.positions().items()}
        lower, upper = limits[motor]
        furthest = config.STEP_DIRECTION * max(config.STEP_AMPLITUDES)
        if not lower + 50 <= held_pose[motor] + furthest <= upper - 50:
            raise RuntimeError("Step target is too close to the calibrated limit")
        clearance, gravity = lowest_gripper_point(held_pose, motor, furthest)
        print(f"Sim check: gripper lowest point at the largest step = {clearance * 100:.1f} cm "
              f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm); gravity pulls with {gravity:+.2f} N*m")
        if clearance < config.MIN_CLEARANCE_M:
            raise RuntimeError("Gripper would get too close to the table. Raise the arm and retry.")
        torque_on = False
        try:
            # Accel 0 and speed 0 mean "no motion profile": a true step command.
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.goals(held_pose)  # goal = where it is, so nothing jumps at torque-on
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            ask("Torque is ON and holding. Let go gently, keep your hand near.")
            # Re-read after letting go: gravity-loaded joints sag a few counts.
            start_pose = {m: signed(p, 15) for m, p in bus.positions().items()}
            print("Start pose:", start_pose, flush=True)
            for p_gain in config.STEP_P_VALUES:
                for amplitude in config.STEP_AMPLITUDES:
                    print(f"Step test, P={p_gain}, amplitude={amplitude} ...", flush=True)
                    step = config.STEP_DIRECTION * amplitude
                    log = run_step(bus, motor, held_pose[motor], p_gain, step)
                    log["meta"] = {"motor": motor, "p_gain": p_gain, "amplitude": amplitude,
                                   "direction": config.STEP_DIRECTION, "held_pose": held_pose,
                                   "start_pose": start_pose, "samples": len(log["t"]),
                                   "rate_hz": len(log["t"]) / log["t"][-1]}
                    config.STEP_DATA_DIR.mkdir(parents=True, exist_ok=True)
                    path = config.STEP_DATA_DIR / f"pan_step_real_P{p_gain}_A{amplitude}.json"
                    path.write_text(json.dumps(log))
                    print(f"  {log['meta']['samples']} samples at {log['meta']['rate_hz']:.0f} Hz", flush=True)
            bus.goals(held_pose)
            time.sleep(1.0)
        finally:
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(P_GAIN, {motor: original_p})
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)


if __name__ == "__main__":
    main()
