"""Throw F2: how long from an "open" command until the jaws clear the ball (no ball used).

Calibrates one sim parameter (release delay) for RL training; not a thesis test.
Run it in your own terminal, from the repo root:
    .venv/bin/python -m experiments.throw.f2_gripper_real
Output: data/throw_f2/real/<run>.json (never overwritten; existing runs are skipped).
Then: .venv/bin/python -m experiments.throw.f2_analyze

Sequence: you hold the arm; the ramp to THROW_F2_ARM_DEG is screened (range + 5 cm clearance)
before torque on; torque on at the held pose; slow ramp of motors 1-4 there, then the gripper
slowly to THROW_F2_CLOSED. Per run (after one Enter for all): 1 s at closed, open step to the
goal, 1 s, then a slow close back. Gripper only: acceleration and goal speed 0, its own P and
torque limit unchanged (logged). Ends by ramping to the ready pose; you hold; torque off.
"""

import json
import time

import numpy as np
import serial

import config
from experiments.throw.f1_plan import arm_part, end_pose, nominal_pose, screen_path
from so101.servo_bus import (ACCELERATION, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN,
                             PRESENT_POSITION, ServoBus, signed, word)
from so101.session import ask, check_ready
from experiments.throw.f1_speed_real import go, read_pose

GRIPPER = 6
REAL_DIR = config.THROW_F2_DIR / "real"
SLOW_COUNTS_PER_S = 300


def runs():
    out = []
    for k in range(config.THROW_F2_REPEATS):
        for goal in config.THROW_F2_GOALS:
            out.append({"name": f"rep{k}_goal{goal}", "goal": goal})
    return out


def slow_gripper(bus, from_count, to_count):
    steps = max(1, int(abs(to_count - from_count) / SLOW_COUNTS_PER_S * 50))
    for k in range(1, steps + 1):
        bus.write(GRIPPER, GOAL_POSITION, word(round(from_count + (to_count - from_count) * k / steps)))
        time.sleep(0.02)
    time.sleep(0.3)


def open_step(bus, goal):
    """Gripper only, read every bus cycle (~2 kHz). Time 0 = the open command."""
    log = {"t": [], "position": [], "speed": [], "load": [], "goal_writes": []}
    t0 = time.monotonic() + config.THROW_F2_HOLD_S
    written = False
    while time.monotonic() - t0 < config.THROW_F2_HOLD_S:
        if not written and time.monotonic() >= t0:
            bus.write(GRIPPER, GOAL_POSITION, word(goal))
            log["goal_writes"].append({"t": time.monotonic() - t0, "goal": goal})
            written = True
            continue
        data = bus.read(GRIPPER, PRESENT_POSITION, 6)
        log["t"].append(time.monotonic() - t0)
        log["position"].append(signed(int.from_bytes(data[0:2], "little"), 15))
        log["speed"].append(signed(int.from_bytes(data[2:4], "little"), 15))
        log["load"].append(signed(int.from_bytes(data[4:6], "little"), 10))
    return log


def main():
    assert max(config.THROW_F2_GOALS) <= config.THROW_GRIPPER_MAX_GOAL, "goal past the strip stop"
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs() if not (REAL_DIR / f"{r['name']}.json").exists()]
    if not todo:
        print("Nothing left to run.")
        return
    arm_goal = arm_part(nominal_pose(config.THROW_F2_ARM_DEG))
    ready = arm_part(end_pose())
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}  # accel ... goal speed
        settings = {"gripper_P": bus.read(GRIPPER, P_GAIN, 1)[0],
                    "gripper_torque_limit": int.from_bytes(bus.read(GRIPPER, 48, 2), "little")}
        print("Gripper settings (unchanged):", settings)
        if not ask("Hold the arm near the ready pose. The safety screen runs next."):
            return
        held = read_pose(bus)
        hold56 = {5: held[5], 6: held[6]}
        problems = []
        for a, b, label in ((arm_part(held), arm_goal, "ramp to test pose"),
                            (arm_goal, ready, "ramp test pose -> ready"),
                            (arm_part(held), ready, "ramp held -> ready")):
            z, found = screen_path(a, b, hold56, label)
            print(f"  {label}: lowest gripper point {z * 100:.1f} cm")
            problems += found
        if problems:
            print("\n".join(problems))
            raise SystemExit("Refused (no torque was switched on).")
        torque_on = False
        try:
            if not ask("Keep holding. Torque switches ON next."):
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.goals(held)
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            if not ask("Torque is ON. Let go gently. The arm ramps up to the test pose next."):
                return
            go(bus, arm_part(held), arm_goal)
            slow_gripper(bus, held[6], config.THROW_F2_CLOSED)
            if ask(f"{len(todo)} gripper openings follow (about {len(todo) * 4} s). "
                   "Keep fingers away from the jaws."):
                for run in todo:
                    log = open_step(bus, run["goal"])
                    log["meta"] = {"run": run, "closed": config.THROW_F2_CLOSED, "arm_goal": arm_goal,
                                   "pose_before": read_pose(bus), "settings": settings,
                                   "rate_hz": len(log["t"]) / (log["t"][-1] - log["t"][0]),
                                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                    with open(REAL_DIR / f"{run['name']}.json", "x") as f:  # never overwrite
                        json.dump(log, f)
                    t, q = np.array(log["t"]), np.array(log["position"])
                    cross = t[(t > 0) & (q >= config.THROW_F2_RELEASE)]
                    print(f"  {run['name']}: clears {config.THROW_F2_RELEASE} at "
                          f"{cross[0] * 1000:.0f} ms" if len(cross) else f"  {run['name']}: never cleared")
                    slow_gripper(bus, run["goal"], config.THROW_F2_CLOSED)
            print("Ramping to the ready pose.")
            go(bus, arm_goal, ready)
        finally:
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)


if __name__ == "__main__":
    main()
