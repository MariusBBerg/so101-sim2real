"""Throw F1, step 2: large single-joint steps on the real arm (no ball).

Do NOT run before data/throw_f1/forecast_v2.json is committed and its sha256 is in LAB_NOTES.

Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.throw.f1_speed_real
Output: data/throw_f1/real/<run name>.json, one per run. A log is never overwritten: runs that
already have a log are skipped, so a stopped session continues where it stopped.

Sequence:
  1. You hold the arm near the ready pose (printed). Before torque on, every motion of the
     session is screened: calibrated ranges and sim table clearance (>= 5 cm) on the ramps and
     on each step plus THROW_F1_OVERSHOOT_MARGIN past both ends. Roll and gripper at their real
     readings; wrist_roll must be within THROW_F1_ROLL_TOL_DEG of straight.
  2. Torque on (goal = held pose); you let go. Acceleration and goal speed 0 (unprofiled steps,
     as exp 1-11), P = THROW_F1_P_GAIN on motors 1-4. Roll and gripper are never commanded.
  3. Per joint (wrist, elbow, shoulder lift), after Enter: slow ramp to its start pose. Then per
     run, after Enter: hold, step, back (config THROW_F1_HOLD_*). The moving joint is read every
     other bus read (~1 kHz), the other arm joints in turn between.
  4. Ramp to the ready pose; you hold the arm; torque off; original settings restored.
If a joint leaves its screened range during a run, the session stops after that run.
"""

import hashlib
import json
import time

import serial

import config
from experiments.throw.f1_plan import (arm_part, edge_metrics, end_pose, runs, screen_session,
                                       step_envelope)
from so101.servo_bus import (ACCELERATION, ARM, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS,
                             P_GAIN, PRESENT_POSITION, VOLTAGE, ServoBus, signed, word)
from so101.session import RATE, ask, check_ready, play, ramp

TORQUE_LIMIT = 48  # register (2 bytes); logged, never changed
FORECAST = config.THROW_F1_DIR / "forecast_v2.json"
REAL_DIR = config.THROW_F1_DIR / "real"


def read_pose(bus):
    return {m: signed(p, 15) for m, p in bus.positions().items()}


def go(bus, from_goal, to_goal):
    """Slow ramp (STREAM_RAMP_COUNTS_PER_S) of motors 1-4, then 1 s still."""
    goals = ramp([from_goal[m] for m in ARM], [to_goal[m] for m in ARM])
    schedule = [(k / RATE, g, "ramp") for k, g in enumerate(goals)]
    schedule.append((len(goals) / RATE + 1.0, None, "end"))
    log = {"goal_writes": [], "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []}
                                          for m in MOTORS}}
    play(bus, schedule, time.monotonic(), log)


def run_step(bus, run):
    """One run. Time 0 = the step command. Returns the log."""
    motor = run["motor"]
    start = run["start"][motor]
    neighbours = [m for m in ARM if m != motor]
    schedule = [(-config.THROW_F1_HOLD_BEFORE_S, start, "hold"),
                (0.0, start + run["step"], "step"),
                (config.THROW_F1_HOLD_UP_S, start, "back")]
    end = config.THROW_F1_HOLD_UP_S + config.THROW_F1_HOLD_BACK_S
    log = {"goal_writes": [], "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []}
                                          for m in ARM}}
    t0 = time.monotonic() + config.THROW_F1_HOLD_BEFORE_S
    index, cycle = 0, 0
    while time.monotonic() - t0 < end:
        if index < len(schedule) and time.monotonic() - t0 >= schedule[index][0]:
            due, goal, phase = schedule[index]
            bus.write(motor, GOAL_POSITION, word(goal))  # single write, ~1 ms, reply read
            log["goal_writes"].append({"t_due": due, "t": time.monotonic() - t0, "goal": goal,
                                       "phase": phase})
            index += 1
            continue
        read_motor = motor if cycle % 2 == 0 else neighbours[(cycle // 2) % len(neighbours)]
        cycle += 1
        data = bus.read(read_motor, PRESENT_POSITION, 6)
        s = log["samples"][str(read_motor)]
        s["t"].append(time.monotonic() - t0)  # after the reply
        s["position"].append(signed(int.from_bytes(data[0:2], "little"), 15))
        s["speed"].append(signed(int.from_bytes(data[2:4], "little"), 15))
        s["load"].append(signed(int.from_bytes(data[4:6], "little"), 10))
    return log


def main():
    if not FORECAST.exists():
        raise SystemExit(f"No frozen forecast at {FORECAST}. Run experiments.throw.f1_forecast first.")
    forecast_sha = hashlib.sha256(FORECAST.read_bytes()).hexdigest()
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    done = [r["name"] for r in runs() if (REAL_DIR / f"{r['name']}.json").exists()]
    todo = [r for r in runs() if r["name"] not in done]
    if done:
        print("Already logged, skipped:", ", ".join(done))
    if not todo:
        print("Nothing left to run.")
        return
    ready = end_pose()
    print(f"Forecast sha256 {forecast_sha}\n{len(todo)} runs to do. "
          f"Ready pose (counts): {arm_part(ready)}")

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}  # accel ... goal speed
        original_p = {m: bus.read(m, P_GAIN, 1) for m in ARM}
        torque_limits = {m: int.from_bytes(bus.read(m, TORQUE_LIMIT, 2), "little") for m in MOTORS}
        print("Torque limit registers (logged, not changed):", torque_limits)

        if not ask("Hold the arm near the ready pose. The safety screen runs next."):
            return
        held = read_pose(bus)
        roll_tol = round(config.THROW_F1_ROLL_TOL_DEG / 360 * 4096)
        if abs(held[5] - ready[5]) > roll_tol:
            raise SystemExit(f"wrist_roll reads {held[5]}, needs {ready[5]} +- {roll_tol}. "
                             "Turn it straight and restart.")
        hold56 = {5: held[5], 6: held[6]}
        lowest, problems = screen_session(arm_part(held), hold56, todo)
        print(f"Safety screen: lowest gripper point over the whole session {lowest * 100:.1f} cm")
        if problems:
            print("\n".join(problems))
            raise SystemExit("Refused: fix the problems above (no torque was switched on).")

        torque_on = False
        try:
            if not ask("Keep holding. Torque switches ON next (the arm holds where it is)."):
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((config.THROW_F1_P_GAIN,)) for m in ARM})
            for m in ARM:
                if bus.read(m, P_GAIN, 1)[0] != config.THROW_F1_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            bus.goals(held)  # goal = where it is, so nothing jumps at torque-on
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            if not ask("Torque is ON. Let go gently. From now on keep hands, face and objects "
                       "out of the arm's reach (~45 cm around the base) during every motion."):
                return
            previous = arm_part(held)
            stop = False
            for joint in config.THROW_F1_JOINTS:
                joint_runs = [r for r in todo if r["motor"] == joint["motor"]]
                if stop or not joint_runs:
                    continue
                start = arm_part(joint_runs[0]["start"])
                if not ask(f"Next: slow ramp to the start pose for motor {joint['motor']}: {start}."):
                    break
                go(bus, previous, start)
                previous = start
                for run in joint_runs:
                    degrees = run["amplitude"] * 360 / 4096
                    if not ask(f"{run['name']}: motor {run['motor']} steps {run['step']:+d} counts "
                               f"({degrees:.0f} deg) FAST, waits 2 s, steps back. Stand clear."):
                        stop = True
                        break
                    voltage_before = bus.read(run["motor"], VOLTAGE, 1)[0]
                    pose_before = read_pose(bus)
                    log = run_step(bus, run)
                    voltage_after = bus.read(run["motor"], VOLTAGE, 1)[0]
                    pose_after = read_pose(bus)
                    s = log["samples"][str(run["motor"])]
                    low, high = step_envelope(run)
                    left = [m for m in ARM if log["samples"][str(m)]["position"] and m != run["motor"]
                            and max(abs(p - start[m]) for p in log["samples"][str(m)]["position"])
                            > config.THROW_F1_OVERSHOOT_MARGIN]
                    inside = min(s["position"]) >= low and max(s["position"]) <= high and not left
                    log["meta"] = {
                        "run": run, "p_gain": config.THROW_F1_P_GAIN, "forecast_sha256": forecast_sha,
                        "held_pose": held, "pose_before": pose_before, "pose_after": pose_after,
                        "voltage_before": voltage_before, "voltage_after": voltage_after,
                        "torque_limits": torque_limits, "inside_envelope": inside,
                        "moving_joint_rate_hz": len(s["t"]) / (s["t"][-1] - s["t"][0]),
                        "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                    with open(REAL_DIR / f"{run['name']}.json", "x") as f:  # never overwrite
                        json.dump(log, f)
                    peak = edge_metrics(s["t"], s["position"], start[run["motor"]],
                                        start[run["motor"]] + run["step"])["peak_speed"]
                    print(f"  saved; {log['meta']['moving_joint_rate_hz']:.0f} Hz, peak speed "
                          f"{peak:.0f} counts/s ({peak * 360 / 4096:.0f} deg/s), "
                          f"voltage {voltage_before / 10:.1f} -> {voltage_after / 10:.1f} V")
                    if not inside:
                        print("  A joint LEFT its screened range. Stopping the session.")
                        stop = True
                        break
            print("Ramping to the ready pose.")
            go(bus, previous, arm_part(ready))
        finally:
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(P_GAIN, original_p)
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)


if __name__ == "__main__":
    main()
