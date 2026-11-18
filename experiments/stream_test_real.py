"""Streamed-goal test, step 2: replay the command files on the real arm (30 Hz, open loop).

Do NOT run until v1 and v2 predictions for the exact command files are frozen (digests in
each log's meta tie the data to the files).

Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.stream_test_real
Runs every command file in data/stream_test/commands/ (run_order()) that has NO real log yet:
files with a log in data/stream_test/real/<batch>/ are skipped and listed. A real log is never
overwritten. So batch 1 can run now and batch 2 in a later session, and a stopped session
continues where it stopped.
Output: data/stream_test/real/<batch>/<name>.json, one per command file.

Sequence (deterministic, so a model can replay it exactly):
  1. You hold the arm near the ready pose (printed). All safety checks run on every commanded
     pose before torque goes on: calibrated ranges, REACH_GOAL_BOX, and sim clearance on every
     goal and on points between consecutive goals (roll and gripper at their real readings).
  2. Torque on, goal = held pose. You let go. P = file p_gain on motors 1-4, acceleration and
     goal speed 0 on all motors. Roll (5) and gripper (6) keep goal = their reading: never moved.
  3. Slow ramp (STREAM_RAMP_COUNTS_PER_S) to the ready pose, hold 2 s.
  4. Per file still to run, in run_order(), after Enter: ramp from the previous goal of THIS
     session (home for the first) to the file's start (empty if already there), pre-hold,
     stream goals[k] at t = k / rate_hz, post-hold.
     Logged from the ramp on: time 0 = goals[0] sent; ramp and pre-hold at negative times.
  5. Ramp back to the ready pose. You hold the arm; torque off; settings restored.
"""

import hashlib
import json
import time

import numpy as np
import serial

import config
from experiments.pan_step_real import (ACCELERATION, GOAL_POSITION, GOAL_SPEED, P_GAIN,
                                       PRESENT_POSITION, check_ready, signed)
from experiments.stream_test_commands import ARM, check_sequence, ramp, run_order
from so101.servo_bus import BAUDRATE, MOTORS, ServoBus, word

SETTLE_AT_READY_S = 2.0


def ask(message):
    """Wait for Enter. Returns False on Ctrl+C, so the caller can stop cleanly."""
    try:
        input(f"\n>>> {message} Press Enter (Ctrl+C to stop). ")
        return True
    except (KeyboardInterrupt, EOFError):
        print()
        return False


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


def run_file(bus, command, previous_goal):
    """One test. Returns its log; the last goal stays active on the arm."""
    rate = command["rate_hz"]
    ramp_goals = ramp(previous_goal, command["start"])
    pre = command["pre_hold_s"]
    ramp_start = -pre - len(ramp_goals) / rate
    schedule = [(ramp_start + k / rate, g, "ramp") for k, g in enumerate(ramp_goals)]
    schedule.append((-pre, command["start"], "pre_hold"))
    schedule += [(k / rate, g, "stream") for k, g in enumerate(command["goals"])]
    end = len(command["goals"]) / rate + command["post_hold_s"]
    schedule.append((end, None, "end"))
    log = {"goal_writes": [], "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []}
                                          for m in MOTORS}}
    t0 = time.monotonic() - ramp_start  # so that schedule time ramp_start is "now"
    play(bus, schedule, t0, log)
    late = [w["t"][0] - w["t_due"] for w in log["goal_writes"] if w["phase"] == "stream"]
    log["timing"] = {"stream_write_late_ms_mean": 1000 * float(np.mean(late)),
                     "stream_write_late_ms_max": 1000 * float(np.max(late)),
                     "samples_per_joint_hz": len(log["samples"]["1"]["t"]) / (end - ramp_start)}
    return log


def main():
    names = run_order()
    commands = {}
    for name in names:
        raw = (config.STREAM_COMMAND_DIR / f"{name}.json").read_bytes()
        commands[name] = json.loads(raw)
        commands[name]["sha256"] = hashlib.sha256(raw).hexdigest()
    if not names:
        raise RuntimeError("No command files. Run experiments.stream_test_commands first.")
    p_gains = {c["p_gain"] for c in commands.values()}
    if len(p_gains) != 1:
        raise RuntimeError(f"Command files disagree on p_gain: {p_gains}")
    p_gain = p_gains.pop()
    done = [n for n in names if (config.STREAM_REAL_DIR / f"{n}.json").exists()]
    todo = [n for n in names if n not in done]
    if done:
        print(f"Skipping {len(done)} test(s) with a real log already (never overwritten): {', '.join(done)}")
    if not todo:
        print("Nothing left to run.")
        return
    # Home = the first test's start (batch 1: the ORIGINAL exp 9 ready pose). Not taken from
    # config, so the frozen batch 1 replays exactly even though REACH_READY_POSE has changed.
    ready = list(commands[names[0]]["start"])
    print(f"{len(todo)} test(s) to run: {', '.join(todo)}")
    print(f"Home pose, motors 1-4 (counts): {ready} (start of {names[0]})")

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}  # accel, goal pos, time, speed
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        if not ask("Hold the arm near the ready pose: upper arm forward/up, gripper above the table."):
            return
        held = {m: signed(p, 15) for m, p in bus.positions().items()}
        far = {m: held[m] - r for m, r in zip(ARM, ready) if abs(held[m] - r) > config.STREAM_MAX_FROM_READY}
        if far:
            raise RuntimeError(f"Held pose too far from the ready pose (counts off): {far}")

        # Safety checks on everything that will be commanded, before torque on.
        hold56 = {5: held[5], 6: held[6]}
        sequence = [[held[m] for m in ARM]] + ramp([held[m] for m in ARM], ready) + [ready]
        previous = ready
        for name in todo:
            c = commands[name]
            sequence += ramp(previous, c["start"]) + [c["start"]] + c["goals"]
            previous = c["goals"][-1]
        sequence += ramp(previous, ready)
        print(f"Checking {len(sequence)} commanded poses (and the paths between them) ...", flush=True)
        lowest, problems = check_sequence(sequence, hold56)
        if problems:
            raise RuntimeError("Safety check failed:\n  " + "\n  ".join(problems[:10]))
        print(f"OK: lowest gripper point {lowest * 100:.1f} cm (minimum {config.MIN_CLEARANCE_M * 100:.0f} cm)")

        torque_on = False
        try:
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.goals(held)  # goal = where it is, so nothing jumps at torque-on
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            if not ask("Torque is ON and holding. Let go gently, keep your hand near."):
                return
            bus.sync_write(P_GAIN, {m: bytes((p_gain,)) for m in ARM})
            for m in ARM:
                if bus.read(m, P_GAIN, 1)[0] != p_gain:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")

            print("Moving slowly to the ready pose ...", flush=True)
            scratch = {"goal_writes": [], "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []}
                                                      for m in MOTORS}}
            start_goals = ramp([held[m] for m in ARM], ready)
            schedule = [(k / config.REACH_CONTROL_HZ, g, "ramp") for k, g in enumerate(start_goals)]
            schedule.append((len(start_goals) / config.REACH_CONTROL_HZ + SETTLE_AT_READY_S, None, "end"))
            play(bus, schedule, time.monotonic(), scratch)

            config.STREAM_REAL_DIR.mkdir(parents=True, exist_ok=True)
            previous = ready
            for i, name in enumerate(todo):
                c = commands[name]
                path = config.STREAM_REAL_DIR / f"{name}.json"  # name = "<batch>/<test>"
                if path.exists():
                    raise RuntimeError(f"{path} appeared during the session: refusing to overwrite")
                if not ask(f"Next: {name} ({i + 1}/{len(todo)}): {c['description']}."):
                    break
                log = run_file(bus, c, previous)
                previous = c["goals"][-1]
                log["meta"] = {"name": name, "command_sha256": c["sha256"], "order": names.index(name),
                               "run_order": names, "session_tests": todo, "skipped": done,
                               "held_pose": held, "p_gain": p_gain,
                               "ready": ready, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "x") as f:  # "x": fails instead of overwriting
                    f.write(json.dumps(log))
                print(f"  saved. Goal writes late by {log['timing']['stream_write_late_ms_mean']:.1f} ms mean, "
                      f"{log['timing']['stream_write_late_ms_max']:.1f} max; "
                      f"{log['timing']['samples_per_joint_hz']:.0f} samples/s per joint", flush=True)

            print("Moving slowly back to the ready pose ...", flush=True)
            back = ramp(previous, ready)
            schedule = [(k / config.REACH_CONTROL_HZ, g, "ramp") for k, g in enumerate(back)]
            schedule.append((len(back) / config.REACH_CONTROL_HZ + 1.0, None, "end"))
            play(bus, schedule, time.monotonic(), scratch)
        finally:
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(P_GAIN, {m: original_p[m] for m in ARM})
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)


if __name__ == "__main__":
    main()
