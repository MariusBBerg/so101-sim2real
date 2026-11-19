"""Throw F3 / F3b: the active frozen throw (config.THROW_F3_ACTIVE: A = F3, B = F3b) on the real arm, THROW_F3_THROWS times, with the rice ball into the flour tray.

Pre-registered (LAB_NOTES "Throw F3"); the frozen forecast is checked by sha256 before anything.
Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.throw.f3_throw_real
Output: data/throw_f3/real/throw<NN>.json, one per throw (never overwritten; a stopped session
continues with the next number). Then: .venv/bin/python -m experiments.throw.f3_score

Sequence:
  1. You hold the arm HIGH and not over the tray. Every motion of the session is screened first
     (ranges, 5 cm over the table, rim + 5 cm over the tray). If the screen refuses, change how
     you hold it and press Enter again.
  2. Torque on at the held pose; acceleration and goal speed 0, P 32 on all six motors (as the
     sim). Slow ramps: arm to the throw's start, wrist roll to the throw's roll, gripper to grip-open.
  3. Per throw: you put the ball in and hold it; Enter closes the jaws (a step to the squeeze
     count, as the sim). You let go, hands out of reach; Enter; THROW_F3 waits the settle time,
     then: gripper "open" at t_open (-69 ms), motors 2-4 step to the goal at t = 0. All six
     motors are logged (~1 kHz in turn). Then a slow return to the start pose. You measure the
     crater from the base's front edge and type x and y; smooth the flour.
  4. Slow ramps back (roll, then arm to the held pose); you hold the arm; torque off;
     the original settings are restored.
If a motor leaves its screened range during a throw, the session stops after that throw.
"""

import json
import time

import serial

import config
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_plan import (OVERSHOOT, forecast_dir, forecast_from_edge, load_forecast, screen_session,
                                       session_poses)
from so101.servo_bus import (ACCELERATION, ARM, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN,
                             PRESENT_POSITION, VOLTAGE, ServoBus, signed, word)
from so101.session import ask, check_ready

TORQUE_LIMIT = 48  # register (2 bytes); logged, never changed
ROLL, GRIPPER = 5, 6


def slow_motor(bus, motor, from_count, to_count, counts_per_s):
    """Slow straight move of one motor (50 goals per second), then 0.3 s still."""
    steps = max(1, int(abs(to_count - from_count) / counts_per_s * 50))
    for k in range(1, steps + 1):
        bus.write(motor, GOAL_POSITION, word(round(from_count + (to_count - from_count) * k / steps)))
        time.sleep(0.02)
    time.sleep(0.3)


def throw(bus, goal, t_open, open_count):
    """The throw. Time 0 = the arm's step command. Reads all six motors in turn between writes."""
    events = [(0.0, {m: goal[m] for m in (2, 3, 4)}, "step")]
    if t_open is not None:  # catapult throws (F3d) never command the gripper
        events = sorted(events + [(t_open, {GRIPPER: open_count}, "open")], key=lambda e: e[0])
    log = {"goal_writes": [], "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []}
                                          for m in MOTORS}}
    t0 = time.monotonic() + config.THROW_F3_LOG_BEFORE_S
    index, cycle = 0, 0
    while time.monotonic() - t0 < config.THROW_F3_LOG_AFTER_S:
        if index < len(events) and time.monotonic() - t0 >= events[index][0]:
            due, goals, phase = events[index]
            for motor, value in goals.items():  # single writes, ~1 ms each, reply read
                bus.write(motor, GOAL_POSITION, word(value))
                log["goal_writes"].append({"t_due": due, "t": time.monotonic() - t0, "motor": motor,
                                           "goal": value, "phase": phase})
            index += 1
            continue
        motor = MOTORS[cycle % len(MOTORS)]
        cycle += 1
        data = bus.read(motor, PRESENT_POSITION, 6)
        s = log["samples"][str(motor)]
        s["t"].append(time.monotonic() - t0)  # after the reply
        s["position"].append(signed(int.from_bytes(data[0:2], "little"), 15))
        s["speed"].append(signed(int.from_bytes(data[2:4], "little"), 15))
        s["load"].append(signed(int.from_bytes(data[4:6], "little"), 10))
    return log


def left_envelope(log, start, goal):
    """Motors that left their screened range during the throw (arm 1-5 only)."""
    out = []
    for m in (1, 2, 3, 4, 5):
        positions = log["samples"][str(m)]["position"]
        low = min(start[m], goal[m]) - OVERSHOOT
        high = max(start[m], goal[m]) + OVERSHOOT
        if positions and (min(positions) < low or max(positions) > high):
            out.append(m)
    return out


def ask_landing():
    """The crater, typed by the user. Returns (dict, keep going?)."""
    print("Measure the crater CENTRE with the ruler:\n"
          "  x = cm straight out from the base's front edge,\n"
          "  y = cm sideways from the centre line, + = LEFT (seen from behind the robot).\n"
          "Type 'x y' (e.g. '25.5 0.5'), or a few words if it did not land in the flour.")
    try:
        text = input(">>> landing: ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        return {"text": None, "x_cm": None, "y_cm": None}, False
    parts = text.replace(",", " ").split()
    try:
        x, y = float(parts[0]), float(parts[1])
        if len(parts) != 2:
            raise ValueError
        return {"text": text, "x_cm": x, "y_cm": y}, True
    except (ValueError, IndexError):
        return {"text": text, "x_cm": None, "y_cm": None}, True


def main():
    forecast = load_forecast()
    seq = forecast["sequence"]
    start, goal, t_open = forecast["start"], forecast["goal"], forecast["throw"]["t_open"]
    catapult = forecast["throw"].get("mode") == "catapult"  # F3d: gripper open throughout
    assert seq["open_goal_count"] <= config.THROW_GRIPPER_MAX_GOAL, "open goal past the strip stop"
    assert seq["p_gain"] == 32
    real_dir = forecast_dir() / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    done = sorted(p.stem for p in real_dir.glob("throw*.json"))
    if len(done) >= config.THROW_F3_THROWS:
        print(f"{len(done)} throws logged already. Nothing left to run.")
        return
    x_cm, y_cm = forecast_from_edge(forecast)
    print(f"Forecast {forecast['name']}: sha256 OK. Throws logged so far: {len(done)}.\n"
          f"Start (counts): {start}\nGoal (2-4): {[goal[m] for m in (2, 3, 4)]}, "
          f"gripper open at {t_open * 1000:+.0f} ms.\n"
          f"The flour tray must be in place: near side 11.5 cm from the base's front edge, centred.")
    try:
        text = input(">>> Optional: front edge of the base -> pan axis, in cm (sim 2.6), or Enter to skip: ")
        edge_to_axis_cm = float(text) if text.strip() else None
    except (KeyboardInterrupt, EOFError):
        return
    except ValueError:
        edge_to_axis_cm = None

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}  # accel ... goal speed
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        torque_limits = {m: int.from_bytes(bus.read(m, TORQUE_LIMIT, 2), "little") for m in MOTORS}
        print("P gains before:", {m: p[0] for m, p in original_p.items()},
              "\nTorque limit registers (logged, not changed):", torque_limits)

        while True:
            if not ask("Hold the arm HIGH: gripper well above the table, not reaching out over the "
                       "tray. The safety screen runs next."):
                return
            held = read_pose(bus)
            table, tray, problems = screen_session(held, forecast)
            print(f"Safety screen: gripper >= {table * 100:.1f} cm over the table; arm over the tray: "
                  + ("never" if tray == float("inf") else f">= {tray * 100:.1f} cm"))
            if not problems:
                break
            print("\n".join(problems) + "\nRefused (no torque). Hold it higher / further back and retry.")
        at_start, rolled, ready = session_poses(held, forecast)

        torque_on = False
        try:
            if not ask("Keep holding. Torque switches ON next (the arm holds where it is)."):
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((seq["p_gain"],)) for m in MOTORS})
            for m in MOTORS:
                if bus.read(m, P_GAIN, 1)[0] != seq["p_gain"]:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            bus.goals(held)  # goal = where it is, so nothing jumps at torque-on
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            if not ask("Torque is ON. Let go gently. Slow moves to the throw's start pose follow. "
                       "Keep hands and face out of the arm's reach while it moves."):
                return
            go(bus, held, at_start)
            slow_motor(bus, ROLL, held[ROLL], start[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
            slow_motor(bus, GRIPPER, held[GRIPPER], seq["grip_open_count"], config.THROW_F3_GRIPPER_COUNTS_PER_S)

            number = len(done)
            while number < config.THROW_F3_THROWS:
                name = f"throw{number:02d}"
                if catapult:
                    depth_cm = forecast["throw"]["place_depth_m"] * 100
                    if not ask(f"{name} ({number + 1}/{config.THROW_F3_THROWS}): place the ball on the OPEN "
                               f"lower jaw, ~{depth_cm:.0f} cm in from its tip, let it settle in the pocket "
                               "and LET GO. Hands out of reach. Enter when it rests (or rolled off)."):
                        break
                    try:
                        rested = input(">>> Does the ball rest there on its own? y = throw / n = it rolls off: ")
                    except (KeyboardInterrupt, EOFError):
                        print()
                        break
                    if not rested.strip().lower().startswith("y"):
                        with open(real_dir / f"norest_{time.strftime('%Y%m%d_%H%M%S')}.json", "x") as f:
                            json.dump({"answer": rested, "pose": read_pose(bus), "forecast": forecast["name"]}, f)
                        print("  Logged as 'did not rest' (static check failed). No throw. Try placing it again.")
                        continue
                    gripper_now = read_pose(bus)[GRIPPER]
                    closed_at = time.monotonic()
                    print(f"  {seq['settle_s']} s still, then the THROW.")
                else:  # grip-and-release (F3, F3b, F3c)
                    if not ask(f"{name} ({number + 1}/{config.THROW_F3_THROWS}): put the ball between the "
                               "jaws, its outer edge ~0.5 cm behind the jaw tips, and hold it with a "
                               "fingertip (not between ball and jaw). Enter CLOSES the jaws."):
                        break
                    bus.write(GRIPPER, GOAL_POSITION, word(seq["squeeze_count"]))
                    closed_at = time.monotonic()
                    time.sleep(0.6)
                    gripper_now = read_pose(bus)[GRIPPER]
                    if gripper_now < config.THROW_F3_BALL_MIN_COUNT:
                        print(f"  Gripper reads {gripper_now}: the jaws closed past the ball (no ball?). "
                              "Reopening; this throw is not counted.")
                        slow_motor(bus, GRIPPER, gripper_now, seq["grip_open_count"], config.THROW_F3_GRIPPER_COUNTS_PER_S)
                        continue
                    if not ask(f"Gripper at {gripper_now} (ball held). Let go, hands OUT of reach. Enter: "
                               f"{seq['settle_s']} s still, then the THROW."):
                        slow_motor(bus, GRIPPER, gripper_now, seq["grip_open_count"], config.THROW_F3_GRIPPER_COUNTS_PER_S)
                        break
                time.sleep(seq["settle_s"])
                pose_before = read_pose(bus)
                voltage_before = bus.read(2, VOLTAGE, 1)[0]
                close_to_throw_s = time.monotonic() - closed_at
                log = throw(bus, goal, None if catapult else t_open, seq["open_goal_count"])
                voltage_after = bus.read(2, VOLTAGE, 1)[0]
                pose_after = read_pose(bus)
                left = left_envelope(log, start, goal)
                print("  Slow return to the start pose.")
                go(bus, {m: goal[m] for m in ARM}, {m: start[m] for m in ARM})
                slow_motor(bus, GRIPPER, seq["open_goal_count"], seq["grip_open_count"],
                           config.THROW_F3_GRIPPER_COUNTS_PER_S)
                print(f"  The arm holds still now; measuring is safe (don't touch the arm). "
                      f"Forecast: x {x_cm:.1f}, y {y_cm:+.1f} cm.")
                landing, keep_going = ask_landing()
                log["meta"] = {
                    "name": name, "landing": landing, "forecast": forecast["name"],
                    "forecast_sha256": config.THROW_F3_FORECASTS[forecast["name"]],
                    "edge_to_axis_cm": edge_to_axis_cm, "held_pose": held, "pose_before": pose_before,
                    "pose_after": pose_after, "gripper_after_close": gripper_now,
                    "close_to_throw_s": close_to_throw_s, "voltage_before": voltage_before,
                    "voltage_after": voltage_after, "p_gain": seq["p_gain"], "torque_limits": torque_limits,
                    "left_envelope": left, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(real_dir / f"{name}.json", "x") as f:  # never overwrite
                    json.dump(log, f)
                print(f"  saved {name}: {landing}. Smooth the flour before the next throw.")
                number += 1
                if left:
                    print(f"  Motors {left} LEFT their screened range. Stopping the session.")
                    break
                if not keep_going:
                    break
            print("Slow return to the held pose.")
            now = read_pose(bus)  # retrace the screened ramps in reverse: gripper, roll, arm
            slow_motor(bus, GRIPPER, now[GRIPPER], held[GRIPPER], config.THROW_F3_GRIPPER_COUNTS_PER_S)
            slow_motor(bus, ROLL, now[ROLL], held[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
            go(bus, now, held)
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
