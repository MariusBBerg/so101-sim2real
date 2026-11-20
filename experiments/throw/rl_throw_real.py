"""Throw RL on the real arm: the GPU-trained cup policy throws the ball at pre-registered targets.

Session (config.THROW_RL_REAL_SESSION): 1 = pre-registered GO test (LAB_NOTES "Throw RL on the real
arm", FAIL); 2 = descriptive check of the ball-noise model with v5 seed 2 at the level start (all
throws, no stop rule). The frozen forecast (rl_real_plan.py) is checked by sha256 before anything,
and the policy file against the forecast.
Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.throw.rl_throw_real
Output: <session dir>/real/throw<NN>.json, one per throw, never overwritten. A stopped session
continues with the next throw. Throw NN uses the session's targets_cm[NN].

Sequence:
  1. You open the gripper by hand to >= THROW_RL_GRIPPER_MIN (the jaw must never meet the cup)
     and hold the arm HIGH, not over the tray. Every slow move of the session is screened first
     (F3 screen: ranges, gripper 5 cm over the table, the whole arm rim + 5 cm over the tray).
  2. Torque on at the held pose; acceleration and goal speed 0, P 32 on all motors (as the sim).
     Slow moves: arm to the start pose, wrist roll to the start's, gripper open (3200).
  3. Per throw: you place the ball in the cup and say whether it rests there (the static check;
     "no" = logged, not a throw). Hands away, Enter, THROW_RL_REAL_SETTLE_S still, then the
     closed loop at 30 Hz, as in the sim: read all six motors (position, speed), build the
     observation, policy, goal += action x 114 counts (clipped as the env), check, write 2-4.
     The policy acts until the step where the nominal sim throw landed (the env ended there in
     training; later steps are barely trained), then the last goals are held while logging.
     You type where the ball landed; slow return to the start pose.
  4. Slow moves back to the held pose, you hold the arm, torque off, settings restored.
Safety per step (the env's own rule, rl_real_plan.StepCheck, ~3 ms per pose): the new goal and
the midpoint from the last one must clear the table and the tray, else the throw stops and the
last safe goal is held. The read pose is checked after each write; a failure stops before the
next step. Pan, roll and gripper are never written during a throw. The gripper is only ever
written through write_gripper (refuses < THROW_RL_GRIPPER_MIN), and every full-pose goal write
through check_goals_pose.
Stop rule: the 4th miss settles FAIL (needs >= 7/10 hits): the session stops.
"""

import json
import math
import time

import numpy as np
import serial

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_plan import screen_path
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_real_plan import (POLICY, SESSION, Controller, StepCheck, load_forecast, make_env,
                                            ruler_x)
from so101.servo_bus import (ACCELERATION, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN,
                             PRESENT_POSITION, VOLTAGE, ServoBus, signed, word)
from so101.session import ask, check_ready

RATE = 30
THROWING = (2, 3, 4)
ROLL, GRIPPER = 5, 6
TORQUE_LIMIT = 48  # register, logged only
OPEN = 3200
REAL_DIR = SESSION["dir"] / "real"


def ask_landing():
    """The crater, typed by you. Asks again until it gets 'x y' or 'none ...' (bug fix 2026-11-20:
    F3's ask_landing silently stored a single number as no landing; throws 02-05 lost their y).
    Returns (dict, keep going?)."""
    print("Measure the crater CENTRE with the ruler:\n"
          "  x = cm straight out from the base's front edge,\n"
          "  y = cm sideways from the centre line, + = LEFT (seen from behind the robot).\n"
          "Type BOTH: 'x y' (e.g. '25.5 0.5'). No crater in the flour: 'none' + a few words.")
    while True:
        try:
            text = input(">>> landing: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return {"text": None, "x_cm": None, "y_cm": None}, False
        if text.lower().startswith("none"):
            return {"text": text, "x_cm": None, "y_cm": None}, True
        parts = text.replace(",", " ").split()
        try:
            if len(parts) != 2:
                raise ValueError
            return {"text": text, "x_cm": float(parts[0]), "y_cm": float(parts[1])}, True
        except ValueError:
            print("  Need two numbers 'x y', or 'none ...'. Try again.")


def write_gripper(bus, count):
    """The only way this script moves the gripper."""
    if count < config.THROW_RL_GRIPPER_MIN:
        raise RuntimeError(f"Gripper goal {count} < {config.THROW_RL_GRIPPER_MIN}: the jaw could hit the cup.")
    if count > config.THROW_GRIPPER_MAX_GOAL:
        raise RuntimeError(f"Gripper goal {count} past the strip stop {config.THROW_GRIPPER_MAX_GOAL}.")
    bus.write(GRIPPER, GOAL_POSITION, word(count))


def check_goals_pose(pose):
    """Before any write of all six goals (torque-on): the gripper goal must respect the minimum."""
    if pose[GRIPPER] < config.THROW_RL_GRIPPER_MIN:
        raise RuntimeError(f"Gripper goal {pose[GRIPPER]} < {config.THROW_RL_GRIPPER_MIN}: refusing.")
    return pose


def slow_gripper(bus, from_count, to_count):
    steps = max(1, int(abs(to_count - from_count) / config.THROW_F3_GRIPPER_COUNTS_PER_S * 50))
    for k in range(1, steps + 1):
        write_gripper(bus, round(from_count + (to_count - from_count) * k / steps))
        time.sleep(0.02)
    time.sleep(0.3)


def read_motor(bus, motor):
    data = bus.read(motor, PRESENT_POSITION, 6)
    return (signed(int.from_bytes(data[0:2], "little"), 15),
            signed(int.from_bytes(data[2:4], "little"), 15),
            signed(int.from_bytes(data[4:6], "little"), 10))


def screen(moves):
    """moves: [(from pose, to pose, label)], all {motor 1..6: counts}. Returns problems, prints margins."""
    table, tray, problems = math.inf, math.inf, []
    for a, b, label in moves:
        t, r, found = screen_path(a, b, label)
        table, tray, problems = min(table, t), min(tray, r), problems + found
    print(f"  screen: gripper >= {table * 100:.1f} cm over the table; arm over the tray: "
          + ("never" if tray == math.inf else f">= {tray * 100:.1f} cm"))
    return problems


def run_throw(bus, controller, check, target_x, policy_steps):
    """The closed loop. Time 0 = the first reading. Returns the log."""
    controller.reset(target_x)
    log = {"steps": [], "stop": None,
           "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []} for m in MOTORS}}
    written = [controller.start[m] for m in THROWING]
    previous = None
    cycle = 0
    t0 = time.monotonic() + 0.05
    end = policy_steps / RATE + config.THROW_RL_REAL_LOG_AFTER_S
    k = 0
    while True:
        due = k / RATE if k <= policy_steps else end
        # Log round-robin until the next step is due (leave ~1.5 ms: one read takes ~0.8 ms).
        while time.monotonic() - t0 < due - 0.0015:
            motor = MOTORS[cycle % len(MOTORS)]
            cycle += 1
            position, speed, load = read_motor(bus, motor)
            s = log["samples"][str(motor)]
            s["t"].append(time.monotonic() - t0)
            s["position"].append(position)
            s["speed"].append(speed)
            s["load"].append(load)
        while time.monotonic() - t0 < due:
            pass
        if k > policy_steps:
            break
        t_read = time.monotonic() - t0
        readings = {m: read_motor(bus, m) for m in MOTORS}
        t_done = time.monotonic() - t0
        counts = {m: r[0] for m, r in readings.items()}
        speeds = [readings[m][1] for m in THROWING]
        step = {"k": k, "t_read": t_read, "t_read_done": t_done, "position": [counts[m] for m in MOTORS],
                "speed": speeds, "load": [readings[m][2] for m in MOTORS]}
        if previous is not None:  # finite difference, to compare with PRESENT_SPEED afterwards
            dt = t_read - previous[0]
            step["fd_speed"] = [(counts[m] - previous[1][m]) / dt for m in THROWING]
        previous = (t_read, counts)
        log["steps"].append(step)
        if log["stop"] is None and k < policy_steps:
            obs, action, goal = controller.step(counts, speeds)
            problem = check.goal(written, goal)
            step.update(obs=obs.tolist(), action=action.tolist(), goal=goal)
            if problem:
                log["stop"] = {"k": k, "reason": f"goal: {problem}"}
            else:
                for motor, value in zip(THROWING, goal):
                    bus.write(motor, GOAL_POSITION, word(value))
                step["t_written"] = time.monotonic() - t0
                written = goal
            problem = check.pose(counts)
            step["check_ms"] = 1000 * (time.monotonic() - t0 - t_done)
            if problem and log["stop"] is None:
                log["stop"] = {"k": k, "reason": f"read pose: {problem}"}
        k += 1
    log["last_goal"] = written
    late = [s["t_read"] - s["k"] / RATE for s in log["steps"]]
    writes = [s["t_written"] - s["t_read"] for s in log["steps"] if "t_written" in s]
    log["timing"] = {"read_late_ms_max": 1000 * max(late),
                     "read_to_write_ms_mean": 1000 * float(np.mean(writes)) if writes else None,
                     "read_to_write_ms_max": 1000 * max(writes) if writes else None}
    return log


def score(throws):
    """Hits and misses so far, from the logs. A throw without a typed landing is a miss."""
    hits = misses = 0
    for log in throws:
        landing, target = log["meta"]["landing"], log["meta"]["target_cm"]
        x, y = SESSION["landing_fix"].get(log["meta"]["name"], (landing["x_cm"], landing["y_cm"]))
        hit = (x is not None and log["stop"] is None
               and math.hypot(x - target, y) <= config.THROW_RL_REAL_HIT_CM)
        hits, misses = hits + hit, misses + (not hit)
    return hits, misses


def main():
    forecast = load_forecast()
    targets = SESSION["targets_cm"]
    max_misses = SESSION["max_misses"]  # None: descriptive session, all throws
    start = {int(m): c for m, c in forecast["start"].items()}
    ready = {**start, GRIPPER: OPEN}
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    done = [json.loads(p.read_text()) for p in sorted(REAL_DIR.glob("throw*.json"))]
    hits, misses = score(done)
    print(f"Policy {POLICY.name} (sha256 OK). Throws logged: {len(done)}/{len(targets)}; "
          f"hits {hits}, misses {misses}.")
    if len(done) >= len(targets) or (max_misses is not None and misses > max_misses):
        print("Nothing left to run (all throws done, or the rule is settled).")
        return
    env = make_env()
    if {int(m): c for m, c in forecast["start"].items()} != env.start:
        raise SystemExit("The forecast's start pose is not the session env's start pose.")
    controller, check = Controller(env, NumpyPolicy(POLICY)), StepCheck(env)
    print(f"Session {config.THROW_RL_REAL_SESSION}: start pose {env.start}"
          + (f", predicted hits {forecast['predicted_hits_of_10']:.1f} of 10" if "predicted_hits_of_10" in forecast else ""))
    print("Tray in place: walls 19 and 42 cm from the base's front edge, handle from 14.5 cm, centred.")

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}  # accel ... goal speed
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        torque_limits = {m: int.from_bytes(bus.read(m, TORQUE_LIMIT, 2), "little") for m in MOTORS}

        while True:
            if not ask(f"Open the gripper by hand (count >= {config.THROW_RL_GRIPPER_MIN}, wide open is fine) "
                       "and hold the arm HIGH: gripper well above the table, not over the tray."):
                return
            held = read_pose(bus)
            at_start = {**held, **{m: start[m] for m in (1, 2, 3, 4)}}
            rolled = {**at_start, ROLL: start[ROLL]}
            problems = screen([(held, at_start, "arm to the start pose"),
                               (at_start, rolled, "wrist roll to the start's"),
                               (rolled, {**rolled, GRIPPER: OPEN}, "gripper open")])
            if held[GRIPPER] < config.THROW_RL_GRIPPER_MIN:
                problems.append(f"gripper reads {held[GRIPPER]}: open it to >= {config.THROW_RL_GRIPPER_MIN}")
            if not problems:
                break
            print("\n".join(problems) + "\nRefused (no torque). Change how you hold it and retry.")

        torque_on = False
        current = held
        try:
            if not ask("Keep holding. Torque switches ON next (the arm holds where it is)."):
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((config.THROW_RL_REAL_P_GAIN,)) for m in MOTORS})
            for m in MOTORS:
                if bus.read(m, P_GAIN, 1)[0] != config.THROW_RL_REAL_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            bus.goals(check_goals_pose(held))  # goal = where it is, so nothing jumps at torque-on
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            if not ask("Torque is ON. Let go gently. Slow moves to the start pose follow. "
                       "Hands and face out of the arm's reach while it moves."):
                return
            go(bus, held, at_start)
            slow_motor(bus, ROLL, held[ROLL], start[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
            slow_gripper(bus, held[GRIPPER], OPEN)
            current = ready

            number = len(done)
            while number < len(targets):
                cm = targets[number]
                nominal = forecast["throws"][str(cm)]
                name = f"throw{number:02d}"
                if not ask(f"{name} ({number + 1}/{len(targets)}), target {cm} cm: place the ball in the cup "
                           "and LET GO. Enter when it is still (or has rolled out)."):
                    break
                try:
                    rested = input(">>> Does the ball rest in the cup on its own? y / n: ")
                except (KeyboardInterrupt, EOFError):
                    print()
                    break
                if not rested.strip().lower().startswith("y"):
                    with open(REAL_DIR / f"norest_{time.strftime('%Y%m%d_%H%M%S')}.json", "x") as f:
                        json.dump({"answer": rested, "pose": read_pose(bus), "target_cm": cm}, f)
                    print("  Logged as 'did not rest' (static check failed). Not a throw. Place it again.")
                    continue
                if not ask(f"Hands OUT of reach. Enter: {config.THROW_RL_REAL_SETTLE_S} s still, then the THROW."):
                    break
                time.sleep(config.THROW_RL_REAL_SETTLE_S)
                pose_before = read_pose(bus)
                voltage_before = bus.read(2, VOLTAGE, 1)[0]
                log = run_throw(bus, controller, check, ruler_x(cm), nominal["steps"])
                voltage_after = bus.read(2, VOLTAGE, 1)[0]
                now = read_pose(bus)
                stop = f" SAFETY STOP at step {log['stop']['k']}: {log['stop']['reason']}." if log["stop"] else ""
                print(f"  Done.{stop} Reads late <= {log['timing']['read_late_ms_max']:.1f} ms, "
                      f"read -> write mean {log['timing']['read_to_write_ms_mean'] or 0:.1f} ms.")
                if "prediction" in nominal:
                    p = nominal["prediction"]
                    expect = f"hit chance {p['hit_share']:.0%}, median landing {p['landing_median_cm']} cm"
                else:
                    landing_sim = nominal["landing_ruler_m"]
                    expect = (f"x {(landing_sim[0] - config.THROW_F3_EDGE_X) * 100:.1f}, "
                              f"y {landing_sim[1] * 100:+.1f} cm")
                print(f"  The arm holds still; measuring is safe (don't touch the arm). Sim forecast: {expect}.\n"
                      "  If the ball stayed in the cup, type 'none stuck in cup'.")
                landing, keep_going = ask_landing()
                log["meta"] = {
                    "name": name, "target_cm": cm, "target_ruler_x_m": ruler_x(cm), "landing": landing,
                    "policy": forecast["policy"], "policy_sha256": forecast["policy_sha256"],
                    "forecast_sha256": SESSION["forecast_sha256"], "policy_steps": nominal["steps"],
                    "session": config.THROW_RL_REAL_SESSION,
                    "held_pose": held, "pose_before": pose_before, "pose_after": now,
                    "voltage_before": voltage_before, "voltage_after": voltage_after,
                    "p_gain": config.THROW_RL_REAL_P_GAIN, "torque_limits": torque_limits,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(REAL_DIR / f"{name}.json", "x") as f:  # never overwrite
                    json.dump(log, f)
                done.append(log)
                number += 1
                hits, misses = score(done)
                print(f"  saved {name}: {landing}. Hits {hits}, misses {misses}. Smooth the flour.")

                back = {**now, **{m: start[m] for m in (1, 2, 3, 4)}}
                problems = screen([(now, back, "return to the start pose")])
                if problems:
                    print("\n".join(problems) + "\nThe return path is not safe: stopping here.")
                    current = None
                    break
                print("  Slow return to the start pose.")
                go(bus, now, back)
                current = ready
                if log["stop"]:
                    print("  Safety stop in this throw: stopping the session.")
                    break
                if max_misses is not None and misses > max_misses:
                    print(f"  {misses} misses: the rule is settled (FAIL). Stopping.")
                    break
                if not keep_going:
                    break

            if current is not None:
                now = read_pose(bus)
                unrolled = {**now, ROLL: held[ROLL]}
                home = {**unrolled, **{m: held[m] for m in (1, 2, 3, 4)}}
                if screen([(now, unrolled, "roll back"), (unrolled, home, "arm back to the held pose")]):
                    print("The way back to the held pose is not safe: staying here.")
                else:
                    print("Slow return to the held pose (the gripper stays open).")
                    slow_motor(bus, ROLL, now[ROLL], held[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
                    go(bus, unrolled, home)
        finally:
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(P_GAIN, original_p)
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)
    hits, misses = score(done)
    rule = "rule: >= 7/10" if max_misses is not None else f"forecast {forecast.get('predicted_hits_of_10', 0):.1f}/10"
    print(f"Hits {hits}/{len(done)} within {config.THROW_RL_REAL_HIT_CM:g} cm ({rule}).")


if __name__ == "__main__":
    main()
