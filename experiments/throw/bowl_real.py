"""Throw Step 4a on the real arm: v7a seed 2 aimed by pan into the rice bowl (LAB_NOTES "Step 4a").

Pre-registered: config.THROW_BOWL_SESSION (bowl positions, frozen forecast by sha256). Hit = the ball
ends up and stays in the bowl. Rule: >= 7 of 10 in; the 4th miss settles FAIL and stops the session
(plans/throw.md checklist: stop as soon as the rule is settled).
Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.throw.bowl_real
Output: <session dir>/real/throw<NN>.json, one per throw, never overwritten. A stopped session
continues with the next throw.

Sequence (as session 3, rl_throw_real.py, plus the pan):
  1. You open the gripper by hand (>= THROW_RL_GRIPPER_MIN) and hold the arm HIGH. Every slow move of
     the session is screened first, at every bowl position (whole arm, table + bowl + 5 cm).
  2. Torque on at the held pose; acceleration and goal speed 0, P 32. Slow moves to the start pose
     (pan straight), roll, gripper open.
  3. Per throw: you place the bowl at the printed (x, y), one side facing the arm. The pan turns
     slowly to the aim (screened), THEN you place the ball. Static check, hands away, Enter, the
     30 Hz closed loop of session 3 (rl_throw_real.run_throw) with the pan pinned in the policy's
     observation and the bowl in the per-step check. You type the outcome; slow return to the
     start pose at the same pan.
  4. Pan slowly back to straight, slow moves to the held pose, you hold the arm, torque off,
     settings restored.
Pan, roll and gripper are never written during a throw.
"""

import json
import time

import serial

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.bowl_plan import (POLICY, SESSION, BowlStepCheck, PinnedController, load_forecast, make_env,
                                         screen_bowl_path)
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_real_plan import ruler_x
from experiments.throw.rl_throw_real import (GRIPPER, OPEN, ROLL, TORQUE_LIMIT, check_goals_pose, run_throw,
                                             slow_gripper)
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_SPEED, MOTORS, P_GAIN, VOLTAGE, ServoBus, word
from so101.session import ask, check_ready

PAN = 1
PAN_COUNTS_PER_S = 150          # slow pan moves between throws (~13 deg/s)
REAL_DIR = SESSION["dir"] / "real"
OUTCOMES = {"in": "in the bowl and stays there",
            "near": "hit the near rim / landed in front",
            "far": "hit the far rim / landed behind",
            "out": "went in, bounced out of the rice",
            "side": "missed to the side",
            "cup": "rolled out of the cup early (before the throw)",
            "other": "anything else (describe)"}


def ask_outcome():
    """Returns ({code, text}, keep going?)."""
    print("Where did the ball end up? Type one code, then optional words:")
    for code, text in OUTCOMES.items():
        print(f"  {code:6s} {text}")
    while True:
        try:
            text = input(">>> outcome: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return {"code": None, "text": None}, False
        code = text.split()[0].lower() if text else ""
        if code in OUTCOMES:
            return {"code": code, "text": text}, True
        print("  Unknown code. Try again.")


def score(throws):
    hits = sum(log["meta"]["outcome"]["code"] == "in" and log["stop"] is None for log in throws)
    return hits, len(throws) - hits


def screen(moves):
    """moves: [(from pose, to pose, label, [bowl positions present])]. Returns problems."""
    table, bowl, problems = float("inf"), float("inf"), []
    for a, b, label, bowls in moves:
        t, r, found = screen_bowl_path(a, b, label, bowls)
        table, bowl, problems = min(table, t), min(bowl, r), problems + found
    print(f"  screen: gripper >= {table * 100:.1f} cm over the table; arm over the bowl: "
          + ("never" if bowl == float("inf") else f">= {bowl * 100:.1f} cm"))
    return problems


def main():
    forecast = load_forecast()
    throws = forecast["throws"]
    bowls = [(t["x_cm"], t["y_cm"]) for t in throws]
    start = {int(m): c for m, c in forecast["start"].items()}
    ready = {**start, GRIPPER: OPEN}
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    done = [json.loads(p.read_text()) for p in sorted(REAL_DIR.glob("throw*.json"))]
    hits, misses = score(done)
    print(f"Policy {POLICY.name} (sha256 OK). Throws logged: {len(done)}/{len(throws)}; in {hits}, misses {misses}.")
    if len(done) >= len(throws) or misses > SESSION["max_misses"]:
        print("Nothing left to run (all throws done, or the rule is settled).")
        return
    env = make_env()
    if start != env.start:
        raise SystemExit("The forecast's start pose is not the session env's start pose.")
    policy = NumpyPolicy(POLICY)
    print(f"Step 4a: start pose {env.start}; predicted in-bowl of {len(throws)}: "
          f"{forecast['predicted_in_of_10']['rand']:.1f} (no ball noise), {forecast['predicted_in_of_10']['gate']:.1f} (0.125 g).")
    print("NO flour tray. Clear the table from -35 to +35 deg around the arm, 15-50 cm out.")

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        torque_limits = {m: int.from_bytes(bus.read(m, TORQUE_LIMIT, 2), "little") for m in MOTORS}

        while True:
            if not ask(f"Open the gripper by hand (count >= {config.THROW_RL_GRIPPER_MIN}) and hold the arm HIGH: "
                       "gripper well above the table. The bowl is NOT on the table yet."):
                return
            held = read_pose(bus)
            at_start = {**held, **{m: start[m] for m in (1, 2, 3, 4)}}
            rolled = {**at_start, ROLL: start[ROLL]}
            moves = [(held, at_start, "arm to the start pose", []),
                     (at_start, rolled, "wrist roll to the start's", []),
                     (rolled, {**rolled, GRIPPER: OPEN}, "gripper open", [])]
            # Every pan move of the session, at the start pose, with the old and the new bowl place.
            pan, place = start[PAN], []
            for t in throws[len(done):]:
                moves.append(({**ready, PAN: pan}, {**ready, PAN: t["pan_count"]}, f"pan to {t['name']}",
                              place + [(t["x_cm"], t["y_cm"])]))
                pan, place = t["pan_count"], [(t["x_cm"], t["y_cm"])]
            moves.append(({**ready, PAN: pan}, ready, "pan back to straight", place))
            problems = screen(moves)
            if held[GRIPPER] < config.THROW_RL_GRIPPER_MIN:
                problems.append(f"gripper reads {held[GRIPPER]}: open it to >= {config.THROW_RL_GRIPPER_MIN}")
            if not problems:
                break
            print("\n".join(problems) + "\nRefused (no torque). Change how you hold it and retry.")

        torque_on = False
        current = held
        pan = start[PAN]
        placed = []   # where a bowl may stand on the table now (Neon review: a stop before the throw
                      # left the final screen checking the previous throw's bowl)
        try:
            if not ask("Keep holding. Torque switches ON next (the arm holds where it is)."):
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((config.THROW_RL_REAL_P_GAIN,)) for m in MOTORS})
            for m in MOTORS:
                if bus.read(m, P_GAIN, 1)[0] != config.THROW_RL_REAL_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            bus.goals(check_goals_pose(held))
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
            while number < len(throws):
                t = throws[number]
                bowl = (t["x_cm"], t["y_cm"])
                name = t["name"]
                placed = [bowl] + placed[:1]   # from now on the bowl may stand at its old or its new place
                if not ask(f"{name} ({number + 1}/{len(throws)}): put the bowl centre at x {t['x_cm']:.1f} cm "
                           f"(out from the base's front edge), y {t['y_cm']:+.1f} cm (+ = LEFT seen from behind "
                           f"the robot), one side facing the arm (rotated {t['angle_deg']:+.0f} deg). Hands away, "
                           f"then Enter: the pan turns slowly to {t['pan_count']}."):
                    break
                problems = screen([({**ready, PAN: pan}, {**ready, PAN: t["pan_count"]}, "pan to the bowl", [bowl])])
                if problems:
                    print("\n".join(problems) + "\nThe pan move is not safe: stopping here.")
                    break
                slow_motor(bus, PAN, read_pose(bus)[PAN], t["pan_count"], PAN_COUNTS_PER_S)
                pan = t["pan_count"]
                current = {**ready, PAN: pan}
                aimed = read_pose(bus)
                print(f"  Pan reads {aimed[PAN]} (goal {pan}). Check by eye that the gripper points at the bowl.")
                if not ask("Place the ball in the cup and LET GO. Enter when it is still (or has rolled out)."):
                    break
                try:
                    rested = input(">>> Does the ball rest in the cup on its own? y / n: ")
                except (KeyboardInterrupt, EOFError):
                    print()
                    break
                if not rested.strip().lower().startswith("y"):
                    with open(REAL_DIR / f"norest_{time.strftime('%Y%m%d_%H%M%S')}.json", "x") as f:
                        json.dump({"answer": rested, "pose": read_pose(bus), "throw": name}, f)
                    print("  Logged as 'did not rest'. Not a throw. Start this throw again.")
                    continue
                if not ask(f"Hands OUT of reach. Enter: {config.THROW_RL_REAL_SETTLE_S} s still, then the THROW."):
                    break
                time.sleep(config.THROW_RL_REAL_SETTLE_S)
                controller = PinnedController(env, policy)
                check = BowlStepCheck(env, bowl, pan)
                pose_before = read_pose(bus)
                voltage_before = bus.read(2, VOLTAGE, 1)[0]
                log = run_throw(bus, controller, check, ruler_x(t["target_cm"]), t["policy_steps"])
                voltage_after = bus.read(2, VOLTAGE, 1)[0]
                now = read_pose(bus)
                stop = f" SAFETY STOP at step {log['stop']['k']}: {log['stop']['reason']}." if log["stop"] else ""
                print(f"  Done.{stop} Reads late <= {log['timing']['read_late_ms_max']:.1f} ms, "
                      f"read -> write mean {log['timing']['read_to_write_ms_mean'] or 0:.1f} ms. "
                      f"Pan held at {now[PAN]} (aimed {pan}).")
                p = t["prediction"]
                print(f"  The arm holds still; looking is safe (don't touch the arm). Sim: in-bowl "
                      f"{p['rand']['in_share']:.0%} (no ball noise), {p['gate']['in_share']:.0%} (0.125 g).")
                outcome, keep_going = ask_outcome()
                log["meta"] = {
                    "name": name, "bowl_cm": bowl, "pan_count": pan, "angle_deg": t["angle_deg"],
                    "line_cm": t["line_cm"], "target_cm": t["target_cm"], "outcome": outcome,
                    "policy": forecast["policy"], "policy_sha256": forecast["policy_sha256"],
                    "forecast_sha256": SESSION["forecast_sha256"], "policy_steps": t["policy_steps"],
                    "held_pose": held, "pose_aimed": aimed, "pose_before": pose_before, "pose_after": now,
                    "voltage_before": voltage_before, "voltage_after": voltage_after,
                    "p_gain": config.THROW_RL_REAL_P_GAIN, "torque_limits": torque_limits,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(REAL_DIR / f"{name}.json", "x") as f:   # never overwrite
                    json.dump(log, f)
                done.append(log)
                number += 1
                hits, misses = score(done)
                print(f"  saved {name}: {outcome['code']}. In {hits}, misses {misses}. Take the ball out of the bowl.")

                back = {**now, **{m: start[m] for m in (2, 3, 4)}, PAN: pan}
                problems = screen([(now, back, "return to the start pose", [bowl])])
                if problems:
                    print("\n".join(problems) + "\nThe return path is not safe: stopping here.")
                    current = None
                    break
                print("  Slow return to the start pose.")
                go(bus, now, back)
                current = {**ready, PAN: pan}
                if log["stop"]:
                    print("  Safety stop in this throw: stopping the session.")
                    break
                if misses > SESSION["max_misses"]:
                    print(f"  {misses} misses: the rule is settled (FAIL). Stopping.")
                    break
                if not keep_going:
                    break

            if current is not None:
                now = read_pose(bus)
                bowl_now = placed
                straight = {**now, PAN: start[PAN]}
                unrolled = {**straight, ROLL: held[ROLL]}
                home = {**unrolled, **{m: held[m] for m in (1, 2, 3, 4)}}
                if screen([(now, straight, "pan back to straight", bowl_now),
                           (straight, unrolled, "roll back", bowl_now),
                           (unrolled, home, "arm back to the held pose", bowl_now)]):
                    print("The way back to the held pose is not safe: staying here.")
                else:
                    print("Slow return to the held pose (the gripper stays open).")
                    slow_motor(bus, PAN, now[PAN], start[PAN], PAN_COUNTS_PER_S)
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
    print(f"In the bowl {hits}/{len(done)} (rule: >= 7/10).")


if __name__ == "__main__":
    main()
