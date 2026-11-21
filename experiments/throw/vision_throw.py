"""Step 4b option 2: CAMERA-GUIDED throws into the rice bowl (pre-registered: config.THROW_4B_THROWS, LAB_NOTES).

Per throw: the arm holds the start pose with the pan straight (the photo rule); you put the bowl by eye near the printed
spot; one C920 frame -> the frozen v3 head -> the global correction -> the bowl's (x, y); refused if "no bowl" or outside
the throw band (a miss); else the 4a aim (pan + policy target), a slow screened pan move, you place the ball, the
throw (session 3 / 4a loop, rl_throw_real.run_throw, pan pinned in the observation, bowl in the per-step check), you
type the outcome, slow return, pan back to straight for the next photo.
Safety: as experiments/throw/bowl_real.py; the bowl's place is uncertain, so every screen checks the bowl at the
estimate and +-screen_margin_cm in x and y.
Run it in your own terminal:  .venv/bin/python -m experiments.throw.vision_throw
Output: data/throw_4b_throws/throw<NN>.json + throw<NN>.jpg (never overwritten); a stopped session continues.
"""

import hashlib
import json
import time

import cv2
import serial

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.bowl_plan import POLICY, BowlStepCheck, PinnedController, make_env, screen_bowl_path
from experiments.throw.bowl_real import ask_outcome
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_real_plan import ruler_x
from experiments.throw.rl_throw_real import (GRIPPER, OPEN, ROLL, TORQUE_LIMIT, check_goals_pose, run_throw,
                                             slow_gripper)
from experiments.throw.vision_gate import live_view
from experiments.throw.vision_snapshots import open_camera, save_jpeg
from sim.throw_bowl import aim, policy_target_cm
from sim.vision_model import Estimator
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_SPEED, MOTORS, P_GAIN, VOLTAGE, ServoBus, word
from so101.session import ask, check_ready

S = {"option2": config.THROW_4B_THROWS, "v4": config.THROW_4B_THROWS_V4,
     "moved": config.THROW_4B_THROWS_MOVED}[config.THROW_4B_THROW_SESSION]
RULE = S.get("rule_hits", 7)
PAN = 1
PAN_COUNTS_PER_S = 150
HEAD = S["head"]
PLAN = S["plan"]
POSE_TEXT = dict(config.THROW_4B_GATE["poses"])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corrected(x, y):
    """Option 2: the fixed global correction. v4 session: none (zero-shot)."""
    c = S["correction"]
    if c is None:
        return x, y
    return (x - c["bx"]) / c["sx"], (y - c["by"]) / c["sy"]


def ask_truth():
    """Optional, not used for the verdict: where the bowl's centre really stood (ruler)."""
    try:
        text = input(">>> Optional: where did the bowl's centre REALLY stand? 'x y' in cm (ruler), or Enter to skip: ")
    except (KeyboardInterrupt, EOFError):
        print()
        return None
    parts = text.replace(",", " ").split()
    try:
        return [float(parts[0]), float(parts[1])] if len(parts) == 2 else None
    except ValueError:
        return None


def bowl_places(bowl):
    m = S["screen_margin_cm"]
    x, y = bowl
    return [bowl, (x + m, y), (x - m, y), (x, y + m), (x, y - m)]


def screen(moves):
    table, over, problems = float("inf"), float("inf"), []
    for a, b, label, bowls in moves:
        t, r, found = screen_bowl_path(a, b, label, bowls)
        table, over, problems = min(table, t), min(over, r), problems + found
    print(f"  screen: gripper >= {table * 100:.1f} cm over the table; arm over the bowl: "
          + ("never" if over == float("inf") else f">= {over * 100:.1f} cm"))
    return problems


def screen_throw(start, pan, goals, bowls):
    pose = {**start, PAN: pan, GRIPPER: OPEN}
    moves, previous = [], pose
    for k, goal in enumerate(goals):
        current = {**pose, 2: goal[0], 3: goal[1], 4: goal[2]}
        moves.append((previous, current, f"throw step {k}", bowls))
        previous = current
    return screen(moves)


def score(done):
    hits = sum(log["meta"]["outcome"]["code"] == "in" and log["stop"] is None for log in done)
    return hits, len(done) - hits


def main():
    if sha256(HEAD) != S["head_sha256"]:
        raise SystemExit(f"{HEAD} is not the pre-registered vision model.")
    if sha256(PLAN) != S["plan_sha256"]:
        raise SystemExit(f"{PLAN} is not the pre-registered plan.")
    plan = json.loads(PLAN.read_text())
    if sha256(POLICY) != plan["policy_sha256"]:
        raise SystemExit(f"{POLICY} is not the plan's policy.")
    spots = S["spots_cm"]
    S["dir"].mkdir(parents=True, exist_ok=True)
    done = [json.loads(p.read_text()) for p in sorted(S["dir"].glob("throw*.json"))]
    hits, misses = score(done)
    print(f"Throws logged: {len(done)}/{len(spots)}; in {hits}, misses {misses}.")
    if len(done) >= len(spots) or misses > S["max_misses"]:
        print("Nothing left to run (all throws done, or the rule is settled).")
        return
    env = make_env()
    start = dict(env.start)
    if {int(m): c for m, c in plan["start"].items()} != start:
        raise SystemExit("The plan's start pose is not the env's start pose.")
    ready = {**start, GRIPPER: OPEN}
    print("Loading the vision model ...")
    estimator = Estimator(HEAD)
    camera = open_camera()
    policy = NumpyPolicy(POLICY)
    print("Camera at the NOMINAL pose (P1). NO flour tray, no ruler on the table. Clear -35..+35 deg, 15-50 cm out.")

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        torque_limits = {m: int.from_bytes(bus.read(m, TORQUE_LIMIT, 2), "little") for m in MOTORS}

        all_places = [p for spot in spots for p in bowl_places(spot)]
        while True:
            if not ask(f"Open the gripper by hand (count >= {config.THROW_RL_GRIPPER_MIN}) and hold the arm HIGH: "
                       "gripper well above the table. The bowl is NOT on the table yet."):
                camera.release()
                return
            held = read_pose(bus)
            at_start = {**held, **{m: start[m] for m in (1, 2, 3, 4)}}
            rolled = {**at_start, ROLL: start[ROLL]}
            problems = screen([(held, at_start, "arm to the start pose", []),
                               (at_start, rolled, "wrist roll to the start's", []),
                               (rolled, {**rolled, GRIPPER: OPEN}, "gripper open", []),
                               (ready, ready, "holding at the start pose", all_places)])
            if held[GRIPPER] < config.THROW_RL_GRIPPER_MIN:
                problems.append(f"gripper reads {held[GRIPPER]}: open it to >= {config.THROW_RL_GRIPPER_MIN}")
            if not problems:
                break
            print("\n".join(problems) + "\nRefused (no torque). Change how you hold it and retry.")

        torque_on = False
        current = held
        pan = start[PAN]
        placed = []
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
            while number < len(spots):
                spot = spots[number]
                name = f"throw{number:02d}"
                placed = bowl_places(spot)        # until the camera has seen it: around the spot, conservatively
                camera_pose = S["poses"][number] if S["poses"] else "P1"
                camera_note = None
                if S["poses"] and (number == 0 or S["poses"][number - 1] != camera_pose or number == len(done)):
                    print(f"  CAMERA for this throw: {camera_pose}: {POSE_TEXT[camera_pose]} The base and the bowl must be "
                          "in the frame. Do not touch the arm.")
                    while not camera_note:      # logged, so the record shows where the camera really was
                        try:
                            camera_note = input(">>> Move the camera now. Then type roughly where it is (x out, y "
                                                "sideways + = robot's left, z up, cm): ").strip()
                        except (KeyboardInterrupt, EOFError):
                            print()
                            break
                    if not camera_note:
                        break
                framing_due = number == len(done) or bool(camera_note)   # session start, or the camera just moved
                if framing_due:
                    print("  FRAMING CHECK (moved-camera session 2026-11-21: a bowl cut by the frame edge, a hand and a "
                          "ruler in the frame went with the misses): the whole throwing area (15-45 cm out, both sides) "
                          "and the robot's base in view; NO hands, ruler, ball or other objects in the frame.")
                    if not live_view(camera, f"camera {camera_pose}"):
                        break
                if not ask(f"{name} ({number + 1}/{len(spots)}): put the bowl BY EYE near x {spot[0]} cm, y {spot[1]:+} cm "
                           "(+ = robot's LEFT), one side roughly facing the arm. No ball in the cup. Hands and ruler "
                           "out of the frame, then Enter: the camera takes the photo."):
                    break
                image = camera.frame()
                raw = estimator(image, order="bgr")
                x, y = corrected(raw[0], raw[1])
                a = aim(x, y)
                refused = raw[2] < 0.5
                target = None
                if not refused:
                    try:
                        target = int(policy_target_cm(a["line_cm"]))
                    except ValueError:
                        refused = True
                meta = {"name": name, "spot_cm": spot, "camera_pose": camera_pose, "camera_note": camera_note,
                        "raw_estimate": raw,
                        "bowl_cm": (x, y), "aim": a,
                        "target_cm": target, "refused": refused, "head_sha256": S["head_sha256"],
                        "correction": S["correction"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                save_jpeg(S["dir"] / f"{name}.jpg", image)
                if refused:
                    print(f"  Camera: bowl at ({x:.1f}, {y:+.1f}) cm, p {raw[2]:.2f}: REFUSED (no bowl / out of band). "
                          "Counts as a miss.")
                    log = {"stop": None, "steps": [], "meta": {**meta, "outcome": {"code": "refused", "text": None},
                                                               "truth_cm": ask_truth()}}
                    with open(S["dir"] / f"{name}.json", "x") as f:
                        json.dump(log, f)
                    done.append(log)
                    number += 1
                    hits, misses = score(done)
                    print(f"  In {hits}, misses {misses}.")
                    if misses > S["max_misses"]:
                        print(f"  {misses} misses: the rule is settled (FAIL). Stopping.")
                        break
                    continue
                bowl = (x, y)
                placed = bowl_places(bowl)
                target_plan = plan["targets"][str(target)]
                print(f"  Camera: bowl at ({x:.1f}, {y:+.1f}) cm -> pan {a['pan_count']} ({a['angle_deg']:+.1f} deg), "
                      f"{a['line_cm']:.1f} cm along the line, policy target {target}.")
                problems = screen([({**ready, PAN: pan}, {**ready, PAN: a["pan_count"]}, "pan to the bowl", placed)])
                problems += screen_throw(start, a["pan_count"], target_plan["goals"], placed)
                if problems:
                    print("\n".join(problems[:5]) + "\nNot safe: stopping here (not a throw).")
                    break
                slow_motor(bus, PAN, read_pose(bus)[PAN], a["pan_count"], PAN_COUNTS_PER_S)
                pan = a["pan_count"]
                current = {**ready, PAN: pan}
                if not ask("Check by eye that the gripper points at the bowl. Place the ball in the cup and LET GO. "
                           "Enter when it is still (or has rolled out)."):
                    break
                try:
                    rested = input(">>> Does the ball rest in the cup on its own? y / n: ")
                except (KeyboardInterrupt, EOFError):
                    print()
                    break
                if not rested.strip().lower().startswith("y"):
                    print("  Not a throw. Place the ball again (the bowl stays; the pan stays).")
                    if not ask("Ball placed and resting? Enter to go on."):
                        break
                if not ask(f"Hands OUT of reach. Enter: {config.THROW_RL_REAL_SETTLE_S} s still, then the THROW."):
                    break
                time.sleep(config.THROW_RL_REAL_SETTLE_S)
                pose_before = read_pose(bus)
                voltage_before = bus.read(2, VOLTAGE, 1)[0]
                log = run_throw(bus, PinnedController(env, policy), BowlStepCheck(env, bowl, pan),
                                ruler_x(target), target_plan["policy_steps"])
                voltage_after = bus.read(2, VOLTAGE, 1)[0]
                now = read_pose(bus)
                stop = f" SAFETY STOP at step {log['stop']['k']}: {log['stop']['reason']}." if log["stop"] else ""
                print(f"  Done.{stop} Pan held at {now[PAN]} (aimed {pan}).")
                outcome, keep_going = ask_outcome()
                truth = ask_truth()
                log["meta"] = {**meta, "outcome": outcome, "truth_cm": truth, "pan_count": pan, "policy_steps": target_plan["policy_steps"],
                               "policy": plan["policy"], "plan_sha256": S["plan_sha256"], "held_pose": held,
                               "pose_before": pose_before, "pose_after": now, "voltage_before": voltage_before,
                               "voltage_after": voltage_after, "p_gain": config.THROW_RL_REAL_P_GAIN,
                               "torque_limits": torque_limits}
                with open(S["dir"] / f"{name}.json", "x") as f:   # never overwrite
                    json.dump(log, f)
                done.append(log)
                number += 1
                hits, misses = score(done)
                print(f"  saved {name}: {outcome['code']}. In {hits}, misses {misses}. Take the ball out of the bowl.")

                back = {**now, **{m: start[m] for m in (2, 3, 4)}, PAN: pan}
                problems = screen([(now, back, "return to the start pose", placed),
                                   ({**ready, PAN: pan}, ready, "pan back to straight", placed)])
                if problems:
                    print("\n".join(problems[:5]) + "\nThe return path is not safe: stopping here.")
                    current = None
                    break
                print("  Slow return to the start pose, then the pan back to straight (for the next photo).")
                go(bus, now, back)
                slow_motor(bus, PAN, pan, start[PAN], PAN_COUNTS_PER_S)
                pan = start[PAN]
                current = ready
                if log["stop"]:
                    print("  Safety stop in this throw: stopping the session.")
                    break
                if misses > S["max_misses"]:
                    print(f"  {misses} misses: the rule is settled (FAIL). Stopping.")
                    break
                if not keep_going:
                    break

            if current is not None:
                now = read_pose(bus)
                straight = {**now, PAN: start[PAN]}
                unrolled = {**straight, ROLL: held[ROLL]}
                home = {**unrolled, **{m: held[m] for m in (1, 2, 3, 4)}}
                if screen([(now, straight, "pan back to straight", placed),
                           (straight, unrolled, "roll back", placed),
                           (unrolled, home, "arm back to the held pose", placed)]):
                    print("The way back to the held pose is not safe: staying here.")
                else:
                    print("Slow return to the held pose (the gripper stays open).")
                    slow_motor(bus, PAN, now[PAN], start[PAN], PAN_COUNTS_PER_S)
                    slow_motor(bus, ROLL, now[ROLL], held[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
                    go(bus, unrolled, home)
        finally:
            camera.release()
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(P_GAIN, original_p)
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)
    hits, misses = score(done)
    print(f"In the bowl {hits}/{len(done)} (rule: >= {RULE}/{len(spots)}).")


if __name__ == "__main__":
    main()
