"""Step 5c real session 1 (plans/step5_pickup.md 5c, step 1). YOU run this; it moves the arm slowly.

Part A — cameras, no torque:
  1. One frame from each camera index 0-3 (outputs-style jpgs in the session folder); you type the WRIST camera's
     index (the C920's is config.PICKUP_SESSION1["c920_index"]).
  2. Dual-camera FPS test: both cameras open, 30 paired reads at each size in fps_sizes; logs every read's duration
     and the time between pairs (macOS capture rate / latency up front).
Part B — torque on, slow screened moves (every move checked BEFORE torque on):
  3. Your held pose -> v7_start (the throw start, the C920 anchor) -> P2 (the pickup start). Snapshots of both cameras
     at each. At P2: lay a ruler flat on the table under the gripper (for the wrist camera's field of view; measured
     later from the image) and press Enter for a snapshot.
  4. For each ball mark (marks_cm): you place the ball at the mark (ruler), the arm runs the teacher's approach
     (sim/pickup_ik.py lookup for the mark: hover 8 cm above the pre-grasp with the jaw open, straight down, close the
     jaw to pregrasp_gripper), snapshots of both cameras (is the ball visible to the wrist camera?), then jaw open, up,
     back to P2. You type what happened to the ball (still / nudged / pushed away).
Part C — the 5a.5 handoff check (torque still on):
  5. At P2 (cup level, jaw open) you seat the ball in the cup by hand; the arm moves slowly to v7_start; you type
     whether the ball stayed seated (y / n / rim); back to P2. handoff_repeats times.
Then: back to v7_start and your held pose, HOLD THE ARM, torque off, original settings restored.

Safety (revised after Neon's review, 2026-11-22): the arm moves only along a fixed set of routes, each screened
before torque on exactly as move() drives it (arm, then roll, then gripper): transit routes with
sim/pickup_safety.screen_path("transit") (5 cm, calibrated, cup, wrist camera, sag-checked), the low routes with
"pickup". A stop (Ctrl-C, or 'no' at a prompt) retreats along those routes only, asking before each. The pose is
re-read right before torque on (refused if it drifted > 30 counts); the torque flag is set before the first goal
write (a goal write switches torque on). The hold prompt repeats on Ctrl-C; each restore step runs on its own. The gripper never goes below config.PICKUP_GRIPPER_FLOOR. The torque-limit register is set to
config.PICKUP_TORQUE_LIMIT for the session and restored. Ctrl-C at any prompt stops: the arm then holds where it is,
retreats only with your OK, asks you to hold it, and switches torque off. Data: data/pickup_session1/<timestamp>/ (a new folder, never reused).

Run from the repo root:  .venv/bin/python -m experiments.pickup.real_session1
"""

import json
import math
import time

import cv2
import numpy as np
import serial

import config
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from sim.pickup_safety import screen_path
from sim.throw_env import v7_start
from sim.vision_scene import cm_to_world
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN, ServoBus, word
from so101.session import ask, check_ready

S = config.PICKUP_SESSION1
ROLL, GRIPPER, OPEN = 5, 6, 3200
TORQUE_LIMIT_REGISTER = 48


# ---- cameras ----

def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(5):                      # let the exposure settle
        cap.read()
    return cap


def snapshot(caps, folder, name):
    for label, cap in caps.items():
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(str(folder / f"{name}_{label}.jpg"), frame)
    print(f"  snapshot '{name}' saved")


def fps_test(wrist_index, folder):
    results = {}
    for width, height in S["fps_sizes"]:
        caps = {"c920": open_camera(S["c920_index"], width, height), "wrist": open_camera(wrist_index, width, height)}
        reads, pair_starts = {"c920": [], "wrist": []}, []
        for _ in range(S["fps_pairs"]):
            pair_starts.append(time.monotonic())
            for label, cap in caps.items():
                t = time.monotonic()
                ok, _ = cap.read()
                reads[label].append((time.monotonic() - t) * 1000 if ok else None)
        gaps = np.diff(pair_starts) * 1000
        actual = {label: (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))) for label, c in caps.items()}
        for c in caps.values():
            c.release()
        results[f"{width}x{height}"] = {"read_ms": reads, "pair_interval_ms": gaps.tolist(), "actual_size": actual}
        ok_reads = {k: [r for r in v if r is not None] for k, v in reads.items()}
        print(f"  {width}x{height} (actual {actual}): paired rate {1000 / np.median(gaps):.1f} Hz, read ms median "
              + ", ".join(f"{k} {np.median(v):.1f}" if v else f"{k} FAILED" for k, v in ok_reads.items()))
    return results


# ---- the arm ----

def write_gripper(bus, count):
    """The only way this script moves the gripper: the pickup floor, never below."""
    if not config.PICKUP_GRIPPER_FLOOR <= count <= config.PICKUP_GRIPPER_MAX:
        raise RuntimeError(f"Gripper goal {count} outside [{config.PICKUP_GRIPPER_FLOOR}, {config.PICKUP_GRIPPER_MAX}]")
    bus.write(GRIPPER, GOAL_POSITION, word(int(count)))


def slow_gripper(bus, from_count, to_count):
    steps = max(1, int(abs(to_count - from_count) / config.THROW_F3_GRIPPER_COUNTS_PER_S * 50))
    for k in range(1, steps + 1):
        write_gripper(bus, round(from_count + (to_count - from_count) * k / steps))
        time.sleep(0.02)
    time.sleep(0.3)


def move(bus, current, target):
    """Arm (1-4) slow ramp, then roll, then gripper; returns the new pose."""
    if any(current[m] != target[m] for m in (1, 2, 3, 4)):
        go(bus, current, target)
    if current[ROLL] != target[ROLL]:
        slow_motor(bus, ROLL, current[ROLL], target[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
    if current[GRIPPER] != target[GRIPPER]:
        slow_gripper(bus, current[GRIPPER], target[GRIPPER])
    return dict(target)


def mark_poses(x_cm, y_cm):
    """The teacher's approach for a ball at (x, y) cm: hover (jaw open), down (jaw open), pre-grasp (jaw closed)."""
    from sim.pickup_ik import pregrasp_table
    t = pregrasp_table()
    rel = cm_to_world(x_cm, y_cm) - t["axis"]
    r, theta = np.linalg.norm(rel), math.atan2(rel[1], rel[0])
    i = int(np.argmin(np.abs(t["ball_r"] - r) + 0.5 * np.abs(t["side"])))
    pan = round(math.atan2(math.sin(theta - t["ball_heading"][i]), math.cos(theta - t["ball_heading"][i])) / t["rad_per_count"])
    to_pose = lambda counts, grip: {**{m + 1: int(round(c)) for m, c in enumerate(counts)}, 1: int(round(counts[0] + pan)), GRIPPER: grip}
    return (to_pose(t["hovers"][i], OPEN), to_pose(t["poses"][i], OPEN), to_pose(t["poses"][i], S["pregrasp_gripper"]))


def segments(a, b):
    """The poses move() drives through from a to b: arm (1-4) first, then the roll, then the gripper."""
    after_arm = {**a, **{m: b[m] for m in (1, 2, 3, 4)}}
    after_roll = {**after_arm, ROLL: b[ROLL]}
    return [after_arm, after_roll, dict(b)]


def screen_route(route, phase):
    """Screen a route (list of poses) exactly as move() drives it. Returns problems."""
    problems = []
    for a, b in zip(route, route[1:]):
        problems += screen_path(segments(a, b), phase, start=a)
    return problems


def routes(held, start, p2, marks):
    """Every route of the session (the only ways the arm may move), with its screen phase."""
    unrolled_held = {**start, ROLL: held[ROLL], GRIPPER: held[GRIPPER]}
    out = {"held_to_start": ([held, start], "transit"), "start_to_p2": ([start, p2], "transit"),
           "p2_to_start": ([p2, start], "transit"),
           "start_to_held": ([start, unrolled_held, held], "transit")}
    for name, (hover, down, grasp) in marks.items():
        out[f"down_{name}"] = ([p2, hover, down, grasp], "pickup")
        out[f"up_{name}"] = ([grasp, down, hover, p2], "pickup")
    return out


def ask_text(prompt):
    try:
        return input(f"  {prompt} ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        return None


def main():
    folder = S["dir"] / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    record = {"script": "experiments/pickup/real_session1.py", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "settings": {k: (str(v) if k == "dir" else v) for k, v in S.items()}, "marks": [], "handoff": []}

    def save():
        (folder / "session.json").write_text(json.dumps(record, indent=1, default=str))

    print("=== Part A: cameras (no torque) ===")
    for index in range(4):
        cap = open_camera(index, 640, 480)
        ok, frame = cap.read()
        cap.release()
        if ok:
            cv2.imwrite(str(folder / f"camera_index{index}.jpg"), frame)
            print(f"  index {index}: frame saved ({frame.shape[1]}x{frame.shape[0]})")
    print(f"  Look at {folder}/camera_index*.jpg. The C920 is index {S['c920_index']}.")
    text = ask_text("Type the WRIST camera's index (blank = stop):")
    if not text:
        return
    wrist = int(text)
    record["wrist_index"] = wrist
    print("  Dual-camera FPS test ...")
    record["fps"] = fps_test(wrist, folder)
    save()

    print("\n=== Part B / C: the arm. Computing the approach poses for the marks (about a minute) ...")
    start, p2 = {**v7_start(), GRIPPER: OPEN}, dict(S["p2"])
    marks = {f"{x:g},{y:g}": mark_poses(x, y) for x, y in S["marks_cm"]}
    for name, (hover, down, grasp) in marks.items():
        print(f"  mark ({name}) cm: hover {list(hover.values())}, pre-grasp {list(grasp.values())}")
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        original_limit = {m: bus.read(m, TORQUE_LIMIT_REGISTER, 2) for m in MOTORS}
        while True:
            if not ask(f"Open the gripper by hand ({config.THROW_RL_GRIPPER_MIN}-{config.PICKUP_GRIPPER_MAX}) and hold the "
                       "arm HIGH, table clear."):
                return
            held = read_pose(bus)
            plan = routes(held, start, p2, marks)
            problems = []
            for name, (route, phase) in plan.items():
                problems += [f"{name}: {p}" for p in screen_route(route, phase)]
            if not config.THROW_RL_GRIPPER_MIN <= held[GRIPPER] <= config.PICKUP_GRIPPER_MAX:
                problems.append(f"gripper reads {held[GRIPPER]}: set it to "
                                f"{config.THROW_RL_GRIPPER_MIN}-{config.PICKUP_GRIPPER_MAX}")
            if not problems:
                print(f"  all {len(plan)} routes screened OK")
                break
            print("\n".join(problems) + "\nRefused (no torque). Adjust and retry.")
        record["held"] = held
        caps = {"c920": open_camera(S["c920_index"], 640, 480), "wrist": open_camera(wrist, 640, 480)}
        torque_on, current, where = False, dict(held), "held"

        def drive(name):
            """Drive one screened route (and only those). Returns False if the user stopped before it."""
            nonlocal current, where
            route, _ = plan[name]
            if route[0] != current:
                raise RuntimeError(f"route {name} does not start at the current pose")
            for target in route[1:]:
                current = move(bus, current, target)
            where = {"held_to_start": "start", "start_to_p2": "p2", "p2_to_start": "start", "start_to_held": "held"}.get(
                name, "grasp" if name.startswith("down_") else "p2")
            return True

        def retreat():
            """Back to the held pose along screened routes only, asking before each one (any stop or the end)."""
            if where == "grasp":
                mark = record["marks"][-1]["name"] if record["marks"] else None
                if mark and ask("Retreat: jaw open, up over the ball, back to P2. Hands clear."):
                    drive(f"up_{mark}")
            if where == "p2" and ask("Slow move up to v7_start. Hands clear."):
                drive("p2_to_start")
            if where == "start" and ask("Slow move back to your held pose. Hands clear."):
                drive("start_to_held")

        try:
            if not ask("Keep holding. Torque switches ON next (the arm holds where it is)."):
                return
            now = read_pose(bus)                              # the pose right before torque on
            drift = max(abs(now[m] - held[m]) for m in MOTORS)
            if drift > 30:
                print(f"The arm moved {drift} counts since the screen. Refused: run again.")
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((config.THROW_RL_REAL_P_GAIN,)) for m in MOTORS})
            bus.sync_write(TORQUE_LIMIT_REGISTER, {m: word(S["torque_limit"]) for m in MOTORS})
            torque_on = True                                  # a goal write switches torque on (STS3215)
            bus.goals(now)
            bus.torque(1)
            bus.verify_torque(1)
            current = dict(now)
            plan["held_to_start"] = ([current, start], "transit")
            if screen_route(*plan["held_to_start"]):
                print("The current pose's route to v7_start does not pass the screen: stopping.")
                return
            plan["start_to_held"] = ([start, {**start, ROLL: current[ROLL], GRIPPER: current[GRIPPER]}, current], "transit")
            if not ask("Torque is ON. Let go gently. Slow move to v7_start next. Hands clear."):
                return
            drive("held_to_start")
            snapshot(caps, folder, "v7_start")
            if not ask("Slow move down to P2 (the pickup start) next. Hands clear."):
                retreat()
                return
            drive("start_to_p2")
            snapshot(caps, folder, "p2")
            if ask("FIELD OF VIEW: lay a ruler flat on the table right under the gripper (along the arm), hands out of "
                   "the wrist camera's view."):
                snapshot(caps, folder, "p2_ruler")

            print("\n=== Ball marks: the teacher's approach ===")
            stopped = False
            for (x, y), name in zip(S["marks_cm"], marks):
                if not ask(f"Place the ball at x {x:g} cm, y {y:+g} cm (ruler; + = robot's left), remove the ruler, "
                           "hands clear. The arm goes over it and down."):
                    stopped = True
                    break
                record["marks"].append({"name": name, "mark_cm": [x, y], "pregrasp": marks[name][2], "ball": None})
                drive(f"down_{name}")
                snapshot(caps, folder, f"mark_{x:g}_{y:g}")
                result = ask_text("Ball: 'still' / 'nudged' (moved < 1 cm) / 'pushed' (moved more) / other:")
                record["marks"][-1]["ball"] = result
                save()
                if result is None or not ask("Jaw open, up over the ball, back to P2. Hands clear."):
                    stopped = True
                    break
                drive(f"up_{name}")
            if stopped:
                retreat()
                return

            print("\n=== Handoff check (5a.5): ball seated at P2 -> v7_start ===")
            for k in range(S["handoff_repeats"]):
                if not ask(f"Handoff {k + 1}/{S['handoff_repeats']}: seat the ball in the cup by hand (the arm is at P2, "
                           "cup level, jaw open), hands clear. The arm moves up to v7_start."):
                    break
                drive("p2_to_start")
                time.sleep(1.0)
                snapshot(caps, folder, f"handoff_{k + 1:02d}")
                result = ask_text("Ball still seated? 'y' / 'n' (fell out) / 'rim' (on the rim) / other:")
                record["handoff"].append({"repeat": k + 1, "seated": result, "pose": read_pose(bus)})
                save()
                if result is None or k == S["handoff_repeats"] - 1:
                    break
                if not ask("Take the ball out if it is still there, hands clear. Back down to P2."):
                    break
                drive("start_to_p2")
            retreat()
        finally:
            for cap in caps.values():
                try:
                    cap.release()
                except Exception as error:
                    print("camera release failed:", error)
            if torque_on:
                while True:
                    try:
                        input("\n>>> HOLD THE ARM NOW: torque switches OFF on Enter. ")
                        break
                    except (KeyboardInterrupt, EOFError):
                        print("  (press Enter when you hold the arm)")
            for label, action in (("torque off", lambda: bus.torque(0)),
                                  ("torque limit", lambda: bus.sync_write(TORQUE_LIMIT_REGISTER, original_limit)),
                                  ("P gain", lambda: bus.sync_write(P_GAIN, original_p)),
                                  ("acceleration", lambda: bus.sync_write(ACCELERATION, {m: d[:1] for m, d in original.items()})),
                                  ("goal speed", lambda: bus.sync_write(GOAL_SPEED, {m: d[5:7] for m, d in original.items()})),
                                  ("verify torque off", lambda: bus.verify_torque(0))):
                try:
                    action()
                except Exception as error:
                    print(f"RESTORE FAILED ({label}): {error}. Check the arm with so101.inspect_arm.")
            print("Torque OFF, original settings restored (see any failures above).", flush=True)
            save()
            print("Saved:", folder)


if __name__ == "__main__":
    main()
