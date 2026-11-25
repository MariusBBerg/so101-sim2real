"""Step 5a.1 (torque-held variant): arm holds each pose itself so you can measure with both hands.

Part 1 (torque ON, all poses & paths screened >= 5 cm above table before torque on):
  1. You open the gripper by hand (>= THROW_RL_GRIPPER_MIN) and hold the arm HIGH.
  2. Every move (held -> P1 -> P2 -> P3 -> P4 -> P1 -> held) is screened with bowl_real.screen.
  3. Torque turns ON at the held pose (P 32, accel/speed 0), then slow ramps visit 4 poses:
       P1: v7_start (high, straight, cup ~20 deg)
       P2: low near (straight, cup level, ~10.8 cm up)
       P3: low far  (straight, cup level, ~12.3 cm up)
       P4: low side (~30 deg left, cup level, ~11.0 cm up)
  4. At each pose, measure the cup opening centre 'x y z' in cm with a ruler (sim shown only AFTER
     you type yours). You can skip any pose with blank Enter or stop anytime with Ctrl-C.
  5. Slow return to the held pose, prompt to HOLD THE ARM, torque OFF, original settings restored.

Part 2 (torque OFF, verified):
  Runs pose_probe.probe_jaw (close the moving jaw slowly by hand to touch the cup, then a seated
  ball) so you get both measurements in one run.

Run from the repo root:  .venv/bin/python -m experiments.pickup.pose_probe_held
Output: data/pickup_pose_probe/held_<timestamp>.json (never overwritten).
"""

import json
import time

import serial

import config
from experiments.pickup.pose_probe import P, SimCup, ask_xyz, probe_jaw, read_median
from experiments.throw.bowl_real import screen
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_throw_real import GRIPPER, OPEN, ROLL, check_goals_pose, slow_gripper
from sim.throw_env import v7_start
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_SPEED, MOTORS, P_GAIN, ServoBus, word
from so101.session import ask, check_ready

# Screened torque-held poses (all keep gripper >= 6.8 cm above the table, cup lowest >= 9.1 cm,
# roll 2048, gripper open 3200). P2-P4 have a level cup (~2 deg tilt) at near, far, and ~30 deg left.
HELD_POSES = (
    ("P1", "v7_start (high, straight, cup ~20 deg)", {**v7_start(), GRIPPER: OPEN}),
    ("P2", "low near (straight, cup level)", {1: 1381, 2: 1994, 3: 2982, 4: 1261, 5: 2048, 6: OPEN}),
    ("P3", "low far (straight, cup level)", {1: 1381, 2: 2174, 3: 2562, 4: 1501, 5: 2048, 6: OPEN}),
    ("P4", "low side (~30 deg left, cup level)", {1: 1040, 2: 2054, 3: 2862, 4: 1321, 5: 2048, 6: OPEN}),
)


def _session_moves(held, poses):
    """Every straight joint-space move in Part 1, for upfront safety screening."""
    p1 = poses[0][2]
    at_start = {**held, **{m: p1[m] for m in (1, 2, 3, 4)}}
    rolled = {**at_start, ROLL: p1[ROLL]}
    ready = {**rolled, GRIPPER: OPEN}
    moves = [
        (held, at_start, "held -> P1 arm", []),
        (at_start, rolled, "wrist roll -> P1", []),
        (rolled, ready, "gripper -> open", []),
    ]
    for (na, _, pa), (nb, _, pb) in zip(poses, poses[1:]):
        moves.append((pa, pb, f"{na} -> {nb}", []))
    for name, _, p in poses[1:]:
        moves.append((p, p1, f"{name} -> P1 (return)", []))
    unrolled = {**p1, ROLL: held[ROLL]}
    home = {**unrolled, **{m: held[m] for m in (1, 2, 3, 4)}}
    moves.append((p1, unrolled, "P1 roll -> held", []))
    moves.append((unrolled, home, "P1 -> held", []))
    return moves, at_start, ready


def run_part1(bus, cup, record):
    check_ready(bus)
    original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
    original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}

    while True:
        if not ask(f"Open the gripper by hand (count >= {config.THROW_RL_GRIPPER_MIN}) and hold the arm HIGH: "
                   "gripper well above the table, table clear."):
            return False
        held = read_pose(bus)
        moves, at_start, _ = _session_moves(held, HELD_POSES)
        problems = screen(moves)
        if held[GRIPPER] < config.THROW_RL_GRIPPER_MIN:
            problems.append(f"gripper reads {held[GRIPPER]}: open it to >= {config.THROW_RL_GRIPPER_MIN}")
        if not problems:
            break
        print("\n".join(problems) + "\nRefused (no torque). Adjust how you hold it and retry.")

    record["held"] = held
    torque_on = False
    try:
        if not ask("Keep holding. Torque switches ON next (arm holds where it is)."):
            return False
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

        if not ask("Torque is ON. Let go gently. Slow moves to P1 (v7_start) follow. Hands clear."):
            return False
        go(bus, held, at_start)
        slow_motor(bus, ROLL, held[ROLL], HELD_POSES[0][2][ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
        slow_gripper(bus, held[GRIPPER], OPEN)
        current = dict(HELD_POSES[0][2])

        print("\n=== Part 1: cup position at 4 torque-held poses ===")
        print("Measure the CENTRE OF THE CUP'S OPENING (the rim circle) in cm:")
        print("  x = straight out from the base's front edge")
        print("  y = sideways from the centre line (+ = robot's LEFT seen from behind, 0 = centre)")
        print("  z = height straight up from the table")
        print("Sim numbers are shown only AFTER you type your measurement.")

        for i, (name, description, target) in enumerate(HELD_POSES):
            if i > 0:
                if not ask(f"Next: slow move to {name} ({description}). Ruler & hands clear?"):
                    break
                go(bus, current, target)
                current = dict(target)
            print(f"\n{name}: {description} (holding steady — measure with both hands)")
            pose = read_median(bus, P["reads_per_pose"])
            print("  actual counts:", " ".join(f"{m}:{pose[m]}" for m in MOTORS),
                  " | hold err:", " ".join(f"{m}:{pose[m] - target[m]:+d}" for m in (1, 2, 3, 4, 5)))
            try:
                measured = ask_xyz()
            except (KeyboardInterrupt, EOFError):
                print()
                break
            after = read_median(bus, P["reads_per_pose"])
            drift = max(abs(after[m] - pose[m]) for m in (1, 2, 3, 4, 5))
            sim_actual = cup.at(pose)
            sim_goal = cup.at(target)
            entry = {
                "name": name, "goal": target, "pose": pose, "pose_after": after,
                "drift_counts": drift, "sim": sim_actual, "sim_goal": sim_goal, "measured": measured,
            }
            print(f"  sim (at actual counts): x {sim_actual['x_cm']:.1f}, y {sim_actual['y_cm']:+.1f}, "
                  f"z {sim_actual['z_cm']:.1f} cm; tilt {sim_actual['tilt_deg']:.0f} deg; "
                  f"cup lowest {sim_actual['cup_lowest_cm']:.1f} cm")
            if measured:
                entry["real_minus_sim_cm"] = {k: measured[k] - sim_actual[k] for k in ("x_cm", "y_cm", "z_cm")}
                d = entry["real_minus_sim_cm"]
                print(f"  real - sim: x {d['x_cm']:+.1f}, y {d['y_cm']:+.1f}, z {d['z_cm']:+.1f} cm")
            record["poses"].append(entry)

        p1 = HELD_POSES[0][2]
        if current != p1 and not screen([(current, p1, "return -> P1", [])]):
            if ask("Finished Part 1. Hands clear — slow move back to P1 then held pose?"):
                go(bus, current, p1)
                current = dict(p1)
        if current == p1:
            unrolled = {**p1, ROLL: held[ROLL]}
            home = {**unrolled, **{m: held[m] for m in (1, 2, 3, 4)}}
            if not screen([(p1, unrolled, "roll back", []), (unrolled, home, "arm back to held", [])]):
                if ask("Hands clear — slow return to the held pose next?"):
                    slow_motor(bus, ROLL, p1[ROLL], held[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
                    go(bus, unrolled, home)
    finally:
        if torque_on:
            try:
                input("\n>>> HOLD THE ARM NOW: torque switches OFF on Enter. ")
            except (KeyboardInterrupt, EOFError):
                print()
        bus.torque(0)
        bus.sync_write(P_GAIN, original_p)
        bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
        bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
        bus.verify_torque(0)
        print("Torque OFF, original settings restored.", flush=True)
    return True


def main():
    P["dir"].mkdir(parents=True, exist_ok=True)
    path = P["dir"] / f"held_{time.strftime('%Y%m%d_%H%M%S')}.json"
    record = {
        "script": "experiments/pickup/pose_probe_held.py",
        "mode": "torque_held_part1_torque_off_part2",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "v7_start": v7_start(),
        "point": "cup opening centre, ruler frame (cm)",
        "poses": [],
        "jaw": {},
    }
    cup = SimCup()
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        try:
            ok = run_part1(bus, cup, record)
            if ok and ask("Torque is OFF. Run Part 2 now (manual jaw-meets-cup & jaw-meets-ball counts)?"):
                bus.verify_torque(0)
                probe_jaw(bus, cup, record)
        finally:
            if record["poses"] or record["jaw"]:
                with open(path, "x") as f:
                    json.dump(record, f, indent=1)
                print("\nSaved:", path)


if __name__ == "__main__":
    main()
