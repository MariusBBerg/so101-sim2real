"""Step 7 Test 1: real-arm paired-motion payload mass ("heft") check (YOU run this).

Tests sim/heft_estimator.HeftEstimator on the real SO-101 arm with everyday desk objects placed in the cup:
  1. Moves slowly to a level high pose (heft_base: cup ~22.6 cm above table, tilt 3-13 deg throughout sweep).
  2. For each object you place in the cup (start with "empty" at 0 g as the baseline!):
     - Settles 1.0 s (static hold estimate), then runs a slow paired up/down sweep (1.8 s up, 1.8 s down) at 30 Hz.
     - Runs HeftEstimator (both static_hold and paired_wiggle) and prints raw mass (g) + zeroed delta vs empty (g).
     - Logs full raw telemetry (pos, goal, servo speed, finite-diff qvel, present_load) to data/multi_obj_heft/.

Hardware safety (CLAUDE.md): check_ready before torque on; every pose & sweep route screened with "transit" (5 cm)
before torque on; Enter before torque on; HOLD THE ARM prompt (Ctrl-C proof) before torque off; every servo register
restored independently in finally; logs opened with "x" (never overwritten).

Run in your own terminal:  .venv/bin/python -m experiments.multi_obj.real_heft_check
"""

import json
import time
from pathlib import Path

import numpy as np
import serial

import config
from experiments.pickup.real_5ca_pick_and_throw import read_all_motors, set_torque_limit
from experiments.pickup.real_session1 import move, screen_route
from experiments.throw.f1_speed_real import read_pose
from experiments.throw.rl_throw_real import OPEN, ROLL, check_goals_pose
from sim.arm import COUNTS_TO_RAD
from sim.heft_estimator import HeftEstimator, P_GAIN as HEFT_P_GAIN
from sim.throw_env import v7_start
from sim.throw_model import counts_to_angles
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN, ServoBus, word
from so101.session import ask, check_ready

OUT_DIR = config.DATA_DIR / "multi_obj_heft"
GRIPPER = 6
TORQUE_LIMIT_REG = 48
HEFT_TORQUE_LIMIT = 1000
HEFT_WRIST_COUNT = 2660               # ~8 deg cup tilt at mid-sweep (3.1..13.2 deg across sweep, cup ~22.6 cm up)
SWEEP_DIRECTION = np.array([0.0, 1.0, -0.85, 0.70, 0.0, 0.0])
SWEEP_AMPLITUDE_RAD = 0.11            # ~6.3 deg on shoulder lift; matches sim/heft_estimator._native_trajectory
SETTLE_S = 1.0
LEG_S = 1.8
RATE = 30.0
SWEEP_WINDOW = (0.20, 0.88)           # exclude turn-around accelerations from paired sweep samples


def _rad_per_count():
    q0 = counts_to_angles({m + 1: 2048.0 for m in range(6)}, calibrated=True)
    q1 = counts_to_angles({m + 1: 2049.0 for m in range(6)}, calibrated=True)
    return q1 - q0


def build_sweep_poses():
    """Return (start_v7, heft_base, low_pose, high_pose) as {motor: count} dicts + arrays."""
    start = {**v7_start(), GRIPPER: OPEN}
    base_d = {**start, 4: HEFT_WRIST_COUNT}
    base = np.array([base_d[m] for m in range(1, 7)], float)
    delta_counts = (SWEEP_AMPLITUDE_RAD * SWEEP_DIRECTION) / _rad_per_count()
    low = base - delta_counts
    high = base + delta_counts
    as_d = lambda arr: {m + 1: int(round(arr[m])) for m in range(6)}
    return start, base_d, as_d(low), as_d(high), base, delta_counts


def smooth_qvel(times, pos_counts):
    """Central finite-difference joint speeds (rad/s) over +-2 samples for clean low-speed velocity."""
    t = np.asarray(times, float)
    q = np.stack([counts_to_angles({m + 1: float(r[m]) for m in range(6)}, calibrated=True) for r in pos_counts])
    v = np.zeros_like(q)
    n = len(t)
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n - 1, i + 2)
        dt = t[hi] - t[lo]
        if dt > 1e-6:
            v[i] = (q[hi] - q[lo]) / dt
    return v


def run_heft_sweep(bus, base, delta_counts):
    """Run 1.0 s settle at low pose + 1.8 s up + 1.8 s down at 30 Hz. Returns telemetry dict."""
    dt = 1.0 / RATE
    n_settle = round(SETTLE_S * RATE)
    n_leg = round(LEG_S * RATE)
    total = n_settle + 2 * n_leg

    times, phases, pos_list, goal_list, spd_list, load_list = [], [], [], [], [], []
    t0 = time.monotonic()
    for k in range(total):
        step_t0 = time.monotonic()
        phase = (k - n_settle) / n_leg
        stroke = -1.0 + 2.0 * np.clip(phase, 0.0, 1.0) - 2.0 * np.clip(phase - 1.0, 0.0, 1.0)
        goal = base + stroke * delta_counts
        goal_d = {m + 1: int(round(goal[m])) for m in range(6)}
        for m in MOTORS:
            bus.write(m, GOAL_POSITION, word(goal_d[m]))
        pos, spd, load = read_all_motors(bus)
        times.append(time.monotonic() - t0)
        phases.append(float(phase))
        pos_list.append(pos.tolist())
        goal_list.append([goal_d[m] for m in MOTORS])
        spd_list.append((spd * COUNTS_TO_RAD).tolist())
        load_list.append(load.tolist())
        rem = dt - (time.monotonic() - step_t0)
        if rem > 0:
            time.sleep(rem)

    return {
        "times": times, "phases": phases, "pos": pos_list, "goal": goal_list,
        "servo_qvel": spd_list, "load": load_list, "n_settle": n_settle, "n_leg": n_leg,
    }


def analyze_sweep(telemetry, estimator):
    """Compute static and paired HeftEstimates from a recorded sweep."""
    pos = np.asarray(telemetry["pos"], float)
    goal = np.asarray(telemetry["goal"], float)
    phases = np.asarray(telemetry["phases"], float)
    qvel = smooth_qvel(telemetry["times"], pos)
    n_settle = int(telemetry["n_settle"])

    hold_mask = np.zeros(len(pos), bool)
    hold_mask[int(0.6 * n_settle):n_settle] = True
    lo, hi = SWEEP_WINDOW
    sweep_mask = ((phases >= lo) & (phases <= hi)) | ((phases >= 1.0 + lo) & (phases <= 1.0 + hi))

    est_static = estimator.estimate(pos[hold_mask], goal[hold_mask], qvel[hold_mask], paired=False)
    est_paired = estimator.estimate(pos[sweep_mask], goal[sweep_mask], qvel[sweep_mask], paired=True)
    return est_static, est_paired


def main():
    print("=== Step 7 Test 1: Real-Arm Paired-Motion Payload Mass ('Heft') Check ===")
    start, base_d, low_d, high_d, base, delta_counts = build_sweep_poses()
    sweep_route = [start, base_d, low_d, high_d, low_d, base_d, start]
    sweep_probs = screen_route(sweep_route, "transit")
    if sweep_probs:
        raise SystemExit("Sweep route failed transit screen:\n" + "\n".join(sweep_probs))

    folder = OUT_DIR / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Logging to {folder}")
    estimator = HeftEstimator(p_gain=HEFT_P_GAIN)
    results = []

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        original_limit = {m: bus.read(m, TORQUE_LIMIT_REG, 2) for m in MOTORS}

        while True:
            if not ask(f"Open the gripper by hand ({config.THROW_RL_GRIPPER_MIN}-{OPEN}) and hold the arm HIGH, "
                       "table clear."):
                return
            held = read_pose(bus)
            unrolled_held = {**start, ROLL: held[ROLL], GRIPPER: held[GRIPPER]}
            problems = []
            for label, r in (("held->v7_start", [held, start]), ("v7_start->held", [start, unrolled_held, held])):
                problems += [f"{label}: {p}" for p in screen_route(r, "transit")]
            if not config.THROW_RL_GRIPPER_MIN <= held[GRIPPER] <= OPEN:
                problems.append(f"gripper reads {held[GRIPPER]}: open to {config.THROW_RL_GRIPPER_MIN}-{OPEN}")
            if not problems:
                print("  All transit routes screened OK.")
                break
            print("\n".join(problems) + "\nRefused (no torque). Adjust and retry.")

        torque_on = False
        try:
            if not ask(f"Keep holding. Torque switches ON next (P={HEFT_P_GAIN}, torque limit={HEFT_TORQUE_LIMIT})."):
                return
            now = read_pose(bus)
            drift = max(abs(now[m] - held[m]) for m in MOTORS)
            if drift > 30:
                print(f"Arm drifted {drift} counts since screen. Refused.")
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((HEFT_P_GAIN,)) for m in MOTORS})
            for m in MOTORS:
                if bus.read(m, P_GAIN, 1)[0] != HEFT_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            set_torque_limit(bus, HEFT_TORQUE_LIMIT, label="heft init")
            torque_on = True
            bus.goals(check_goals_pose(now))
            bus.torque(1)
            bus.verify_torque(1)
            current = dict(now)
            if not ask("Torque ON. Let go gently. Slow move to level heft pose next (hands clear)."):
                return
            current = move(bus, current, start)
            current = move(bus, current, base_d)

            empty_paired_g = None
            idx = 1
            print("\nTip: start with 'empty' (0 g) first so we can report both raw and zeroed delta mass!")
            while True:
                label = input(f"\nItem #{idx} name (e.g. empty, cap, ball, coins; blank to finish): ").strip()
                if not label:
                    break
                true_str = input("  Scale weight in grams (optional, Enter to skip): ").strip()
                true_g = float(true_str) if true_str else None
                if not ask(f"Place '{label}' gently in the cup, hands clear. Enter to run 4.6 s paired wiggle."):
                    break
                current = move(bus, current, low_d)
                tel = run_heft_sweep(bus, base, delta_counts)
                current = move(bus, read_pose(bus), base_d)
                est_static, est_paired = analyze_sweep(tel, estimator)
                if empty_paired_g is None and (label.lower() == "empty" or true_g == 0.0):
                    empty_paired_g = est_paired.mass_g
                delta_g = None if empty_paired_g is None else est_paired.mass_g - empty_paired_g
                err_str = ""
                if true_g is not None and delta_g is not None:
                    err_str = f" | delta_err={delta_g - true_g:+.1f} g"
                elif true_g is not None:
                    err_str = f" | raw_err={est_paired.mass_g - true_g:+.1f} g"
                delta_txt = "n/a" if delta_g is None else f"{delta_g:+.1f} g"
                print(f"  RESULT '{label}': paired={est_paired.mass_g:.1f} +- {est_paired.uncertainty_kg*1000:.1f} g "
                      f"(samples={est_paired.samples}, snr={est_paired.snr:.2f}) | vs_empty={delta_txt}{err_str} "
                      f"| static={est_static.mass_g:.1f} g")
                rec = {
                    "idx": idx, "label": label, "true_g": true_g,
                    "paired_g": est_paired.mass_g, "paired_unc_g": est_paired.uncertainty_kg * 1000,
                    "paired_snr": est_paired.snr, "paired_samples": est_paired.samples,
                    "delta_vs_empty_g": delta_g,
                    "static_g": est_static.mass_g, "static_unc_g": est_static.uncertainty_kg * 1000,
                    "telemetry": tel,
                }
                with open(folder / f"item{idx:02d}_{label.replace(' ', '_')}.json", "x") as f:
                    json.dump(rec, f, indent=1)
                results.append(rec)
                idx += 1

            if results:
                print("\n=== Summary ===")
                for r in results:
                    tg = "—" if r["true_g"] is None else f"{r['true_g']:5.1f} g"
                    dg = "—" if r["delta_vs_empty_g"] is None else f"{r['delta_vs_empty_g']:+5.1f} g"
                    print(f"  {r['label']:14s}: true {tg} | raw paired {r['paired_g']:5.1f} g | vs_empty {dg} "
                          f"(n={r['paired_samples']})")

            now_end = read_pose(bus)
            if not screen_route([now_end, start], "transit"):
                if ask("Done. Slow move back to v7_start -> held pose (hands clear)?"):
                    current = move(bus, now_end, start)
                    unrolled = {**start, ROLL: held[ROLL], GRIPPER: held[GRIPPER]}
                    if not screen_route([start, unrolled, held], "transit"):
                        current = move(bus, start, unrolled)
                        move(bus, current, held)
        finally:
            if torque_on:
                while True:
                    try:
                        input("\n>>> HOLD THE ARM NOW: torque switches OFF on Enter. ")
                        break
                    except (KeyboardInterrupt, EOFError):
                        print("  (press Enter only while holding the arm)")
            for label, fn in (
                ("torque off", lambda: bus.torque(0)),
                ("torque limit", lambda: bus.sync_write(TORQUE_LIMIT_REG, original_limit)),
                ("P gain", lambda: bus.sync_write(P_GAIN, original_p)),
                ("acceleration", lambda: bus.sync_write(ACCELERATION, {m: d[:1] for m, d in original.items()})),
                ("goal speed", lambda: bus.sync_write(GOAL_SPEED, {m: d[5:7] for m, d in original.items()})),
                ("verify torque off", lambda: bus.verify_torque(0)),
            ):
                try:
                    fn()
                except Exception as err:
                    print(f"RESTORE FAILED ({label}): {err}. Check with so101.inspect_arm.")
            print("Torque OFF, all original servo settings restored.", flush=True)
            print("Saved logs in:", folder)


if __name__ == "__main__":
    main()
