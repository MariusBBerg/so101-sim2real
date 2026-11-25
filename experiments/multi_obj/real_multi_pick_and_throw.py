"""Step 7: autonomous multi-object pick -> weigh -> throw on the real SO-101 arm. YOU run this.

plans/step7_multi_object.md, Phase 2 item 3. Refuses to start until config.MULTI_OBJ_REAL["actor"] is set (after the
held-out sim gate, LAB_NOTES Step 7 C) and config.MULTI_OBJ_C920["homography"] is set (after the camera check, D).

Session start (arm at v7_start, torque on):
  a. HEFT TARES at the level heft pose (experiments/multi_obj/real_heft_check.py's sweep, unchanged): one wiggle with
     the cup EMPTY (occupancy reference) and one with the 28.5 g ball (mass reference: the 2026-11-24 data show an
     empty-cup tare leaves objects ~9 g heavy; LAB_NOTES Step 7). You place / remove the ball by hand at the heft pose.
  b. C920 REFERENCE: the pickup zone empty, arm at v7_start -> sim/table_locator.TableLocator.set_reference.
Per trial:
  1. You place one object in the pickup zone and the bowl in the throw band. Locator -> object (x, y, diam); frozen
     head_v4.pt -> bowl; the aim and the throw screens as Step 6.
  2. Pickup, 30 Hz: wrist frame -> wrist_obj.pt (rel, extents, p) + the C920 input from the locator (async, a new
     output every c920_every steps: a fix consistent with the last one -> p_seen; otherwise the last fix with p_occ,
     what the sim's C920 model does when the cup hides the ball) + encoders -> the 42 ActorInputs -> the GRU.
     Handoff = learned trigger OR SeatedRule (Step 6, with wrist_obj's rel / p). At most one retry.
  3. Level-cup handoff -> v7_start -> heft pose -> paired wiggle. mass_occ = paired - empty tare; below
     empty_threshold_g the cup counts as empty and there is no throw. mass = paired - ball tare + 28.5 g.
  4. Throw solve (experiments/multi_obj/throw_solve.py): v7a's target for this mass and size; refused -> no throw.
     Register 48 back to 1000 (verified), pan to the bowl, frozen v7a throw (Step 6's run_throw, per-step check).
  5. Stage outcomes typed by you; everything logged per trial.

Hardware safety (CLAUDE.md): check_ready before torque on; every route screened before torque on; Enter before torque
on; SHA256 of every frozen model / plan; HOLD THE ARM prompt (Ctrl-C proof) before torque off; every servo register
restored independently in finally; logs opened with "x".

Run in your own terminal:  .venv/bin/python -m experiments.multi_obj.real_multi_pick_and_throw
"""

import json
import math
import time

import cv2
import numpy as np
import serial

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.multi_obj.c920_bgdiff_check import grab, make_locator
from experiments.multi_obj.real_heft_check import analyze_sweep, build_sweep_poses, run_heft_sweep
from experiments.multi_obj.throw_solve import ThrowSolver
from experiments.pickup.perception_data import build_const
from experiments.pickup.real_5ca_cam_check import detect_cameras, open_dual_cameras, preview_framing, read_fresh
from experiments.pickup.real_5ca_pick_and_throw import (
    GRIPPER, PAN, PAN_COUNTS_PER_S, RATE, AsyncC920Worker, ask_stage_outcomes, execute_level_handoff,
    plan_level_handoff, plan_retreat_to_p2, read_all_motors, set_torque_limit, sha256,
)
from experiments.pickup.real_5cb_pick_and_throw import CupHeight, DoneTrigger, screen_goal, wrist_small
from experiments.pickup.real_session1 import move, screen_route, slow_gripper
from experiments.rl_pickup.real_step6_pick_and_throw import open_jaw_gently, read_c920_frame
from experiments.throw.bowl_plan import BowlStepCheck, PinnedController, make_env as make_throw_env
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_real_plan import ruler_x
from experiments.throw.rl_throw_real import OPEN, ROLL, check_goals_pose, run_throw
from experiments.throw.vision_throw import bowl_places, screen as screen_bowl, screen_throw
from sim import sensor_model as SM
from sim.arm import COUNTS_TO_RAD
from sim.heft_estimator import P_GAIN as HEFT_P_GAIN
from sim.heft_estimator import HeftEstimator
from sim.multi_object_vision import WristObjectEstimator
from sim.pickup_e2e import c920_input
from sim.pickup_model import build_pickup_model
from sim.pickup_rl import ActorInputs, ActorNP, SeatedRule
from sim.table_locator import consistent, load_homography
from sim.throw_bowl import aim, policy_target_cm
from sim.throw_env import v7_start
from sim.throw_model import counts_to_angles
from sim.vision_model import Estimator as BowlEstimator
from so101.cameras import load_undistortion
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN, VOLTAGE, ServoBus, word
from so101.session import ask, check_ready

S = config.MULTI_OBJ_REAL
S6 = config.PICKUP_STEP6_REAL           # cameras, C920 cadence, triggers, pickup torque limit, throw plan, head_v4
TORQUE_LIMIT_REG = 48


def verify_frozen_models():
    if S["actor"] is None or S["actor_sha256"] is None:
        raise SystemExit("config.MULTI_OBJ_REAL['actor'] is not set: the held-out sim gate (LAB_NOTES Step 7 C) "
                         "has not passed yet.")
    if config.MULTI_OBJ_C920["homography"] is None:
        raise SystemExit("config.MULTI_OBJ_C920['homography'] is not set: run experiments.multi_obj.c920_bgdiff_check "
                         "first (LAB_NOTES Step 7 D).")
    for path, expected, label in (
        (S["actor"], S["actor_sha256"], "multi-object actor"),
        (S["wrist_obj_ckpt"], S["wrist_obj_sha256"], "wrist_obj.pt"),
        (S["throw_policy"], S["throw_policy_sha256"], "v7a seed2.npz"),
        (S6["throw_head"], S6["throw_head_sha256"], "head_v4.pt"),
        (S6["throw_plan"], S6["throw_plan_sha256"], "throw plan.json"),
    ):
        if not path.exists():
            raise SystemExit(f"Missing frozen {label}: {path}")
        got = sha256(path)
        if got != expected:
            raise SystemExit(f"SHA256 mismatch for {label} ({path}): got {got}, expected {expected}")


class LocatorC920:
    """The locator in AsyncC920Worker's estimator slot: frame -> {"ball_cm", "ball_vis", "fix"}. A fix consistent
    with the last good one (sim/table_locator.consistent) is reported with p_seen; anything else (merged with the arm,
    hidden, jumped) repeats the last good position with p_occ. p_seen / p_occ = the medians of the sim C920 model's
    p quantiles, so the policy sees values from its training distribution."""

    def __init__(self, locator):
        P = SM.load_params()
        self.locator = locator
        self.p_seen = float(np.median(P["c920_p_vis_q"]))
        self.p_occ = float(np.median(P["c920_p_occ_q"]))
        self.last_xy, self.start_area = None, None

    def seed(self, fix):
        self.last_xy, self.start_area = (fix["x_cm"], fix["y_cm"]), fix["area_px"]

    def __call__(self, frame, order="bgr"):
        fix = self.locator.locate(frame)
        brief = {k: fix.get(k) for k in ("found", "x_cm", "y_cm", "diam_cm", "area_px", "n_blobs", "touches_zone_edge")}
        if self.last_xy is not None and consistent(fix, self.last_xy, self.start_area):
            self.last_xy = (fix["x_cm"], fix["y_cm"])
            return {"ball_cm": self.last_xy, "ball_vis": self.p_seen, "fix": brief}
        xy = self.last_xy if self.last_xy is not None else (0.0, 0.0)
        return {"ball_cm": xy, "ball_vis": self.p_occ, "fix": brief}


class MultiPolicy:
    """wrist_obj.pt (rel, extents, p) -> the Step 6 ActorInputs (rel, p; extents logged only) -> the GRU."""

    def __init__(self, actor, wrist_est, inputs):
        self.actor, self.wrist_est, self.inputs = actor, wrist_est, inputs

    def reset(self):
        self.actor.reset()

    def step(self, wrist_rgb_small, c920_in, enc, qvel, goal):
        rel, extents, p = self.wrist_est(wrist_rgb_small, order="rgb")
        action, done_p = self.actor.step(self.inputs(rel, p, c920_in, enc, qvel, goal))
        return action, done_p, {"wrist_rel_mm": np.asarray(rel) * 1000, "wrist_p": float(p),
                                "wrist_extents_mm": np.asarray(extents) * 1000}


def run_attempt(bus, wrist_cap, map1, map2, c920_worker, policy, cup_kin, const, folder, tag, rule, c920_seed):
    """Step 6's run_actor_attempt with the multi-object policy and the locator C920 input. -> (handoff, log)."""
    pos0, _, _ = read_all_motors(bus)
    goal = np.asarray(pos0, float)
    policy.reset()
    rule.reset()
    trigger = DoneTrigger(S6["done_thresh"], S6["done_steps"])
    fired_by, stop_reason, succeeded = None, None, False
    _, last_seq = c920_worker.poll(-1)
    c920_out, age = c920_seed, 0
    dt = 1.0 / RATE
    steps_log, snaps = [], 0
    t_start = time.monotonic()
    for k in range(S6["max_pickup_steps"]):
        step_t0 = time.monotonic()
        pos, spd, _ = read_all_motors(bus)
        enc = counts_to_angles({m + 1: float(pos[m]) for m in range(6)}, calibrated=True)
        qvel = spd * COUNTS_TO_RAD
        ok, fw = wrist_cap.read()
        und = cv2.remap(fw, map1, map2, cv2.INTER_LINEAR) if ok else None
        if k > 0:
            fresh = None
            if age + 1 >= S6["c920_every"]:
                fresh, last_seq = c920_worker.poll(last_seq)
            if fresh is not None:
                c920_out, age = fresh, 0
            else:
                age += 1
        action, done_p, info = policy.step(wrist_small(und), c920_input(c920_out, age), enc, qvel, goal)
        if not np.all(np.isfinite(action)) or not math.isfinite(done_p):
            stop_reason = "non-finite actor output"
            print(f"  STOP: {stop_reason} at k={k} (goal held)")
            break
        action = np.clip(action, -1.0, 1.0)
        goal, prop_dict, refused = screen_goal(goal, action, const)
        learned = trigger.update(done_p, goal[5])          # both triggers BEFORE the new goal is written (Step 6)
        by_rule = rule.update(enc, np.asarray(info["wrist_rel_mm"]) / 1000, info["wrist_p"], goal)
        done = learned or by_rule
        if done:
            fired_by = "learned" if learned else "rule"
            prop_dict = {m: int(round(pos[m - 1])) for m in MOTORS}           # freeze at the measured pose
            prop_dict[GRIPPER] = int(np.clip(prop_dict[GRIPPER], config.PICKUP_GRIPPER_FLOOR, config.PICKUP_GRIPPER_MAX))
        for m in MOTORS:
            val = prop_dict[m]
            if m == GRIPPER and not (config.PICKUP_GRIPPER_FLOOR <= val <= config.PICKUP_GRIPPER_MAX):
                raise RuntimeError(f"Pickup gripper {val} outside floor/max")
            bus.write(m, GOAL_POSITION, word(val))
        cup_z = float(cup_kin(enc))
        if und is not None and (k in (0, 60, 120) or (cup_z > 0.08 and k % 5 == 0 and snaps < 12)):
            cv2.imwrite(str(folder / f"{tag}_wrist_k{k:03d}.jpg"), und)
            snaps += cup_z > 0.08
        steps_log.append({
            "k": k, "t": round(time.monotonic() - t_start, 3), "pos": np.round(pos, 1).tolist(),
            "goal": [prop_dict[m] for m in MOTORS], "action": np.round(action, 3).tolist(), "refused": refused,
            "done_p": round(done_p, 3), "done_run": trigger.run, "rule_hits": int(sum(rule.hist)), "frozen": bool(done),
            "c920_age": age, "c920_cm": None if c920_out is None else [round(v, 1) for v in c920_out["ball_cm"]],
            "c920_p": None if c920_out is None else round(float(c920_out["ball_vis"]), 3),
            "c920_fix": None if c920_out is None else c920_out.get("fix"),
            "wrist_rel_mm": np.round(info["wrist_rel_mm"], 1).tolist(), "wrist_p": round(info["wrist_p"], 3),
            "wrist_extents_mm": np.round(info["wrist_extents_mm"], 1).tolist(),
            "cup_z_cm": round(cup_z * 100, 1), "wrist_ok": bool(ok),
        })
        if done:
            succeeded = True
            break
        rem = dt - (time.monotonic() - step_t0)
        if rem > 0:
            time.sleep(rem)
    log = {"tag": tag, "done_triggered": succeeded, "trigger": fired_by, "stop": stop_reason, "steps": len(steps_log),
           "end_pose": read_pose(bus), "trace": steps_log}
    with open(folder / f"{tag}.json", "x") as f:
        json.dump(log, f, indent=1, default=str)
    return succeeded, log


def object_extents_m(attempt_log, fallback_diam_cm):
    """Median wrist_obj extents over the last 10 traced frames with p >= extents_min_p; else a cube of the C920
    diameter. Returns (extents_m (3,), source)."""
    frames = [s["wrist_extents_mm"] for s in attempt_log["trace"][-10:] if s["wrist_p"] >= S["extents_min_p"]]
    if len(frames) >= 3:
        return np.median(np.asarray(frames), axis=0) / 1000, f"wrist_obj ({len(frames)} frames)"
    d = fallback_diam_cm / 100
    return np.array([d, d, d]), "c920 diameter (cube)"


def heft(bus, current, poses, estimator, label):
    """start -> heft base -> low -> 4.6 s paired sweep -> base -> start (all screened at session start)."""
    start, base_d, low_d, base, delta = poses
    current = move(bus, current, base_d)
    current = move(bus, current, low_d)
    telemetry = run_heft_sweep(bus, base, delta)
    current = move(bus, read_pose(bus), base_d)
    _, paired = analyze_sweep(telemetry, estimator)
    print(f"  HEFT {label}: paired {paired.mass_g:.1f} +- {paired.uncertainty_kg * 1000:.1f} g "
          f"(samples {paired.samples}, snr {paired.snr:.2f})")
    return current, {"label": label, "paired_g": paired.mass_g, "paired_unc_g": paired.uncertainty_kg * 1000,
                     "samples": paired.samples, "snr": paired.snr, "telemetry": telemetry}


def main():
    print("=== Step 7: multi-object pick -> weigh -> throw ===")
    verify_frozen_models()
    folder = S["dir"] / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Logging to {folder}")

    print("Building the throw solver and compiling it (one dummy solve; a few minutes, before any torque) ...")
    throw_plan = json.loads(S6["throw_plan"].read_text())
    solver = ThrowSolver(S["throw_policy"], [int(t) for t in throw_plan["targets"]])
    t0 = time.monotonic()
    # Both batch sizes the trials use: unknown shape (all 4) and one typed shape. jit compiles per batch size;
    # trial 1 recompiled ~90 s mid-trial when only the first was warmed up.
    solver.solve(config.MULTI_OBJ_REAL["known_ball_g"] / 1000, (0.04, 0.04, 0.04), 34)
    solver.solve(config.MULTI_OBJ_REAL["known_ball_g"] / 1000, (0.04, 0.04, 0.04), 34, "sphere")
    print(f"  solver ready ({time.monotonic() - t0:.0f} s)")

    c920_idx, wrist_idx = detect_cameras()
    if c920_idx is None:
        return
    map1, map2, _ = load_undistortion(S6["wrist_calib"])
    H, size = load_homography(config.MULTI_OBJ_C920["homography"])
    if tuple(size) != tuple(config.PICKUP_5CA_REAL["c920_size"]):
        raise SystemExit(f"homography fitted at {size}, the runner captures {config.PICKUP_5CA_REAL['c920_size']}")
    locator = make_locator(H)
    const = build_const()
    pickup_model = build_pickup_model()
    cup_kin = CupHeight(pickup_model)
    policy = MultiPolicy(ActorNP(str(S["actor"])), WristObjectEstimator(S["wrist_obj_ckpt"], device="cpu"),
                         ActorInputs(pickup_model, const["rest"]))
    rule = SeatedRule(pickup_model, const["rest"])
    bowl_est = BowlEstimator(S6["throw_head"])
    throw_env = make_throw_env()
    throw_policy = NumpyPolicy(S["throw_policy"])
    estimator = HeftEstimator(p_gain=HEFT_P_GAIN)
    start = {**v7_start(), GRIPPER: OPEN}
    _, base_d, low_d, high_d, base, delta = build_sweep_poses()
    heft_poses = (start, base_d, low_d, base, delta)

    c920_cap, wrist_cap = open_dual_cameras(c920_idx, wrist_idx)
    c920_est = LocatorC920(locator)
    c920_worker = AsyncC920Worker(c920_cap, c920_est)
    session = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tares": {}, "trials": []}

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        original_limit = {m: bus.read(m, TORQUE_LIMIT_REG, 2) for m in MOTORS}

        while True:
            if not ask(f"Open the gripper by hand ({config.THROW_RL_GRIPPER_MIN}-{OPEN}) and hold the arm HIGH, "
                       "table clear."):
                c920_cap.release()
                wrist_cap.release()
                return
            held = read_pose(bus)
            unrolled_held = {**start, ROLL: held[ROLL], GRIPPER: held[GRIPPER]}
            problems = []
            for label, r in (("held->v7_start", [held, start]), ("v7_start->held", [start, unrolled_held, held]),
                             ("heft sweep", [start, base_d, low_d, high_d, low_d, base_d, start])):
                problems += [f"{label}: {p}" for p in screen_route(r, "transit")]
            if not config.THROW_RL_GRIPPER_MIN <= held[GRIPPER] <= OPEN:
                problems.append(f"gripper reads {held[GRIPPER]}: open to {config.THROW_RL_GRIPPER_MIN}-{OPEN}")
            if not problems:
                print("  All transit and heft routes screened OK.")
                break
            print("\n".join(problems) + "\nRefused (no torque). Adjust and retry.")

        torque_on = False
        try:
            if not ask("Keep holding. Torque switches ON next (P=32, torque limit 500)."):
                return
            now = read_pose(bus)
            if max(abs(now[m] - held[m]) for m in MOTORS) > 30:
                print("Arm drifted since the screen. Refused.")
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((config.THROW_RL_REAL_P_GAIN,)) for m in MOTORS})
            for m in MOTORS:
                if bus.read(m, P_GAIN, 1)[0] != config.THROW_RL_REAL_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            set_torque_limit(bus, S6["pickup_torque_limit"], label="init")
            torque_on = True
            bus.goals(check_goals_pose(now))
            bus.torque(1)
            bus.verify_torque(1)
            current = dict(now)
            if screen_route([current, start], "transit"):
                print("Current pose -> v7_start failed screen: stopping.")
                return
            if not ask("Torque ON. Let go gently. Slow move to v7_start next (hands clear)."):
                return
            current = move(bus, current, start)
            if not preview_framing(c920_cap, wrist_cap, map1, map2):
                return

            # (a) heft tares.
            set_torque_limit(bus, S["heft_torque_limit"], label="heft")
            if not ask("TARE 1/2: the cup is EMPTY. Hands clear: the arm goes to the heft pose and wiggles (~10 s)."):
                return
            current, session["tares"]["empty"] = heft(bus, current, heft_poses, estimator, "empty cup")
            if ask(f"TARE 2/2: put the {S['known_ball_g']} g BALL gently in the cup (the arm holds still), hands "
                   "clear, Enter to wiggle. (Ctrl+C here skips it: the throw then uses the empty-cup tare.)"):
                current, session["tares"]["ball"] = heft(bus, current, heft_poses, estimator, "known ball")
                ask("Take the ball OUT of the cup (the arm holds still), hands clear, Enter.")
            current = move(bus, current, start)
            empty_g = session["tares"]["empty"]["paired_g"]
            ball_tare = session["tares"].get("ball")
            offset_g = (ball_tare["paired_g"] - S["known_ball_g"]) if ball_tare else empty_g
            print(f"  Tares: empty {empty_g:.1f} g; mass offset {offset_g:.1f} g "
                  f"({'ball' if ball_tare else 'EMPTY CUP: expect ~+9 g bias'})")

            # (b) C920 reference.
            if not ask("C920 REFERENCE: pickup zone EMPTY, hands and ruler out of view, arm stays at v7_start."):
                return
            ref = grab(c920_cap, config.MULTI_OBJ_C920["reference_frames"])
            locator.set_reference(ref)
            cv2.imwrite(str(folder / "c920_reference.jpg"), ref[0])
            check = locator.locate(grab(c920_cap)[0])
            if check["found"]:
                print(f"  WARNING: a blob on the empty zone at ({check['x_cm']:.1f}, {check['y_cm']:+.1f}) cm: "
                      "something moved; restart the session.")
                return

            trial_idx = 1
            while trial_idx <= S["trials"]:
                tag = f"trial{trial_idx:02d}"
                print(f"\n==================== TRIAL {trial_idx}/{S['trials']} ====================")
                label = input("Object label (blank to stop): ").strip()
                if not label:
                    break
                shape = input("  Shape class [sphere / box / cylinder / capsule; blank = unknown]: ").strip().lower()
                if shape not in ("", "sphere", "box", "cylinder", "capsule"):
                    print("  Unknown shape class: treated as unknown.")
                    shape = ""
                shape = shape or None
                if not ask("Place the object in the pickup zone (10-25 cm, +-35 deg) and the red bowl (30-37 cm). "
                           "Hands & ruler OUT of view. Enter to start."):
                    break
                frame = read_c920_frame(c920_cap)
                if frame is None:
                    print("  The C920 gave no frame. Nothing has moved. Retry the trial.")
                    continue
                cv2.imwrite(str(folder / f"{tag}_v7start_c920.jpg"), frame)
                fix = locator.locate(frame)
                if not fix["found"]:
                    print(f"  No object found in the zone (blobs {fix['n_blobs']}). Reposition and retry.")
                    continue
                print(f"  Object (C920 bg-diff): ({fix['x_cm']:.1f}, {fix['y_cm']:+.1f}) cm, diam {fix['diam_cm']:.1f} cm")
                c920_est.seed(fix)
                c920_seed = {"ball_cm": (fix["x_cm"], fix["y_cm"]), "ball_vis": c920_est.p_seen}
                bx, by, bp = bowl_est(frame, order="bgr")
                bowl_aim = aim(bx, by)
                try:
                    ball_target = int(policy_target_cm(bowl_aim["line_cm"])) if bp >= 0.5 else None
                except ValueError:
                    ball_target = None
                print(f"  Bowl (head_v4): ({bx:.1f}, {by:+.1f}) cm p={bp:.2f} -> "
                      + ("REFUSED" if ball_target is None else f"pan {bowl_aim['pan_count']}, ball target {ball_target}"))
                if ball_target is None:
                    print("  Bowl not in the throw band (30-37 cm). Reposition and retry.")
                    continue
                placed = bowl_places((bx, by))
                if screen_bowl([(start, {**start, PAN: bowl_aim["pan_count"]}, "pan to bowl", placed)]):
                    print("  Pan route to the bowl failed the screen. Reposition and retry.")
                    continue

                set_torque_limit(bus, S6["pickup_torque_limit"], label="pickup")
                attempts = []
                c920_worker.start()
                try:
                    ok_det, att = run_attempt(bus, wrist_cap, map1, map2, c920_worker, policy, cup_kin, const, folder,
                                              f"{tag}_a1", rule, c920_seed)
                    attempts.append(att)
                    print(f"  Pickup attempt 1: handoff={ok_det} (by {att['trigger']}), steps={att['steps']}")
                    if not ok_det and att["stop"] is None:
                        wps, r_probs = plan_retreat_to_p2(read_pose(bus), start, pickup_model)
                        if not r_probs:
                            execute_level_handoff(bus, wps)
                            seed2 = None
                            for _ in range(10):                  # a fresh fix at v7_start (the arm is out of view)
                                f2 = locator.locate(read_fresh(c920_cap, flush=3))
                                if f2["found"]:
                                    c920_est.seed(f2)
                                    seed2 = {"ball_cm": (f2["x_cm"], f2["y_cm"]), "ball_vis": c920_est.p_seen}
                                    break
                            ok_det, att = run_attempt(bus, wrist_cap, map1, map2, c920_worker, policy, cup_kin, const,
                                                      folder, f"{tag}_a2", rule, seed2)
                            attempts.append(att)
                            print(f"  Pickup attempt 2: handoff={ok_det} (by {att['trigger']}), steps={att['steps']}")
                        else:
                            print("  Retry retreat screen failed; no retry:", r_probs[:2])
                finally:
                    c920_worker.stop()

                end_p = open_jaw_gently(bus, read_pose(bus))
                handoff_wps, handoff_tilt, handoff_probs = plan_level_handoff(end_p, start, pickup_model)
                if handoff_probs:
                    print("  Level handoff failed the screen; stopping safely:", handoff_probs[:3])
                    break
                execute_level_handoff(bus, handoff_wps)
                current = dict(start)

                # Heft.
                set_torque_limit(bus, S["heft_torque_limit"], label="heft")
                current, weigh = heft(bus, current, heft_poses, estimator, label)
                current = move(bus, current, start)
                mass_occ_g = weigh["paired_g"] - empty_g
                mass_g = weigh["paired_g"] - offset_g
                occupied = mass_occ_g >= S["empty_threshold_g"]
                print(f"  Mass: {mass_g:.1f} g (throw) | vs empty cup {mass_occ_g:+.1f} g -> "
                      + ("OCCUPIED" if occupied else "EMPTY: no throw"))

                # Throw solve + throw.
                extents, ext_src = object_extents_m(attempts[-1], fix["diam_cm"])
                solve = None
                throw_log = None
                if occupied:
                    solve = solver.solve(mass_g / 1000, extents, ball_target, shape)
                    print(f"  Size {np.round(extents * 1000, 1).tolist()} mm ({ext_src}); solve: "
                          + (f"target {solve['target_cm']} cm (ball {ball_target}), predicted mismatch "
                             f"{solve['mismatch_cm']:+.1f} cm ({solve['shape']}), spread {solve['shape_spread_cm']:.1f} cm"
                             if solve["target_cm"] is not None else f"REFUSED: {solve['why']}"))
                do_throw = occupied and solve is not None and solve["target_cm"] is not None
                if do_throw:
                    target_plan = throw_plan["targets"][str(solve["target_cm"])]
                    t_probs = screen_throw(v7_start(), bowl_aim["pan_count"], target_plan["goals"], placed)
                    if t_probs:
                        print("  Throw trajectory screen failed:", t_probs[:3])
                        do_throw = False
                if do_throw and ask("Throw now? (hands clear)"):
                    set_torque_limit(bus, S6["throw_torque_limit"], label="throw full torque")
                    pan = bowl_aim["pan_count"]
                    slow_motor(bus, PAN, read_pose(bus)[PAN], pan, PAN_COUNTS_PER_S)
                    time.sleep(config.THROW_RL_REAL_SETTLE_S)
                    v_before = bus.read(2, VOLTAGE, 1)[0]
                    throw_log = run_throw(bus, PinnedController(throw_env, throw_policy),
                                          BowlStepCheck(throw_env, (bx, by), pan), ruler_x(solve["target_cm"]),
                                          target_plan["policy_steps"])
                    throw_log["voltage"] = [v_before, bus.read(2, VOLTAGE, 1)[0]]
                    if throw_log["stop"]:
                        print(f"  THROW SAFETY STOP at step {throw_log['stop']['k']}: {throw_log['stop']['reason']}")
                    now_t = read_pose(bus)
                    back = {**now_t, **{m: start[m] for m in (2, 3, 4)}, PAN: pan}
                    ret_probs = screen_bowl([(now_t, back, "return to start", placed),
                                             ({**start, PAN: pan}, start, "pan straight", placed)])
                    if ret_probs:
                        print("  Return path failed the screen:", ret_probs[:3])
                        break
                    go(bus, now_t, back)
                    slow_motor(bus, PAN, pan, start[PAN], PAN_COUNTS_PER_S)
                    current = dict(start)
                elif occupied:
                    ask("No throw: take the object out of the cup by hand (the arm holds still), Enter when done.")

                outcomes = ask_stage_outcomes(trial_idx)
                if outcomes is None:
                    break
                record = {"trial": trial_idx, "label": label, "shape": shape, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "c920_fix": fix, "bowl_v4_cm": [bx, by], "bowl_v4_p": bp, "ball_target_cm": ball_target,
                          "attempts": attempts, "handoff_max_tilt_deg": handoff_tilt,
                          "heft": weigh, "mass_g": mass_g, "mass_vs_empty_g": mass_occ_g, "occupied": occupied,
                          "extents_m": extents.tolist(), "extents_source": ext_src, "solve": solve,
                          "throw_log": throw_log, "outcomes": outcomes}
                with open(folder / f"{tag}.json", "x") as f:
                    json.dump(record, f, indent=1, default=str)
                session["trials"].append({"trial": trial_idx, "label": label, "outcomes": outcomes,
                                          "mass_g": mass_g, "target": solve and solve.get("target_cm")})
                n = len(session["trials"])
                print(f"  Tally {n}: pickup {sum(r['outcomes']['pickup'] for r in session['trials'])}/{n} | "
                      f"END-TO-END {sum(r['outcomes']['end_to_end'] for r in session['trials'])}/{n}")
                trial_idx += 1
                if throw_log and throw_log["stop"]:
                    print("  Stopping the session after a throw safety stop.")
                    break

            now_end = read_pose(bus)
            if not screen_route([now_end, start], "transit"):
                if ask("All done/stopped. Slow move back to v7_start -> held pose (hands clear)?"):
                    current = move(bus, now_end, start)
                    unrolled = {**start, ROLL: held[ROLL], GRIPPER: held[GRIPPER]}
                    if not screen_route([start, unrolled, held], "transit"):
                        current = move(bus, start, unrolled)
                        current = move(bus, current, held)
        finally:
            c920_worker.stop()
            for cap in (c920_cap, wrist_cap):
                try:
                    cap.release()
                except Exception as err:
                    print("camera release failed:", err)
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
            try:
                with open(folder / "session.json", "x") as f:
                    json.dump(session, f, indent=1, default=str)
            except Exception as err:
                print("session log failed:", err)
            print("Torque OFF, all original servo settings restored.", flush=True)
            print("Saved logs in:", folder)


if __name__ == "__main__":
    main()
