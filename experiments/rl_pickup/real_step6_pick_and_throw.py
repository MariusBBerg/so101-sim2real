"""Step 6: autonomous pick-and-throw with the PPO GRU pickup policy on the real SO-101 arm. YOU run this.

Same 10-trial protocol, hardware and stage outcomes as 5c-A / 5c-B (experiments/pickup/real_5cb_pick_and_throw.py,
whose screened helpers are imported unchanged), with the pickup brain swapped for Step 6's actor:

  1. Arm at v7_start (pan straight, jaw open 3200): you place the loose ball (10-25 cm x +-35 deg) and the red bowl.
  2. Frozen head_v4.pt finds the bowl on one 16:9 C920 frame -> aim + throw screen. The same frame seeds the actor's
     C920 input (frozen c920.pt): the arm does not occlude the table at v7_start.
  3. Register 48 (TORQUE_LIMIT) -> 500, verified by readback. The pickup starts at v7_start.
  4. 30 Hz closed loop: undistorted wrist frame -> 160x120 RGB -> frozen wrist.pt (rel_cup, p) + async C920 (c920.pt,
     a new output every c920_every steps, the sim's cadence) + encoders / speeds / goal -> sim/pickup_rl.ActorInputs
     (the 42 inputs, the same code as the sim gates) -> sim/pickup_rl.ActorNP (policies/rl_pickup/ppo_run2.npz) ->
     6 goal deltas, clipped to [-1, 1]. Every commanded goal: clipped to the calibrated range, gripper floor 2180,
     screened with sim/pickup_safety.screen_pose(..., "pickup"); a refused goal is held (a gripper-only move tried).
     Handoff (LAB_NOTES Step 6, seated-ball rule, OR trigger): the learned trigger (done probability >= done_thresh
     for done_steps steps in a row with the jaw goal >= 2900) OR the seated-ball rule (sim/pickup_rl.SeatedRule: the
     encoders say the cup is upright, its seat >= 6 cm up, the jaw goal >= 2900, and wrist.pt saw the ball at the seat,
     p >= 0.8 and < 3 cm, on >= 5 of the last 10 frames), whichever fires first.
     At most 1 automatic retry: screened retreat back to v7_start, fresh C920 frame, GRU state reset.
  5. Level-cup screened handoff -> v7_start; register 48 restored to 1000 (verified) BEFORE the frozen v7a throw.
  6. Per-stage outcomes (pickup / handoff / throw / end-to-end) typed by you; every attempt's trace saved at once.
  After the 10 trials: up to nudge_trials descriptive NUDGE trials, the same flow; you poke the resting ball 3-5 cm
  sideways with a long ruler while the cup descends towards it (hands never under the arm).

Hardware safety (CLAUDE.md): check_ready before torque on; every route screened before torque on; Enter before torque
on; SHA256 of every frozen model / plan checked at start; HOLD THE ARM prompt (Ctrl-C proof) before torque off; every
servo register restored independently in finally; logs opened with "x" (never overwritten).

Run in your own terminal:  .venv/bin/python -m experiments.rl_pickup.real_step6_pick_and_throw
"""

import json
import math
import time

import cv2
import numpy as np
import serial

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.pickup.perception_data import build_const
from experiments.pickup.real_5ca_cam_check import detect_cameras, open_dual_cameras, preview_framing, read_fresh
from experiments.pickup.real_5ca_pick_and_throw import (
    GRIPPER, PAN, PAN_COUNTS_PER_S, RATE, AsyncC920Worker, ask_stage_outcomes, execute_level_handoff,
    plan_level_handoff, plan_retreat_to_p2, read_all_motors, set_torque_limit, sha256,
)
from experiments.pickup.real_5cb_pick_and_throw import CupHeight, DoneTrigger, screen_goal, wrist_small
from experiments.pickup.real_session1 import move, screen_route, slow_gripper
from experiments.throw.bowl_plan import POLICY as THROW_POLICY
from experiments.throw.bowl_plan import BowlStepCheck, PinnedController, make_env as make_throw_env
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_real_plan import ruler_x
from experiments.throw.rl_throw_real import OPEN, ROLL, check_goals_pose, run_throw
from experiments.throw.vision_throw import bowl_places, screen as screen_bowl, screen_throw
from sim.arm import COUNTS_TO_RAD
from sim.pickup_e2e import c920_input
from sim.pickup_model import build_pickup_model
from sim.pickup_rl import ActorInputs, ActorNP, SeatedRule
from sim.pickup_vision import C920PickupEstimator, WristBallEstimator
from sim.throw_bowl import aim, policy_target_cm
from sim.throw_env import v7_start
from sim.throw_model import counts_to_angles
from sim.vision_model import Estimator as BowlEstimator
from so101.cameras import load_undistortion
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN, VOLTAGE, ServoBus, word
from so101.session import ask, check_ready

S = config.PICKUP_STEP6_REAL
TORQUE_LIMIT_REG = 48


def verify_frozen_models():
    checks = [
        (S["actor"], S["actor_sha256"], S["actor"].name),
        (S["wrist_ckpt"], S["wrist_sha256"], S["wrist_ckpt"].name),
        (S["c920_ckpt"], S["c920_sha256"], "c920.pt"),
        (S["throw_head"], S["throw_head_sha256"], "head_v4.pt"),
        (S["throw_plan"], S["throw_plan_sha256"], "throw plan.json"),
    ]
    for path, expected, label in checks:
        if not path.exists():
            raise SystemExit(f"Missing frozen {label}: {path}")
        got = sha256(path)
        if got != expected:
            raise SystemExit(f"SHA256 mismatch for {label} ({path}): got {got}, expected {expected}")


class Step6Policy:
    """The real-arm pickup brain: wrist frame (160x120 RGB) -> wrist.pt; + C920 input + encoders -> ActorInputs ->
    the GRU. Exactly the sim gates' pixel path (experiments/rl_pickup/gate1.run, source "pixels")."""

    def __init__(self, actor, wrist_est, inputs):
        self.actor, self.wrist_est, self.inputs = actor, wrist_est, inputs

    def reset(self):
        self.actor.reset()

    def step(self, wrist_rgb_small, c920_in, enc, qvel, goal):
        rel, p = self.wrist_est(wrist_rgb_small, order="rgb")
        obs = self.inputs(rel, p, c920_in, enc, qvel, goal)
        action, done_p = self.actor.step(obs)
        return action, done_p, {"wrist_rel_mm": np.asarray(rel) * 1000, "wrist_p": float(p)}


def run_actor_attempt(bus, wrist_cap, map1, map2, c920_worker, policy, cup_kin, const, folder, tag, rule,
                      c920_seed=None):
    """30 Hz closed-loop pickup from the current pose. rule: a sim/pickup_rl.SeatedRule. Returns (handoff triggered,
    attempt_log); attempt_log["trigger"] says which trigger fired first ("learned" / "rule")."""
    pos0, _, _ = read_all_motors(bus)
    goal = np.asarray(pos0, float)
    policy.reset()
    rule.reset()
    trigger = DoneTrigger(S["done_thresh"], S["done_steps"])
    fired_by = None
    _, last_seq = c920_worker.poll(-1)
    c920_out, age = (c920_seed, 0) if (c920_seed is not None and c920_seed.get("ball_vis", 0.0) >= 0.5) else (None, 0)
    if c920_out is None:                       # retry: wait for a fresh unoccluded frame at v7_start
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < 1.5:
            cand, last_seq = c920_worker.poll(last_seq)
            if cand is not None:
                c920_out, age = cand, 0
                if cand["ball_vis"] >= 0.5:
                    break
            else:
                time.sleep(0.02)
    if c920_out is not None:
        print(f"    C920 start ball=({c920_out['ball_cm'][0]:.1f}, {c920_out['ball_cm'][1]:+.1f}) cm "
              f"p={c920_out['ball_vis']:.2f}")

    dt = 1.0 / RATE
    steps_log, snaps = [], 0
    succeeded, stop_reason = False, None
    t_start = time.monotonic()
    for k in range(S["max_pickup_steps"]):
        step_t0 = time.monotonic()
        pos, spd, _ = read_all_motors(bus)
        enc = counts_to_angles({m + 1: float(pos[m]) for m in range(6)}, calibrated=True)
        qvel = spd * COUNTS_TO_RAD             # every joint's mapping is +COUNTS_TO_RAD per count (checked)
        ok, fw = wrist_cap.read()
        und = cv2.remap(fw, map1, map2, cv2.INTER_LINEAR) if ok else None
        if k > 0:
            fresh = None
            if age + 1 >= S["c920_every"]:
                fresh, last_seq = c920_worker.poll(last_seq)
            if fresh is not None:
                c920_out, age = fresh, 0
            else:
                age += 1
        t_net = time.perf_counter()
        action, done_p, info = policy.step(wrist_small(und), c920_input(c920_out, age), enc, qvel, goal)
        net_ms = (time.perf_counter() - t_net) * 1000
        if not np.all(np.isfinite(action)) or not math.isfinite(done_p):
            stop_reason = "non-finite actor output"
            print(f"  STOP: {stop_reason} at k={k} (goal held)")
            break
        action = np.clip(action, -1.0, 1.0)
        goal, prop_dict, refused = screen_goal(goal, action, const)
        # Handoff triggers BEFORE the new goal is written: on a handoff the arm is frozen where it is, not sent on
        # (the first rule version wrote a dumping goal and then stopped: T02 / T06 of 20261123_182017 poured out).
        learned = trigger.update(done_p, goal[5])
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
        if und is not None:
            if k in (0, 60, 120, S["max_pickup_steps"] - 1):
                cv2.imwrite(str(folder / f"{tag}_wrist_k{k:03d}.jpg"), und)
            elif cup_z > 0.08 and k % 5 == 0 and snaps < 12:
                cv2.imwrite(str(folder / f"{tag}_wrist_lift_k{k:03d}.jpg"), und)
                snaps += 1
        steps_log.append({
            "k": k, "t": round(time.monotonic() - t_start, 3), "pos": np.round(pos, 1).tolist(),
            "goal": [prop_dict[m] for m in MOTORS], "action": np.round(action, 3).tolist(), "refused": refused,
            "done_p": round(done_p, 3), "done_run": trigger.run, "rule_hits": int(sum(rule.hist)), "frozen": bool(done),
            "c920_age": age,
            "c920_ball_cm": None if c920_out is None else [round(v, 1) for v in c920_out["ball_cm"]],
            "c920_p": None if c920_out is None else round(float(c920_out["ball_vis"]), 3),
            "wrist_rel_mm": np.round(info["wrist_rel_mm"], 1).tolist(), "wrist_p": round(info["wrist_p"], 3),
            "cup_z_cm": round(cup_z * 100, 1), "wrist_ok": bool(ok), "net_ms": round(net_ms, 2),
        })
        if done:
            succeeded = True
            if und is not None:
                cv2.imwrite(str(folder / f"{tag}_wrist_done.jpg"), und)
            time.sleep(0.25)               # let arm/ball momentum damp at the frozen pose before handoff
            break
        rem = dt - (time.monotonic() - step_t0)
        if rem > 0:
            time.sleep(rem)

    attempt_log = {"tag": tag, "done_triggered": succeeded, "trigger": fired_by, "stop": stop_reason,
                   "steps": len(steps_log),
                   "end_pose": read_pose(bus), "trace": steps_log}
    with open(folder / f"{tag}.json", "x") as f:
        json.dump(attempt_log, f, indent=1, default=str)
    return succeeded, attempt_log


def read_c920_frame(cap, tries=40, wait_s=0.05):
    """The latest C920 frame, retrying for up to tries * wait_s seconds (session 20261123_195021: one empty read
    crashed the runner at imwrite). None if the camera gives nothing; the caller then skips the trial (nothing has
    moved yet)."""
    for _ in range(tries):
        frame = read_fresh(cap, flush=3)
        if frame is not None and frame.size:
            return frame
        time.sleep(wait_s)
    return None


def open_jaw_gently(bus, pose):
    """Before the level-cup handoff: if the jaw is still more than 50 counts from open (e.g. after a learned-trigger
    handoff with the jaw pinching), open it slowly where the cup is (session 20261123_182017 T04: the handoff opened it
    in one step from 2495 and the ball popped out). Returns the pose after."""
    if pose[GRIPPER] < OPEN - 50:
        slow_gripper(bus, pose[GRIPPER], OPEN)
        return {**pose, GRIPPER: OPEN}
    return pose


def main():
    print("=== Step 6: Autonomous Pick-and-Throw with the PPO GRU (10 trials + 5 nudge trials) ===")
    verify_frozen_models()
    print("All frozen model & plan SHA256 hashes verified.")
    folder = S["dir"] / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Logging to {folder}")

    c920_idx, wrist_idx = detect_cameras()
    if c920_idx is None:
        return
    map1, map2, _ = load_undistortion(S["wrist_calib"])

    print("Loading the actor, wrist.pt, c920.pt, head_v4.pt and the throw policy ...")
    const = build_const()
    pickup_model = build_pickup_model()
    cup_kin = CupHeight(pickup_model)
    policy = Step6Policy(ActorNP(str(S["actor"])), WristBallEstimator(S["wrist_ckpt"], device="cpu"),
                         ActorInputs(pickup_model, const["rest"]))
    rule = SeatedRule(pickup_model, const["rest"])          # the seated-ball rule, thresholds as pre-registered
    c920_est = C920PickupEstimator(S["c920_ckpt"])
    bowl_est = BowlEstimator(S["throw_head"])
    throw_plan = json.loads(S["throw_plan"].read_text())
    throw_env = make_throw_env()
    throw_policy = NumpyPolicy(THROW_POLICY)
    start = {**v7_start(), GRIPPER: OPEN}

    c920_cap, wrist_cap = open_dual_cameras(c920_idx, wrist_idx)
    c920_worker = AsyncC920Worker(c920_cap, c920_est)
    trials = []

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        original_limit = {m: bus.read(m, TORQUE_LIMIT_REG, 2) for m in MOTORS}
        print("Original torque limits:", {m: int.from_bytes(v, "little") for m, v in original_limit.items()})

        while True:
            if not ask(f"Open the gripper by hand ({config.THROW_RL_GRIPPER_MIN}-{OPEN}) and hold the arm HIGH, "
                       "table clear."):
                c920_cap.release()
                wrist_cap.release()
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
            if not ask("Keep holding. Torque switches ON next (at P=32, torque limit=500)."):
                return
            now = read_pose(bus)
            drift = max(abs(now[m] - held[m]) for m in MOTORS)
            if drift > 30:
                print(f"Arm drifted {drift} counts since screen. Refused.")
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((config.THROW_RL_REAL_P_GAIN,)) for m in MOTORS})
            for m in MOTORS:
                if bus.read(m, P_GAIN, 1)[0] != config.THROW_RL_REAL_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            set_torque_limit(bus, S["pickup_torque_limit"], label="pickup init")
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

            trial_idx = 1
            n_total = S["trials"] + S["nudge_trials"]
            while trial_idx <= n_total:
                nudge_trial = trial_idx > S["trials"]
                tag = f"trial{trial_idx:02d}" + ("_nudge" if nudge_trial else "")
                print(f"\n==================== TRIAL {trial_idx}/{n_total}"
                      f"{' (NUDGE, descriptive)' if nudge_trial else ''} ====================")
                if nudge_trial and trial_idx == S["trials"] + 1:
                    print("  NUDGE TRIALS: when the cup is ~5 cm above the ball and coming down, push the resting ball "
                          "3-5 cm SIDEWAYS with the end of a long ruler. Stand to the side; never put a hand under or "
                          "next to the arm. Pull the ruler back out of the camera view right after the push.")
                    if not ask("Do the nudge trials (descriptive)?"):
                        break
                if not ask("Place loose ball (10-25 cm, +-35 deg) and red bowl (30-37 cm). "
                           "Hands & ruler OUT of frame. Enter to start autonomous trial."):
                    break
                c920_frame = read_c920_frame(c920_cap)
                if c920_frame is None:
                    print("  The C920 gave no frame for ~2 s (USB / camera hiccup). Nothing has moved. Check the camera "
                          "cable, then press Enter to retry this trial (Ctrl+C to stop).")
                    continue
                cv2.imwrite(str(folder / f"{tag}_v7start_c920.jpg"), c920_frame)
                bx, by, bp = bowl_est(c920_frame, order="bgr")
                c920_seed = c920_est(c920_frame, order="bgr")
                print(f"  Ball (c920 @ v7_start): ({c920_seed['ball_cm'][0]:.1f}, {c920_seed['ball_cm'][1]:+.1f}) cm "
                      f"p={c920_seed['ball_vis']:.2f}")
                bowl_aim = aim(bx, by)
                bowl_refused = bp < 0.5
                throw_target = None
                if not bowl_refused:
                    try:
                        throw_target = int(policy_target_cm(bowl_aim["line_cm"], table=S.get("throw_aim_table")))
                    except ValueError:
                        bowl_refused = True
                print(f"  Bowl (head_v4): ({bx:.1f}, {by:+.1f}) cm p={bp:.2f} -> "
                      + ("REFUSED" if bowl_refused else f"pan {bowl_aim['pan_count']}, target {throw_target} cm"))
                if bowl_refused:
                    print("  Bowl not in throw band (30-37 cm). Reposition bowl and press Enter, or Ctrl+C.")
                    continue
                bowl = (bx, by)
                placed = bowl_places(bowl)
                target_plan = throw_plan["targets"][str(throw_target)]
                t_probs = screen_bowl([(start, {**start, PAN: bowl_aim["pan_count"]}, "pan to bowl", placed)])
                t_probs += screen_throw(v7_start(), bowl_aim["pan_count"], target_plan["goals"], placed)
                if t_probs:
                    print("  Throw trajectory screen failed:\n" + "\n".join(t_probs[:5]))
                    continue

                set_torque_limit(bus, S["pickup_torque_limit"], label="pickup")
                attempts = []
                c920_worker.start()
                try:
                    ok_det, att1 = run_actor_attempt(bus, wrist_cap, map1, map2, c920_worker, policy, cup_kin, const,
                                                     folder, f"{tag}_a1", rule, c920_seed=c920_seed)
                    attempts.append(att1)
                    print(f"  Pickup attempt 1: handoff={ok_det} (by {att1['trigger']}), steps={att1['steps']}")
                    if not ok_det and att1["stop"] is None and S["allow_retry"]:
                        print("  Attempt 1 did not trigger done -> screened retreat to v7_start for 1 retry ...")
                        wps, r_probs = plan_retreat_to_p2(read_pose(bus), start, pickup_model)
                        if not r_probs:
                            execute_level_handoff(bus, wps)
                            ok_det, att2 = run_actor_attempt(bus, wrist_cap, map1, map2, c920_worker, policy, cup_kin,
                                                             const, folder, f"{tag}_a2", rule)
                            attempts.append(att2)
                            print(f"  Pickup attempt 2: handoff={ok_det} (by {att2['trigger']}), steps={att2['steps']}")
                        else:
                            print("  Retry retreat screen failed; skipping retry:", r_probs[:2])
                finally:
                    c920_worker.stop()

                end_p = open_jaw_gently(bus, read_pose(bus))
                handoff_wps, handoff_max_tilt, handoff_probs = plan_level_handoff(end_p, start, pickup_model)
                if handoff_probs:
                    print("  WARNING: direct level handoff failed screen:", handoff_probs[:3])
                    fb_open = {**end_p, GRIPPER: OPEN}
                    p2 = dict(config.PICKUP_5CA_REAL["p2"])
                    fb_probs = screen_route([fb_open, p2], "pickup") + screen_route([p2, start], "transit")
                    if fb_probs:
                        print("  Fallback via P2 -> v7_start also failed screen; stopping safely:", fb_probs[:3])
                        break
                    if not ask("Hands clear: open jaw & move slowly via P2 -> v7_start instead?"):
                        break
                    if end_p[GRIPPER] < OPEN - 15:
                        slow_gripper(bus, end_p[GRIPPER], OPEN)
                    current = move(bus, fb_open, p2)
                    current = move(bus, current, start)
                else:
                    print(f"  Level handoff to v7_start ({len(handoff_wps)} steps, max sim tilt "
                          f"{handoff_max_tilt:.1f} deg) ...")
                    execute_level_handoff(bus, handoff_wps)
                    current = dict(start)
                fw_h = read_fresh(wrist_cap, flush=2)
                if fw_h is not None:
                    cv2.imwrite(str(folder / f"{tag}_handoff_wrist.jpg"), cv2.remap(fw_h, map1, map2, cv2.INTER_LINEAR))

                # CRITICAL: full torque limit (verified) before the v7a throw.
                set_torque_limit(bus, S["throw_torque_limit"], label="throw full torque")
                print(f"  Register 48 TORQUE_LIMIT restored to {S['throw_torque_limit']} (verified) for v7a throw.")
                throw_log = None
                do_throw = ok_det
                if not do_throw:
                    ans = input("  >>> The actor did not trigger done. Still run throw? [y/N]: ").strip().lower()
                    do_throw = ans.startswith("y")
                if do_throw:
                    pan = bowl_aim["pan_count"]
                    slow_motor(bus, PAN, read_pose(bus)[PAN], pan, PAN_COUNTS_PER_S)
                    time.sleep(config.THROW_RL_REAL_SETTLE_S)
                    v_before = bus.read(2, VOLTAGE, 1)[0]
                    throw_log = run_throw(bus, PinnedController(throw_env, throw_policy),
                                          BowlStepCheck(throw_env, bowl, pan), ruler_x(throw_target),
                                          target_plan["policy_steps"])
                    throw_log["voltage"] = [v_before, bus.read(2, VOLTAGE, 1)[0]]
                    if throw_log["stop"]:
                        print(f"  THROW SAFETY STOP at step {throw_log['stop']['k']}: {throw_log['stop']['reason']}")
                    now_t = read_pose(bus)
                    back = {**now_t, **{m: start[m] for m in (2, 3, 4)}, PAN: pan}
                    ret_probs = screen_bowl([(now_t, back, "return to start", placed),
                                             ({**start, PAN: pan}, start, "pan straight", placed)])
                    if ret_probs:
                        print("  Return path failed screen:", ret_probs[:3])
                        break
                    go(bus, now_t, back)
                    slow_motor(bus, PAN, pan, start[PAN], PAN_COUNTS_PER_S)
                    current = dict(start)

                outcomes = ask_stage_outcomes(trial_idx)
                if outcomes is None:
                    break
                nudged = None
                if nudge_trial:
                    nudged = input("  >>> Did you push the ball 3-5 cm sideways before the scoop? [y/N]: ").strip() \
                        .lower().startswith("y")
                record = {"trial": trial_idx, "nudge_trial": nudge_trial, "nudged": nudged,
                          "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "bowl_v4_cm": [bx, by], "bowl_v4_p": bp, "throw_target_cm": throw_target,
                          "c920_seed": c920_seed, "attempts": attempts, "handoff_max_tilt_deg": handoff_max_tilt,
                          "throw_log": throw_log, "outcomes": outcomes,
                          "settings": {k: str(v) if hasattr(v, "exists") else v for k, v in S.items()}}
                with open(folder / f"{tag}.json", "x") as f:
                    json.dump(record, f, indent=1, default=str)
                trials.append(record)
                trial_idx += 1
                main_trials = [r for r in trials if not r["nudge_trial"]]
                n = len(main_trials)
                if n:
                    print(f"  Tally (main {n}/{S['trials']}): pickup {sum(r['outcomes']['pickup'] for r in main_trials)}/{n}"
                          f" | handoff {sum(r['outcomes']['handoff'] for r in main_trials)}/{n} | "
                          f"throw {sum(r['outcomes']['throw'] for r in main_trials)}/{n} | "
                          f"END-TO-END {sum(r['outcomes']['end_to_end'] for r in main_trials)}/{n}")
                nudges = [r for r in trials if r["nudge_trial"]]
                if nudges:
                    print(f"  Nudge trials: pickup {sum(r['outcomes']['pickup'] for r in nudges)}/{len(nudges)} "
                          f"(nudged {sum(bool(r['nudged']) for r in nudges)})")
                if throw_log and throw_log["stop"]:
                    print("  Stopping session after throw safety stop.")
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
            print("Torque OFF, all original servo settings restored.", flush=True)
            print("Saved logs in:", folder)


if __name__ == "__main__":
    main()
