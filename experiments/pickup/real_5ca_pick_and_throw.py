"""Step 5c-A.4: autonomous pick-and-throw on the real SO-101 arm (10 pre-registered trials). YOU run this.

Pipeline per trial (100% sim-trained, zero real demos):
  1. Arm at v7_start (pan straight, jaw open 3200): you place loose ball (10-25 cm x +-35 deg) & red bowl (30-37 cm).
  2. Frozen head_v4.pt finds bowl_xy on one 16:9 C920 frame -> Step 4a aim + throw safety screen (+-3 cm margin).
  3. Switch register 48 (TORQUE_LIMIT) to PICKUP_TORQUE_LIMIT (500), verified by readback. Slow screened move to P2.
  4. 30 Hz closed-loop pickup: async C920 (c920.pt on MPS) + 30 Hz undistorted wrist (wrist.pt on CPU, ~1.2 ms) ->
     PickupPerceptionFusion (cup-frame sag cancellation + online table-z sag tracker) -> PickupExpert + run8_final.pkl.
     Every single commanded goal is screened by sim/pickup_safety.screen_pose(..., 'pickup') and gripper floor >= 2180.
     Optional single retry from P2 if the first pickup missed and the ball is still visible on the table.
  5. Level-cup screened handoff from pickup end pose -> v7_start (jaw open 3200, cup tilt kept level along the ramp).
  6. CRITICAL: Restore register 48 (TORQUE_LIMIT) to full 1000 (original_limit) at v7_start, verified by readback!
  7. Screened pan to bowl + 1 s settle + frozen v7a seed 2 throw into the bowl + slow screened return to v7_start.
  8. Logs pickup / handoff / throw / end-to-end outcomes & full step telemetry to data/pickup_5ca_real/<timestamp>/.

Hardware safety (CLAUDE.md):
  - check_ready(bus) before torque on; every pose & route screened before motion; Enter before torque on;
    HOLD THE ARM prompt (Ctrl-C proof) before torque off; every servo register restored independently in finally.

Run in your own terminal:  .venv/bin/python -m experiments.pickup.real_5ca_pick_and_throw
"""

import hashlib
import json
import math
import threading
import time

import cv2
import mujoco
import numpy as np
import serial

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.pickup.perception_data import build_const
from experiments.pickup.real_5ca_cam_check import detect_cameras, open_dual_cameras, preview_framing, read_fresh
from experiments.pickup.real_session1 import move, screen_route, slow_gripper
from experiments.throw.bowl_plan import POLICY as THROW_POLICY
from experiments.throw.bowl_plan import BowlStepCheck, PinnedController, make_env as make_throw_env
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_real_plan import ruler_x
from experiments.throw.rl_throw_real import OPEN, ROLL, check_goals_pose, read_motor, run_throw
from experiments.throw.vision_throw import bowl_places, screen as screen_bowl, screen_throw
from sim.arm import COUNTS_TO_RAD
from sim.pickup_env_mjx import SUCCESS_GRIPPER_MIN, SUCCESS_HEIGHT_M, SUCCESS_STEPS, SUCCESS_TILT_DEG
from sim.pickup_expert import PickupExpert
from sim.pickup_model import build_pickup_model
from sim.pickup_safety import count_ranges, screen_path, screen_pose
from sim.pickup_vision import C920PickupEstimator, PickupPerceptionFusion, WristBallEstimator
from sim.throw_bowl import aim, policy_target_cm
from sim.throw_cup import CUP_BODY
from sim.throw_env import v7_start
from sim.throw_model import counts_to_angles
from sim.vision_model import Estimator as BowlEstimator
from so101.cameras import load_undistortion
from so101.servo_bus import (
    ACCELERATION, BAUDRATE, GOAL_POSITION, GOAL_SPEED, MOTORS, P_GAIN, VOLTAGE, ServoBus, word,
)
from so101.session import ask, check_ready

S = config.PICKUP_5CA_REAL
PAN, GRIPPER = 1, 6
TORQUE_LIMIT_REG = 48
RATE = 30
PAN_COUNTS_PER_S = 150
HANDOFF_COUNTS_PER_S = 180


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_models():
    checks = [
        (S["wrist_ckpt"], S["wrist_sha256"], "wrist.pt"),
        (S["c920_ckpt"], S["c920_sha256"], "c920.pt"),
        (S["pickup_policy"], S["pickup_policy_sha256"], "run8_final.pkl"),
        (S["throw_head"], S["throw_head_sha256"], "head_v4.pt"),
        (S["throw_plan"], S["throw_plan_sha256"], "throw plan.json"),
    ]
    for path, expected, label in checks:
        if not path.exists():
            raise SystemExit(f"Missing frozen {label}: {path}")
        got = sha256(path)
        if got != expected:
            raise SystemExit(f"SHA256 mismatch for {label} ({path}): got {got}, expected {expected}")


def set_torque_limit(bus, limits_by_motor, label=""):
    """Write register 48 (TORQUE_LIMIT) to all 6 motors and verify readback matches."""
    if isinstance(limits_by_motor, int):
        payload = {m: word(limits_by_motor) for m in MOTORS}
        expected = {m: limits_by_motor for m in MOTORS}
    else:
        payload = {m: (v if isinstance(v, (bytes, bytearray)) else word(int(v))) for m, v in limits_by_motor.items()}
        expected = {m: int.from_bytes(v, "little") for m, v in payload.items()}
    bus.sync_write(TORQUE_LIMIT_REG, payload)
    for m in MOTORS:
        got = int.from_bytes(bus.read(m, TORQUE_LIMIT_REG, 2), "little")
        if got != expected[m]:
            raise RuntimeError(f"TORQUE_LIMIT ({label}) did not take effect on motor {m}: got {got}, expected {expected[m]}")


def cup_tilt_deg(model, data, cup_id, pose_dict):
    data.qpos[:6] = counts_to_angles(pose_dict, calibrated=True)
    mujoco.mj_kinematics(model, data)
    cr = data.xmat[cup_id].reshape(3, 3)
    return math.degrees(math.acos(float(np.clip(cr[2, 2], -1.0, 1.0))))


def plan_level_handoff(current_pose, target_v7, model, max_tilt_deg=28.0):
    """Build a slow, synchronized, screened ramp from pickup end pose -> v7_start keeping the cup level & jaw open.

    Returns (waypoints_list_of_dicts, max_tilt_seen_deg, problems_list).
    """
    data = mujoco.MjData(model)
    cup_id = model.body(CUP_BODY).id
    cur = {m: int(round(current_pose[m])) for m in MOTORS}
    tgt = {m: int(round(target_v7[m])) for m in MOTORS}
    tgt[GRIPPER] = OPEN

    # Stage 1: ensure jaw is open (3200) before lifting/transiting
    open_pose = {**cur, GRIPPER: OPEN}
    # Stage 2: synchronized 5-joint ramp (1-5 together so wrist roll unrolls smoothly while cup stays upright)
    diff = max(abs(tgt[m] - open_pose[m]) for m in range(1, 6))
    n_steps = max(1, math.ceil(diff / (HANDOFF_COUNTS_PER_S / RATE)))
    waypoints = [open_pose]
    max_tilt = cup_tilt_deg(model, data, cup_id, open_pose)
    problems = []

    p0, _ = screen_pose(open_pose, "pickup")
    if p0:
        problems.extend(f"handoff open: {p}" for p in p0)

    ranges = count_ranges()
    lo4, hi4 = ranges[4]
    prev = open_pose
    for k in range(1, n_steps + 1):
        f = k / n_steps
        wp = {m: int(round((1.0 - f) * open_pose[m] + f * tgt[m])) for m in range(1, 6)}
        wp[GRIPPER] = OPEN
        # If intermediate cup tilt exceeds threshold, nudge wrist pitch (motor 4) slightly toward level
        tilt = cup_tilt_deg(model, data, cup_id, wp)
        if tilt > max_tilt_deg and k < n_steps:
            best_w4, best_t = wp[4], tilt
            for dw in range(-200, 201, 20):
                cand = {**wp, 4: int(np.clip(wp[4] + dw, lo4, hi4))}
                t_c = cup_tilt_deg(model, data, cup_id, cand)
                if t_c < best_t and not screen_pose(cand, "pickup")[0]:
                    best_w4, best_t = cand[4], t_c
            wp[4], tilt = best_w4, best_t
        max_tilt = max(max_tilt, tilt)
        # First 30% uses pickup screen (lifting out of pickup zone), rest uses transit screen (5 cm clearance)
        phase = "pickup" if f < 0.30 else "transit"
        probs = screen_path([wp], phase, start=prev)
        if probs:
            problems.extend(f"handoff step {k}/{n_steps} ({phase}): {p}" for p in probs)
            break
        waypoints.append(wp)
        prev = wp
    return waypoints, max_tilt, problems


def plan_retreat_to_p2(current_pose, target_p2, model):
    """Build a slow, screened retreat from an arbitrary (possibly low, ~3-5 cm) pickup end pose back to P2.

    When low (fails 'transit' 5 cm clearance), first lifts the cup straight up ~8 cm via damped least squares
    (same kinematics as sim/pickup_ik.hover, holding x, y, tilt so unfolding wrist never dips into the table)
    under 'pickup' screening, then transits cleanly to P2 under 'transit' screening.
    Returns (waypoints_list_of_dicts, problems_list).
    """
    cur = {m: int(round(current_pose[m])) for m in MOTORS}
    tgt = {m: int(round(target_p2[m])) for m in MOTORS}
    tgt[GRIPPER] = OPEN
    open_pose = {**cur, GRIPPER: OPEN}
    p0, _ = screen_pose(open_pose, "pickup")
    if p0:
        return [open_pose], [f"retreat open: {p}" for p in p0]

    # If already clear of the table ('transit' safe), ramp straight to P2; else lift straight up first.
    segments = []
    if screen_pose(open_pose, "transit")[0]:
        data = mujoco.MjData(model)
        cup_id = model.body(CUP_BODY).id
        ranges = count_ranges()
        lo3 = np.array([ranges[m][0] for m in (2, 3, 4)], float)
        hi3 = np.array([ranges[m][1] for m in (2, 3, 4)], float)

        def _feat(p_arr):
            data.qpos[:6] = counts_to_angles({m + 1: float(c) for m, c in enumerate(p_arr)}, calibrated=True)
            mujoco.mj_kinematics(model, data)
            r = data.xmat[cup_id].reshape(3, 3)
            return np.r_[data.xpos[cup_id], math.degrees(math.acos(float(np.clip(r[2, 2], -1.0, 1.0))))]

        p_arr = np.array([open_pose[m] for m in MOTORS], float)
        w = np.array([1.0, 1.0, 1.5, 0.002])
        rhs = np.array([0.0, 0.0, 0.005, 0.0]) * w
        for _ in range(22):
            f0, jac = _feat(p_arr), np.zeros((4, 3))
            for j, motor in enumerate((1, 2, 3)):
                q = p_arr.copy()
                q[motor] += 5.0
                jac[:, j] = (_feat(q) - f0) / 5.0
            jw = jac * w[:, None]
            dp = np.clip(np.linalg.solve(jw.T @ jw + 1e-9 * np.eye(3), jw.T @ rhs), -80.0, 80.0)
            cand = p_arr.copy()
            cand[1:4] = np.clip(p_arr[1:4] + dp, lo3, hi3)
            cand_dict = {m + 1: int(round(c)) for m, c in enumerate(cand)}
            if screen_pose(cand_dict, "pickup")[0]:
                break
            p_arr = cand
            if not screen_pose(cand_dict, "transit")[0] and _feat(p_arr)[2] >= 0.13:
                break
        lifted = {m + 1: int(round(c)) for m, c in enumerate(p_arr)}
        lifted[GRIPPER] = OPEN
        segments = [("lift", open_pose, lifted, "pickup"), ("to_p2", lifted, tgt, "pickup")]
    else:
        segments = [("to_p2", open_pose, tgt, "pickup")]

    waypoints = [open_pose]
    prev = open_pose
    problems = []
    for stage_name, seg_start, seg_end, phase in segments:
        diff = max(abs(seg_end[m] - seg_start[m]) for m in range(1, 6))
        if diff == 0:
            continue
        n_steps = max(1, math.ceil(diff / (HANDOFF_COUNTS_PER_S / RATE)))
        for k in range(1, n_steps + 1):
            f = k / n_steps
            wp = {m: int(round((1.0 - f) * seg_start[m] + f * seg_end[m])) for m in range(1, 6)}
            wp[GRIPPER] = OPEN
            probs = screen_path([wp], phase, start=prev)
            if probs:
                problems.extend(f"retreat {stage_name} {k}/{n_steps} ({phase}): {p}" for p in probs)
                return waypoints, problems
            waypoints.append(wp)
            prev = wp
    return waypoints, problems


def execute_level_handoff(bus, waypoints):
    """Stream screened level-handoff waypoints at 30 Hz."""
    cur = read_pose(bus)
    if cur[GRIPPER] < OPEN - 15:
        slow_gripper(bus, cur[GRIPPER], OPEN)
    dt = 1.0 / RATE
    for wp in waypoints[1:]:
        t0 = time.monotonic()
        for m in MOTORS:
            val = int(wp[m])
            if m == GRIPPER and not (config.PICKUP_GRIPPER_FLOOR <= val <= config.PICKUP_GRIPPER_MAX):
                raise RuntimeError(f"Handoff gripper {val} out of bounds")
            bus.write(m, GOAL_POSITION, word(val))
        rem = dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    time.sleep(0.4)


class AsyncC920Worker:
    """Runs c920.pt asynchronously on MPS in a background thread so the 30 Hz CPU wrist loop never stalls."""

    def __init__(self, cap, estimator):
        self.cap = cap
        self.estimator = estimator
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = None
        self._seq = 0
        self._thread = None

    def start(self):
        self._stop.clear()
        with self._lock:
            self._latest = None
            self._seq = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            res = self.estimator(frame, order="bgr")
            with self._lock:
                self._latest = res
                self._seq += 1

    def poll(self, last_seq):
        """Return (c920_out_or_None_if_stale, current_seq)."""
        with self._lock:
            if self._latest is not None and self._seq > last_seq:
                return dict(self._latest), self._seq
            return None, last_seq


class RealArmState:
    """Minimal adapter giving PickupExpert the exact interface it reads from PickupCPU (zero privileged ball)."""

    def __init__(self, start_goal):
        self.goal = np.asarray(start_goal, float)
        self.prev_action = np.zeros(6)
        self.data = type("D", (), {"qvel": np.zeros(6)})()


def read_all_motors(bus):
    """Read (positions_counts (6,), speeds_counts_s (6,), loads (6,)) from motors 1-6."""
    pos, spd, load = np.zeros(6), np.zeros(6), np.zeros(6)
    for i, m in enumerate(MOTORS):
        p, s, l = read_motor(bus, m)
        pos[i], spd[i], load[i] = p, s, l
    return pos, spd, load


def run_pickup_attempt(bus, wrist_cap, map1, map2, c920_worker, wrist_est, expert, fusion, const, folder, tag,
                       c920_seed=None):
    """30 Hz closed-loop autonomous pickup attempt. Returns (succeeded, attempt_log)."""
    pos0, _, _ = read_all_motors(bus)
    state = RealArmState(pos0)
    expert.reset()
    fusion.reset()

    # Discard any pre-P2 frame; if an unoccluded v7_start C920 seed is available, use it immediately so P2 arm
    # occlusion cannot cause blind fallback/hold steps or wrong initial ball coordinates.
    _, last_seq = c920_worker.poll(-1)
    c920_init = c920_seed if (c920_seed is not None and c920_seed.get("ball_vis", 0.0) >= 0.5) else None
    if c920_init is None:
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < 1.5:
            cand, last_seq = c920_worker.poll(last_seq)
            if cand is not None:
                c920_init = cand
                if cand["ball_vis"] >= 0.5:
                    break
            else:
                time.sleep(0.02)
    if c920_init is not None:
        src_note = "v7_start seed" if c920_init is c920_seed else "P2 live"
        print(f"    C920 initial ({src_note}) ball=({c920_init['ball_cm'][0]:.1f}, {c920_init['ball_cm'][1]:+.1f}) cm "
              f"p={c920_init['ball_vis']:.2f}")

    dt = 1.0 / RATE
    held_steps = 0
    succeeded = False
    steps_log = []
    saved_close = False
    policy_steps_seen = 0
    policy_snaps = 0
    t_start = time.monotonic()

    for k in range(S["max_pickup_steps"]):
        step_t0 = time.monotonic()
        pos, spd, load = read_all_motors(bus)
        enc = counts_to_angles({m + 1: float(pos[m]) for m in range(6)}, calibrated=True)
        qvel = spd * COUNTS_TO_RAD
        state.data.qvel = qvel

        ok, fw = wrist_cap.read()
        wrist_out = None
        und = None
        if ok:
            und = cv2.remap(fw, map1, map2, cv2.INTER_LINEAR)
            wrist_out = wrist_est(und, order="bgr")
            if k in (0, 60, 120) or k == S["max_pickup_steps"] - 1:
                cv2.imwrite(str(folder / f"{tag}_wrist_k{k:03d}.jpg"), und)

        if k == 0 and c920_init is not None:
            c920_out = c920_init
        else:
            c920_out, last_seq = c920_worker.poll(last_seq)

        bw, bv, rel_cup, src = fusion.update(enc, c920_out=c920_out, wrist_out=wrist_out, in_policy=expert.in_policy)
        action, phase, stage = expert.act(state, perception=fusion, enc=enc)

        # Save close/policy wrist snapshots (close entry, policy entry, and every 5th policy step up to 12)
        if und is not None:
            if stage == "close" and not saved_close:
                cv2.imwrite(str(folder / f"{tag}_wrist_close_k{k:03d}.jpg"), und)
                saved_close = True
            elif phase == "policy":
                if policy_steps_seen % 5 == 0 and policy_snaps < 12:
                    cv2.imwrite(str(folder / f"{tag}_wrist_pol_k{k:03d}.jpg"), und)
                    policy_snaps += 1
                policy_steps_seen += 1

        # Screen EVERY commanded goal with sim/pickup_safety.screen_pose(..., "pickup")
        proposed = np.clip(state.goal + action * const["max_delta"], const["low"], const["high"])
        proposed[5] = np.clip(proposed[5], config.PICKUP_GRIPPER_FLOOR, config.PICKUP_GRIPPER_MAX)
        prop_dict = {m + 1: int(round(proposed[m])) for m in range(6)}
        refused = bool(screen_pose(prop_dict, "pickup")[0])
        if refused:
            grip_only = state.goal.copy()
            grip_only[5] = proposed[5]
            go_dict = {m + 1: int(round(grip_only[m])) for m in range(6)}
            if not screen_pose(go_dict, "pickup")[0]:
                state.goal = grip_only
                prop_dict = go_dict
            else:
                prop_dict = {m + 1: int(round(state.goal[m])) for m in range(6)}
        else:
            state.goal = proposed

        for m in MOTORS:
            val = prop_dict[m]
            if m == GRIPPER and not (config.PICKUP_GRIPPER_FLOOR <= val <= config.PICKUP_GRIPPER_MAX):
                raise RuntimeError(f"Pickup gripper {val} outside floor/max")
            bus.write(m, GOAL_POSITION, word(val))
        state.prev_action = action

        in_cup, near, tilt, height = fusion.ball_in_cup()
        ok_hold = (in_cup and height >= SUCCESS_HEIGHT_M and tilt <= SUCCESS_TILT_DEG
                   and state.goal[5] >= SUCCESS_GRIPPER_MIN)
        if ok_hold:
            held_steps += 1
        elif held_steps > 0 and height >= 0.08 and tilt <= 25.0 and pos[5] >= SUCCESS_GRIPPER_MIN:
            held_steps = max(0, held_steps - 1)
        else:
            held_steps = 0
        steps_log.append({
            "k": k, "t": round(time.monotonic() - t_start, 3),
            "pos": np.round(pos, 1).tolist(), "goal": [prop_dict[m] for m in MOTORS],
            "phase": phase, "stage": stage, "src": src, "refused": refused,
            "wrist_p": None if wrist_out is None else round(wrist_out[1], 3),
            "raw_wrist_mm": None if wrist_out is None else np.round(wrist_out[0] * 1000.0, 1).tolist(),
            "rel_mm": np.round(rel_cup * 1000.0, 1).tolist(),
            "ball_z_cm": round(float(bw[2] * 100.0), 2),
            "z_bias_mm": None if fusion.z_bias is None else round(fusion.z_bias * 1000.0, 1),
            "in_cup": bool(in_cup), "tilt": round(tilt, 1), "held": held_steps,
        })
        if held_steps >= SUCCESS_STEPS:
            succeeded = True
            if und is not None:
                cv2.imwrite(str(folder / f"{tag}_wrist_success.jpg"), und)
            break

        rem = dt - (time.monotonic() - step_t0)
        if rem > 0:
            time.sleep(rem)

    attempt_log = {
        "tag": tag,
        "succeeded_detector": succeeded, "steps": len(steps_log), "held_steps": held_steps,
        "z_bias_mm": None if fusion.z_bias is None else round(fusion.z_bias * 1000.0, 1),
        "end_pose": read_pose(bus), "trace": steps_log,
    }
    with open(folder / f"{tag}.json", "x") as f:
        json.dump(attempt_log, f, indent=1, default=str)
    return succeeded, attempt_log


def ask_stage_outcomes(trial_num):
    """Log separate pickup / handoff / throw / end-to-end outcomes."""
    def _yn(prompt):
        while True:
            try:
                ans = input(f"  >>> {prompt} [y/n/q]: ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print()
                return None
            if ans.startswith("q"):
                return None
            if ans in ("y", "yes", "n", "no"):
                return ans.startswith("y")
            print("    Type y, n, or q.")

    pickup_ok = _yn(f"Trial {trial_num}: PICKUP succeeded (ball lifted into cup)?")
    if pickup_ok is None:
        return None
    handoff_ok = False
    throw_ok = False
    if pickup_ok:
        handoff_ok = _yn(f"Trial {trial_num}: HANDOFF succeeded (ball stayed seated at v7_start)?")
        if handoff_ok is None:
            return None
        if handoff_ok:
            throw_ok = _yn(f"Trial {trial_num}: THROW succeeded (ball landed & stayed in the red bowl)?")
            if throw_ok is None:
                return None
    notes = input("  >>> Optional note (or Enter): ").strip()
    return {
        "pickup": pickup_ok,
        "handoff": handoff_ok,
        "throw": throw_ok,
        "end_to_end": bool(pickup_ok and handoff_ok and throw_ok),
        "note": notes,
    }


def main():
    print("=== Step 5c-A.4: Autonomous Pick-and-Throw (10 Pre-Registered Trials) ===")
    verify_frozen_models()
    print("All frozen model & plan SHA256 hashes verified.")

    folder = S["dir"] / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Logging to {folder}")

    c920_idx, wrist_idx = detect_cameras()
    if c920_idx is None:
        return
    map1, map2, _ = load_undistortion(S["wrist_calib"])

    print("Loading perception models, pickup expert, and throw policy ...")
    const = build_const()
    pickup_model = build_pickup_model()
    c920_est = C920PickupEstimator(S["c920_ckpt"])
    bowl_est = BowlEstimator(S["throw_head"])
    wrist_est = WristBallEstimator(S["wrist_ckpt"], device="cpu")
    expert = PickupExpert(str(S["pickup_policy"]), const)
    fusion = PickupPerceptionFusion(pickup_model, const, wrist_vis_thresh=S["wrist_vis_thresh"])

    throw_plan = json.loads(S["throw_plan"].read_text())
    throw_env = make_throw_env()
    throw_policy = NumpyPolicy(THROW_POLICY)
    start = {**v7_start(), GRIPPER: OPEN}
    p2 = dict(S["p2"])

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
            base_routes = [
                ("held->v7_start", [held, start], "transit"),
                ("v7_start->P2", [start, p2], "transit"),
                ("P2->v7_start", [p2, start], "transit"),
                ("v7_start->held", [start, unrolled_held, held], "transit"),
            ]
            problems = []
            for label, r, phase in base_routes:
                problems += [f"{label}: {p}" for p in screen_route(r, phase)]
            if not config.THROW_RL_GRIPPER_MIN <= held[GRIPPER] <= OPEN:
                problems.append(f"gripper reads {held[GRIPPER]}: open to {config.THROW_RL_GRIPPER_MIN}-{OPEN}")
            if not problems:
                print("  All transit routes screened OK.")
                break
            print("\n".join(problems) + "\nRefused (no torque). Adjust and retry.")

        torque_on = False
        current = dict(held)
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

            # Framing preview at v7_start before trial 1
            if not preview_framing(c920_cap, wrist_cap, map1, map2):
                return

            trial_idx = 1
            while trial_idx <= S["trials"]:
                tag = f"trial{trial_idx:02d}"
                print(f"\n==================== TRIAL {trial_idx}/{S['trials']} ====================")
                if not ask(f"Place loose ball (10-25 cm, +-35 deg) and red bowl (30-37 cm). "
                           "Hands & ruler OUT of frame. Enter to start autonomous trial."):
                    break

                # 1. Bowl (head_v4.pt) + unoccluded initial ball seed (c920.pt) at v7_start (main thread owns c920_cap)
                c920_frame = read_fresh(c920_cap, flush=3)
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
                        throw_target = int(policy_target_cm(bowl_aim["line_cm"]))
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

                # 2. Drop register 48 TORQUE_LIMIT -> 500 for pickup, move to P2
                set_torque_limit(bus, S["pickup_torque_limit"], label="pickup")
                current = move(bus, read_pose(bus), p2)

                # 3. Closed-loop 30 Hz autonomous pickup (+ optional 1 retry if missed).
                # Run AsyncC920Worker ONLY during pickup so main thread and worker NEVER read c920_cap concurrently.
                attempts = []
                c920_worker.start()
                try:
                    pickup_ok_det, att1 = run_pickup_attempt(
                        bus, wrist_cap, map1, map2, c920_worker, wrist_est, expert, fusion, const, folder, f"{tag}_a1",
                        c920_seed=c920_seed,
                    )
                    attempts.append(att1)
                    print(f"  Pickup attempt 1: detector_ok={pickup_ok_det}, steps={att1['steps']}, "
                          f"z_bias={att1['z_bias_mm']} mm")

                    if not pickup_ok_det and S["allow_retry"]:
                        print("  Attempt 1 did not confirm lift -> retreating to P2 for 1 automatic retry ...")
                        now_p = read_pose(bus)
                        wps, h_probs = plan_retreat_to_p2(now_p, p2, pickup_model)
                        if not h_probs:
                            execute_level_handoff(bus, wps)
                            pickup_ok_det, att2 = run_pickup_attempt(
                                bus, wrist_cap, map1, map2, c920_worker, wrist_est, expert, fusion, const,
                                folder, f"{tag}_a2",
                            )
                            attempts.append(att2)
                            print(f"  Pickup attempt 2: detector_ok={pickup_ok_det}, steps={att2['steps']}")
                        else:
                            print("  Retry retreat screen failed; skipping retry:", h_probs[:2])
                finally:
                    c920_worker.stop()

                # 4. Safe level-cup handoff from pickup end pose -> v7_start (jaw open 3200)
                end_p = read_pose(bus)
                handoff_wps, handoff_max_tilt, handoff_probs = plan_level_handoff(end_p, start, pickup_model)
                if handoff_probs:
                    print("  WARNING: direct level handoff failed screen:", handoff_probs[:3])
                    fb_open = {**end_p, GRIPPER: OPEN}
                    fb_probs = screen_route([fb_open, p2], "pickup") + screen_route([p2, start], "transit")
                    if fb_probs:
                        print("  Fallback P2 -> v7_start also failed screen; stopping safely:", fb_probs[:3])
                        break
                    if not ask("Hands clear: open jaw & move slowly via P2 -> v7_start instead?"):
                        break
                    if end_p[GRIPPER] < OPEN - 15:
                        slow_gripper(bus, end_p[GRIPPER], OPEN)
                    current = move(bus, fb_open, p2)
                    current = move(bus, current, start)
                else:
                    print(f"  Level handoff to v7_start ({len(handoff_wps)} steps, max sim tilt {handoff_max_tilt:.1f} deg) ...")
                    execute_level_handoff(bus, handoff_wps)
                    current = dict(start)

                # Save post-handoff wrist snapshot at v7_start
                fw_h = read_fresh(wrist_cap, flush=2)
                if fw_h is not None:
                    cv2.imwrite(str(folder / f"{tag}_handoff_wrist.jpg"), cv2.remap(fw_h, map1, map2, cv2.INTER_LINEAR))

                # 5. CRITICAL: Restore register 48 TORQUE_LIMIT to FULL 1000 before v7a throw!
                set_torque_limit(bus, S["throw_torque_limit"], label="throw full torque")
                print(f"  Register 48 TORQUE_LIMIT restored to {S['throw_torque_limit']} (verified) for v7a throw.")

                # 6. Throw if ball made it into cup (or user confirms ready)
                throw_log = None
                do_throw = pickup_ok_det
                if not do_throw:
                    ans = input("  >>> Detector did not confirm ball in cup. Still run throw? [y/N]: ").strip().lower()
                    do_throw = ans.startswith("y")

                if do_throw:
                    pan = bowl_aim["pan_count"]
                    slow_motor(bus, PAN, read_pose(bus)[PAN], pan, PAN_COUNTS_PER_S)
                    time.sleep(config.THROW_RL_REAL_SETTLE_S)
                    v_before = bus.read(2, VOLTAGE, 1)[0]
                    throw_log = run_throw(
                        bus, PinnedController(throw_env, throw_policy), BowlStepCheck(throw_env, bowl, pan),
                        ruler_x(throw_target), target_plan["policy_steps"],
                    )
                    v_after = bus.read(2, VOLTAGE, 1)[0]
                    throw_log["voltage"] = [v_before, v_after]
                    if throw_log["stop"]:
                        print(f"  THROW SAFETY STOP at step {throw_log['stop']['k']}: {throw_log['stop']['reason']}")
                    # Return slowly to v7_start (pan straight)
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

                # 7. Log per-stage outcomes
                outcomes = ask_stage_outcomes(trial_idx)
                if outcomes is None:
                    break
                record = {
                    "trial": trial_idx, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "bowl_v4_cm": [bx, by], "bowl_v4_p": bp, "throw_target_cm": throw_target,
                    "attempts": attempts, "handoff_max_tilt_deg": handoff_max_tilt,
                    "throw_log": throw_log, "outcomes": outcomes,
                    "settings": {k: str(v) if hasattr(v, "exists") else v for k, v in S.items()},
                }
                with open(folder / f"{tag}.json", "x") as f:
                    json.dump(record, f, indent=1, default=str)
                trials.append(record)
                trial_idx += 1
                n = len(trials)
                print(f"  Tally ({n}/{S['trials']}): pickup {sum(r['outcomes']['pickup'] for r in trials)}/{n} | "
                      f"handoff {sum(r['outcomes']['handoff'] for r in trials)}/{n} | "
                      f"throw {sum(r['outcomes']['throw'] for r in trials)}/{n} | "
                      f"END-TO-END {sum(r['outcomes']['end_to_end'] for r in trials)}/{n}")
                if throw_log and throw_log["stop"]:
                    print("  Stopping session after throw safety stop.")
                    break

            # Return safely to held pose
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
