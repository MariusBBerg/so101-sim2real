"""Exp 9 real-arm evaluation: (a), (b), IK oracle and closed-loop reference on 20 fixed targets.

Do NOT run before the exp 9 entry in LAB_NOTES has this protocol frozen.

Run it in your own terminal (it needs keyboard input), from the repo root:
    .venv/bin/python -m experiments.reach_real
Output: config.REACH_REAL_DIR/target<NN>_<controller>.json, one per trial. A trial whose log
exists is skipped and listed, never overwritten. A stopped session continues where it stopped.

Controllers (LAB_NOTES exp 9):
  a          policies/stock_delta, selected seed (decision rule)
  b          policies/fitted_delta, selected seed (decision rule)
  oracle     IK of the target from the first reading, held (descriptive)
  reference  IK + integral correction, gain REACH_REFERENCE_GAIN (descriptive)
Order: per target, a then b on even targets, b then a on odd ones (paired design), then
oracle and reference, also swapped on odd targets.

Each trial is the sim episode, step for step:
  - Ramp slowly (STREAM_RAMP_COUNTS_PER_S) to the ready pose, hold REACH_REAL_PRE_HOLD_S.
  - Steps k = 0..59 at k / 30 s: read joints 1-4 (position, speed), build the same 26-value
    observation as sim/reach_env.py, get the action, goal = clip(goal + action * 6 deg, box),
    check it, write it. One more reading at k = 60 (t = 2.0 s).
  - Success: no safety stop, and FK distance <= REACH_SUCCESS_M at every reading k = 30..60
    (the sim scores steps 30..60 after their physics, i.e. the same instants).
  Safety stop (= failure, as in training): the gripper's lowest point (sim/clearance.py) of the
  READ pose, or of the new goal or the straight path to it, is below MIN_CLEARANCE_M. Checked
  with the mapping the policies use (counts_to_sim_angles) AND with the fitted kinematic
  calibration (data/kinematic_calibration/mapping.json, extra hardware guard; it puts the arm
  ~3-4 cm higher at the eval poses, so it should never be the one that stops). A goal outside
  the calibrated range (50-count margin) also stops. A stopped trial holds its last safe goal.
Roll (5) and gripper (6) are never commanded: goal = their reading at torque-on. The policies
assume roll = REACH_HOLD_ROLL_GRIPPER[0]: the reading must be within REACH_REAL_ROLL_TOL_DEG.
Closed loop: goals are not known in advance, so the per-step check is the only screen.
Distances are in FK space (sim model + counts_to_sim_angles), not measured in the room.
"""

import itertools
import json
import math
import time

import mujoco
import numpy as np
import serial
from stable_baselines3 import PPO

import config
from sim.arm import counts_to_sim_angles, load_limits, sim_angles_to_counts
from sim.clearance import clearance_for, lowest_gripper_point
from sim.reach_env import HISTORY, ReachEnv, eval_targets, tip_position
from sim.reach_reference import Reference
from so101.servo_bus import (ACCELERATION, ARM, BAUDRATE, GOAL_SPEED, MOTORS, P_GAIN,
                             PRESENT_POSITION, ServoBus, signed, word)
from so101.session import LIMIT_MARGIN, ask, check_ready, check_sequence, play, ramp, write_goals

RATE = config.REACH_CONTROL_HZ
STEPS = round(config.REACH_EPISODE_S * RATE)          # 60 actions
SCORE_FROM = round(config.REACH_SUCCESS_FROM_S * RATE)  # readings 30..60 are scored
COUNTS_TO_RAD = 2 * math.pi / 4096
CONTROLLERS = ("a", "b", "oracle", "reference")
POLICY_OF = {"a": "stock_delta", "b": "fitted_delta"}
# Sessions (main(session)): "exp9" = the original protocol, unchanged (default). "gpu" (2026-11-19,
# LAB_NOTES "GPU port: real-arm reach check"): b (CPU-trained, exp 9) vs gpu (GPU-trained, stage A,
# the seed with the best CPU-env success), paired, alternating order, own log folder.
SESSIONS = {
    "exp9": {"controllers": CONTROLLERS, "dir": config.REACH_REAL_DIR},
    "gpu": {"controllers": ("b", "gpu"), "dir": config.DATA_DIR / "reach_real_gpu"},
}
SESSION = "exp9"
CALIBRATION_MAPPING = config.DATA_DIR / "kinematic_calibration" / "mapping.json"


def trial_order(n_targets):
    if SESSION == "gpu":  # b then gpu on even targets, gpu then b on odd ones
        return [(i, name) for i in range(n_targets)
                for name in (("b", "gpu") if i % 2 == 0 else ("gpu", "b"))]
    order = []
    for i in range(n_targets):
        first = ("a", "b") if i % 2 == 0 else ("b", "a")
        second = ("oracle", "reference") if i % 2 == 0 else ("reference", "oracle")
        order += [(i, name) for name in first + second]
    return order


def log_path(i, name):
    return SESSIONS[SESSION]["dir"] / f"target{i:02d}_{name}.json"


class Mapping:
    """counts <-> sim angles, the policies' mapping (counts_to_sim_angles), precomputed for the
    30 Hz loop; plus the fitted calibration as an extra clearance guard."""

    def __init__(self, env):
        calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
        by_id = {item["id"]: item for item in calibration.values()}
        self.middle = np.array([(by_id[m]["range_min"] + by_id[m]["range_max"]) / 2 for m in MOTORS])
        fitted = json.loads(CALIBRATION_MAPPING.read_text())
        # The fitted mapping is centred angle * sign + offset. With the same centres and all signs
        # +1, its angle = our angle + offset.
        if not (np.allclose(fitted["center_counts"], self.middle) and all(s == 1 for s in fitted["sign"])):
            raise RuntimeError("Kinematic calibration has other centres or signs: update Mapping")
        self.offset = np.radians(fitted["offset_deg"])
        self.model, self.data = env.model, mujoco.MjData(env.model)
        self.clearance = clearance_for(env.model)
        test = {m: int(c) for m, c in zip(MOTORS, self.middle + [-150, 120, 300, -200, 40, 900])}
        if not np.allclose(self.angles(test), counts_to_sim_angles(test)):
            raise RuntimeError("Mapping disagrees with counts_to_sim_angles")
        q4 = np.radians([10.3, -40.7, 33.3, 71.9])
        if self.counts(q4) != [sim_angles_to_counts(q4, ARM)[m] for m in ARM]:
            raise RuntimeError("Mapping.counts disagrees with sim_angles_to_counts")
        if abs(self.lowest(self.angles(test))[0] - lowest_gripper_point(test)[0]) > 1e-9:
            raise RuntimeError("Clearance disagrees with sim/clearance.py")

    def angles(self, counts):
        """{motor: count} for all 6 motors -> 6 sim angles (rad)."""
        return (np.array([counts[m] for m in MOTORS]) - self.middle) * COUNTS_TO_RAD

    def arm_angles(self, readings):
        """read_arm() output -> 4 sim angles (rad)."""
        return (np.array([readings[m][0] for m in ARM]) - self.middle[:4]) * COUNTS_TO_RAD

    def counts(self, q4):
        """4 sim angles (rad) -> goal counts for motors 1-4 (as sim_angles_to_counts)."""
        return [int(round(c)) for c in self.middle[:4] + np.asarray(q4) / COUNTS_TO_RAD]

    def lowest(self, q6):
        """Lowest gripper point (m) with our mapping, and with the fitted calibration."""
        out = []
        for q in (q6, q6 + self.offset):
            self.data.qpos[:6] = np.clip(q, self.model.jnt_range[:6, 0], self.model.jnt_range[:6, 1])
            mujoco.mj_kinematics(self.model, self.data)
            out.append(self.clearance.lowest(self.data))
        return out


class PolicyController:
    def __init__(self, name):
        variant = POLICY_OF[name]
        results = json.loads((config.POLICY_DIR / variant / "results.json").read_text())
        if results["settings"]["action"] != "delta":
            raise RuntimeError(f"{variant}: expected a delta-action policy")
        self.seed = results["selected_seed"]
        self.path = config.POLICY_DIR / variant / f"seed{self.seed}.zip"
        self.policy = PPO.load(self.path, device="cpu")
        self.info = {"policy": str(self.path.relative_to(config.ROOT)), "seed": self.seed,
                     "train_settings": results["settings"]}

    def reset(self, target, obs):
        pass

    def act(self, obs):
        action, _ = self.policy.predict(obs, deterministic=True)
        return action


class GpuPolicyController:
    """Stage A's GPU-trained policy (numpy forward pass, experiments/gpu/numpy_policy.py): the seed
    with the best success_1cm in the CPU env (policies/gpu_reach/results.json, key test)."""

    def __init__(self):
        from experiments.gpu.numpy_policy import NumpyPolicy
        results = json.loads((config.GPU_POLICY_DIR / "results.json").read_text())
        self.seed = max(results["seeds"], key=lambda s: results["seeds"][s]["cpu_env"]["success_1cm"])
        self.path = config.GPU_POLICY_DIR / f"seed{self.seed}.npz"
        self.policy = NumpyPolicy(self.path)
        self.info = {"policy": str(self.path.relative_to(config.ROOT)), "seed": int(self.seed),
                     "cpu_env": results["seeds"][self.seed]["cpu_env"]}

    def reset(self, target, obs):
        pass

    def act(self, obs):
        action, _ = self.policy.predict(obs, deterministic=True)
        return action


class ReferenceController:
    def __init__(self, env, gain):
        self.reference = Reference(env, gain)
        self.info = {"gain": gain}

    def reset(self, target, obs):
        self.reference.reset(target, obs[:4])  # IK from the first reading, as in sim

    def act(self, obs):
        return self.reference.act(obs[:4])


def read_arm(bus, t0):
    """Position, speed, load of joints 1-4. Returns readings and the time of the first read."""
    out, t_first = {}, time.monotonic() - t0
    for motor in ARM:
        data = bus.read(motor, PRESENT_POSITION, 6)
        out[motor] = (signed(int.from_bytes(data[0:2], "little"), 15),
                      signed(int.from_bytes(data[2:4], "little"), 15),
                      signed(int.from_bytes(data[4:6], "little"), 10))
    return out, t_first


def idle_log(bus, t0, until, samples, cycle):
    """Read joints round-robin (for the log) until `until`, checking the clock before each read."""
    while time.monotonic() - t0 < until - 0.0015:  # leave ~1.5 ms: a read takes ~0.8 ms
        motor = MOTORS[cycle % len(MOTORS)]
        cycle += 1
        data = bus.read(motor, PRESENT_POSITION, 6)
        s = samples[str(motor)]
        s["t"].append(time.monotonic() - t0)
        s["position"].append(signed(int.from_bytes(data[0:2], "little"), 15))
        s["speed"].append(signed(int.from_bytes(data[2:4], "little"), 15))
        s["load"].append(signed(int.from_bytes(data[4:6], "little"), 10))
    while time.monotonic() - t0 < until:
        pass
    return cycle


def check_goal(mapping, limits, previous_q, goal_q, q56):
    """None if the new goal (and the straight path to it) passes, else the reason."""
    for motor, count in zip(ARM, mapping.counts(goal_q)):
        lo, hi = limits[motor]
        if not lo + LIMIT_MARGIN <= count <= hi - LIMIT_MARGIN:
            return f"goal motor {motor} = {count} outside calibrated range"
    for f in np.linspace(0, 1, config.STREAM_PATH_CHECK_POINTS):
        q4 = (1 - f) * previous_q + f * goal_q
        ours, fitted = mapping.lowest(np.concatenate([q4, q56]))
        if ours < config.MIN_CLEARANCE_M:
            return f"goal path lowest point {ours * 100:.1f} cm"
        if fitted < config.MIN_CLEARANCE_M:
            return f"goal path lowest point {fitted * 100:.1f} cm (fitted calibration)"
    return None


def run_trial(bus, env, mapping, limits, controller, target, ready_q, q56):
    """One closed-loop trial from the ready pose (already reached and held). Returns its log."""
    log = {"steps": [], "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []} for m in MOTORS},
           "stop": None}
    goal = ready_q.copy()
    history = [ready_q.copy() for _ in range(HISTORY)]
    env.goal = goal.copy()  # Reference.act -> env.action_for_goal uses the current goal
    # Reset before the clock starts (the IK solve takes ~5 ms), from a reading at the end of the
    # hold, like sim's reset from the held start. The arm is at rest, so k = 0 reads the same.
    readings, _ = read_arm(bus, time.monotonic())
    q = mapping.arm_angles(readings)
    controller.reset(target, np.concatenate([q, np.zeros(4 + 3 * HISTORY), target, target]))
    cycle = 0
    t0 = time.monotonic()
    for k in range(STEPS + 1):
        cycle = idle_log(bus, t0, k / RATE, log["samples"], cycle)
        readings, t_read = read_arm(bus, t0)
        q = mapping.arm_angles(readings)
        speed = np.array([readings[m][1] for m in ARM]) * COUNTS_TO_RAD
        tip = tip_position(env.model, env.scratch, q)
        distance = float(np.linalg.norm(tip - target))
        lowest, lowest_fitted = mapping.lowest(np.concatenate([q, q56]))
        step = {"k": k, "t_read": t_read, "position": [readings[m][0] for m in ARM],
                "speed": [readings[m][1] for m in ARM], "load": [readings[m][2] for m in ARM],
                "distance_m": distance, "lowest_m": lowest, "lowest_fitted_m": lowest_fitted}
        log["steps"].append(step)
        if lowest < config.MIN_CLEARANCE_M or lowest_fitted < config.MIN_CLEARANCE_M:
            log["stop"] = {"k": k, "reason": f"read pose lowest point {min(lowest, lowest_fitted) * 100:.1f} cm"}
            break
        if k == STEPS:
            break
        obs = np.concatenate([q, speed / 3.0, np.concatenate(history), target, target - tip]).astype(np.float32)
        action = np.clip(np.asarray(controller.act(obs), dtype=float), -1.0, 1.0)
        new_goal = np.clip(goal + action * env.delta_max, env.goal_low, env.goal_high)
        problem = check_goal(mapping, limits, goal, new_goal, q56)
        step["action"] = action.tolist()
        if problem:
            log["stop"] = {"k": k, "reason": problem, "rejected_goal_deg": np.degrees(new_goal).tolist()}
            break
        counts = mapping.counts(new_goal)
        times = write_goals(bus, counts)
        step.update({"goal_counts": counts, "goal_deg": np.degrees(new_goal).tolist(),
                     "t_written": times[-1] - t0, "compute_ms": 1000 * (times[0] - t0 - t_read)})
        goal = new_goal
        history = history[1:] + [goal.copy()]
        env.goal = goal.copy()

    scored = [s["distance_m"] for s in log["steps"] if s["k"] >= SCORE_FROM]
    complete = log["stop"] is None and len(log["steps"]) == STEPS + 1
    log["result"] = {
        "success": bool(complete and max(scored) <= config.REACH_SUCCESS_M),
        "success_2cm": bool(complete and max(scored) <= 0.02),
        "safety_stop": log["stop"] is not None,
        "max_distance_1_2s_m": max(scored) if complete else None,
        "mean_distance_1_2s_m": float(np.mean(scored)) if complete else None,
        "final_distance_m": log["steps"][-1]["distance_m"],
    }
    late = [s["t_read"] - s["k"] / RATE for s in log["steps"]]
    log["timing"] = {"read_late_ms_max": 1000 * max(late),
                     "write_after_due_ms_mean": 1000 * float(np.mean(
                         [s["t_written"] - s["k"] / RATE for s in log["steps"] if "t_written" in s] or [0]))}
    return log, mapping.counts(goal)


def return_path(from_counts, ready_counts, hold56):
    """Goals (one per control step) from from_counts to the ready pose, every pose and the
    straight segment between consecutive goals checked by check_sequence. Candidates, first
    that passes wins (fixed order, so a session is reproducible):
      1. straight ramp (all joints together);
      2. one joint first, then the rest straight: lift, elbow, wrist, pan
         (lift first usually raises the gripper away from the table);
      3. one joint at a time, every order.
    Bug fix after exp 9's real session: after (a)'s safety stop on target 18, the straight
    ramp dipped to 4.9 cm and the session aborted. Returns (goals, description)."""
    order = (2, 3, 4, 1)  # motor ids, preference order
    candidates = [("straight", [])]
    candidates += [(f"motor {m} first", [m]) for m in order]
    candidates += [(f"one at a time {perm}", list(perm)) for perm in itertools.permutations(order)]
    reasons = []
    for name, first in candidates:
        waypoints, pose = [list(from_counts)], list(from_counts)
        for motor in first:
            i = ARM.index(motor)
            pose = pose.copy()
            pose[i] = ready_counts[i]
            waypoints.append(pose)
        waypoints.append(list(ready_counts))
        goals = []
        for a, b in zip(waypoints, waypoints[1:]):
            goals += ramp(a, b)
        lowest, problems = check_sequence([list(from_counts)] + goals + [list(ready_counts)], hold56)
        if not problems:
            return goals, f"{name} (lowest {lowest * 100:.1f} cm)"
        reasons.append(f"{name}: lowest {lowest * 100:.1f} cm")
    raise RuntimeError("No safe path to the ready pose:\n  " + "\n  ".join(reasons[:6]))


def go_to_ready(bus, from_counts, ready_counts, hold56):
    """Slow, checked return to the ready pose (return_path), then the pre-registered hold."""
    goals, how = return_path(from_counts, ready_counts, hold56)
    if not how.startswith("straight"):
        print(f"  (return to ready: {how})", flush=True)
    scratch = {"goal_writes": [], "samples": {str(m): {"t": [], "position": [], "speed": [], "load": []}
                                              for m in MOTORS}}
    schedule = [(k / RATE, g, "ramp") for k, g in enumerate(goals)]
    schedule.append((len(goals) / RATE, ready_counts, "ready"))
    schedule.append((len(goals) / RATE + config.REACH_REAL_PRE_HOLD_S, None, "end"))
    play(bus, schedule, time.monotonic(), scratch)


def summary():
    rows = {name: [] for name in SESSIONS[SESSION]["controllers"]}
    for path in sorted(SESSIONS[SESSION]["dir"].glob("target*_*.json")):
        log = json.loads(path.read_text())
        rows[log["meta"]["controller"]].append(log["result"])
    for name, results in rows.items():
        if results:
            print(f"  {name:>9}: {sum(r['success'] for r in results)}/{len(results)} at 1 cm, "
                  f"{sum(r['success_2cm'] for r in results)} at 2 cm, "
                  f"{sum(r['safety_stop'] for r in results)} safety stops")


def main(session="exp9"):
    global SESSION
    SESSION = session
    targets = eval_targets(config.REACH_REAL_TARGETS, config.REACH_EVAL_SEED)
    order = trial_order(len(targets))
    done = [(i, n) for i, n in order if log_path(i, n).exists()]
    todo = [(i, n) for i, n in order if (i, n) not in done]
    if done:
        print(f"Skipping {len(done)} trial(s) with a log already (never overwritten): "
              + ", ".join(f"{i}:{n}" for i, n in done))
    if not todo:
        print("Nothing left to run.")
        summary()
        return

    env = ReachEnv(actuator="stock", randomize=False, action="delta")  # kinematics, goal box, delta rule
    mapping = Mapping(env)
    limits = load_limits()
    if SESSION == "gpu":
        controllers = {"b": PolicyController("b"), "gpu": GpuPolicyController()}
    else:
        controllers = {"a": PolicyController("a"), "b": PolicyController("b"),
                       "oracle": ReferenceController(env, 0.0),
                       "reference": ReferenceController(env, config.REACH_REFERENCE_GAIN)}
    ready_q = np.radians(config.REACH_READY_POSE)
    ready = [sim_angles_to_counts(ready_q, ARM)[m] for m in ARM]
    print("Policies: " + ", ".join(f"{n} = {c.info['policy']}" for n, c in controllers.items() if "policy" in c.info))
    print(f"{len(todo)} trial(s) to run. Ready pose, motors 1-4 (counts): {ready}")

    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}  # accel, goal pos, time, speed
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}
        if not ask("Hold the arm near the ready pose: upper arm forward/up, gripper above the table, "
                   "wrist roll straight."):
            return
        held = {m: signed(p, 15) for m, p in bus.positions().items()}
        far = {m: held[m] - r for m, r in zip(ARM, ready) if abs(held[m] - r) > config.STREAM_MAX_FROM_READY}
        if far:
            raise RuntimeError(f"Held pose too far from the ready pose (counts off): {far}")
        q56 = mapping.angles(held)[4:6]
        roll_deg = math.degrees(q56[0])
        if abs(roll_deg - config.REACH_HOLD_ROLL_GRIPPER[0]) > config.REACH_REAL_ROLL_TOL_DEG:
            raise RuntimeError(f"Wrist roll reads {roll_deg:.1f} deg; the policies assume "
                               f"{config.REACH_HOLD_ROLL_GRIPPER[0]} (+-{config.REACH_REAL_ROLL_TOL_DEG}). "
                               "Turn it by hand and start again.")
        hold56 = {5: held[5], 6: held[6]}
        lowest, problems = check_sequence([[held[m] for m in ARM]] + ramp([held[m] for m in ARM], ready)
                                          + [ready], hold56)
        if problems:
            raise RuntimeError("Safety check failed:\n  " + "\n  ".join(problems[:10]))
        print(f"OK: ramp to ready checked, lowest gripper point {lowest * 100:.1f} cm. Roll {roll_deg:+.1f} deg.")

        torque_on = False
        try:
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.goals(held)  # goal = where it is, so nothing jumps at torque-on
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            if not ask("Torque is ON and holding. Let go gently, keep your hand near."):
                return
            bus.sync_write(P_GAIN, {m: bytes((config.REACH_P_GAIN,)) for m in ARM})
            for m in ARM:
                if bus.read(m, P_GAIN, 1)[0] != config.REACH_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")

            SESSIONS[SESSION]["dir"].mkdir(parents=True, exist_ok=True)
            current = [held[m] for m in ARM]
            for n, (i, name) in enumerate(todo):
                path = log_path(i, name)
                if path.exists():
                    raise RuntimeError(f"{path} appeared during the session: refusing to overwrite")
                if n == 0 or todo[n - 1][0] != i:
                    t = targets[i]
                    if not ask(f"Target {i} ({i + 1}/{len(targets)}): ({t[0] * 100:.1f}, {t[1] * 100:.1f}, "
                               f"{t[2] * 100:.1f}) cm. Trials: "
                               f"{', '.join(c for j, c in todo if j == i)}."):
                        break
                go_to_ready(bus, current, ready, hold56)
                print(f"  target {i}, {name} ...", end=" ", flush=True)
                log, current = run_trial(bus, env, mapping, limits, controllers[name], targets[i], ready_q, q56)
                log["meta"] = {"target_index": i, "controller": name, "target_m": targets[i].tolist(),
                               "controller_info": controllers[name].info, "order": order.index((i, name)),
                               "trial_order": order, "held_pose": held, "ready_counts": ready,
                               "p_gain": config.REACH_P_GAIN, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(path, "x") as f:  # "x": fails instead of overwriting
                    f.write(json.dumps(log))
                r = log["result"]
                stop = f", SAFETY STOP at step {log['stop']['k']}: {log['stop']['reason']}" if log["stop"] else ""
                worst = f"{r['max_distance_1_2s_m'] * 100:.2f} cm" if r["max_distance_1_2s_m"] is not None else "-"
                print(f"{'SUCCESS' if r['success'] else 'fail'}: worst 1-2 s {worst}, "
                      f"final {r['final_distance_m'] * 100:.2f} cm{stop}. "
                      f"Reads late <= {log['timing']['read_late_ms_max']:.1f} ms", flush=True)

            print("Moving slowly back to the ready pose ...", flush=True)
            go_to_ready(bus, current, ready, hold56)
        finally:
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(P_GAIN, {m: original_p[m] for m in ARM})
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)
    print("Results so far:")
    summary()


if __name__ == "__main__":
    main()
