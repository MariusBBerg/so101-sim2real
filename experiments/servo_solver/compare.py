"""Replay archived servo and gripper tests with CPU PGS and Newton.

Run from the repository root with python -m experiments.servo_solver.compare.
"""

import json

import mujoco
import numpy as np

import config
from experiments.predict_servo_model_v2 import BACK, GAIN_SETTLE, HOLD, UP
from experiments.servo_model_v2_steps import read_run, rmse, stop_error
from experiments.servo_v2_mujoco import FOLDERS, PARITY_LIMIT, Replay
from experiments.throw.f1_plan import nominal_pose
from experiments.throw.f2_analyze import crossing
from experiments.throw.f3_plan import forecast_dir, load_forecast
from sim.servo_model_v2 import DT
from sim.servo_v2 import ArmServos
from sim.throw_frame import to_ruler
from sim.throw_model import ball_ids, build_model, counts_to_angles, gripper_rad_to_count
from sim.throw_sim import SETTLE_S, ThrowSim

SOLVERS = (mujoco.mjtSolver.mjSOL_PGS, mujoco.mjtSolver.mjSOL_NEWTON)
F2_TIMING_MARGIN_MS = 5
F3C_JAW_MARGIN = 5  # counts
F3C_MOVE_WINDOW = 0.4  # s from swing start
F3C_TRAY_OFFSET_CM = 11.5  # measured from the base edge, see the F3c result in LAB_NOTES
F3C_TRAY_RELATIVE_LOGS = {"throw01", "throw02", "throw03"}


def grid(duration):
    return np.arange(round(duration / DT) + 1) * DT


def step_scores():
    """Rows contain both solvers' full and motion RMSE and worst edge stop error."""
    rows = {}
    for folder, amplitudes in FOLDERS.items():
        replays = []
        for p_gain in (16, 32):
            for amplitude in amplitudes:
                suffix = "" if folder == "exp1" else f"_A{amplitude}"
                path = config.DATA_DIR / folder / f"pan_step_real_P{p_gain}{suffix}.json"
                meta, segments = read_run(path)
                step, back = segments
                if (meta["p_gain"], step.after - step.before) != (p_gain, amplitude):
                    raise ValueError(f"Unexpected command in {path}")
                if not replays:
                    for solver in SOLVERS:
                        replay = Replay(meta)
                        replay.model.opt.solver = solver
                        replay.reset(replay.pose[replay.motor], step.before)
                        replays.append(replay)
                pose = {int(key): value for key, value in meta["start_pose"].items()}
                if pose != replays[0].pose or meta["motor"] != replays[0].motor:
                    raise ValueError(f"Pose or motor changed during {folder}")

                scores = []
                for replay in replays:
                    replay.plant_interval(p_gain, step.before, grid(GAIN_SETTLE + HOLD))
                    full, motion, stops = [], [], []
                    for segment, duration in ((step, UP), (back, BACK)):
                        times = grid(duration)
                        predicted = replay.plant_interval(p_gain, segment.after, times)
                        simulated = np.interp(segment.t, times, predicted)
                        error = simulated - segment.q
                        full.append(error)
                        motion.append(error[segment.t <= 0.6])
                        stops.append(abs(stop_error(segment.t, simulated, segment.after)
                                         - stop_error(segment.t, segment.q, segment.after)))
                    scores.append((rmse(full), rmse(motion), max(stops)))
                rows[folder, p_gain, amplitude] = np.asarray(scores)
    return rows


def f2_sim_crossing(goal, solver):
    """Match the nominal F2 validation pose with the ball out of the way."""
    model = build_model()
    servos = ArmServos(model, range(6), 32)
    model.opt.solver = solver
    data = mujoco.MjData(model)
    _, ball_q, _ = ball_ids(model)
    pose = nominal_pose(config.THROW_F2_ARM_DEG)
    pose[6] = config.THROW_F2_CLOSED
    data.qpos[:6] = counts_to_angles(pose)
    data.qpos[ball_q:ball_q + 3] = [1.0, 1.0, 0.02]
    servos.reset(data.qpos[:6])
    target = counts_to_angles({**pose, 6: goal})
    times = grid(1.0)
    counts = np.empty_like(times)
    counts[0] = pose[6]
    for tick in range(1, len(times)):
        servos.update_pose(model, data)
        data.ctrl[servos.actuators] = servos.torque(target, data.qpos[:6], data.qvel[:6])
        mujoco.mj_step(model, data)
        counts[tick] = gripper_rad_to_count(data.qpos[5])
    return crossing(times, counts, config.THROW_F2_RELEASE)


def f2_scores():
    measured = {goal: [] for goal in config.THROW_F2_GOALS}
    for path in sorted((config.THROW_F2_DIR / "real").glob("*.json")):
        log = json.loads(path.read_text())
        goal = log["meta"]["run"]["goal"]
        times = np.asarray(log["t"]) - log["goal_writes"][0]["t"]
        delay = crossing(times, np.asarray(log["position"]), config.THROW_F2_RELEASE)
        if delay is None:
            raise ValueError(f"No observed F2 crossing in {path}")
        measured[goal].append(delay * 1000)
    rows = {}
    for goal, real in measured.items():
        if len(real) != config.THROW_F2_REPEATS:
            raise ValueError(f"Missing F2 repeats for goal {goal}")
        simulated = [f2_sim_crossing(goal, solver) for solver in SOLVERS]
        rows[goal] = (np.mean(real), np.std(real, ddof=1),
                      *(np.inf if t is None else t * 1000 for t in simulated))
    return rows


class SolverThrow(ThrowSim):
    """Select the experimental solver before seating and sample the settled jaw."""

    def __init__(self, solver):
        super().__init__(calibrated=True)
        self.solver = solver
        self.steps = 0
        self.settled_count = None
        self.last_seating_jaw_contact_ms = None
        self.first_seating_table_contact_ms = None

    def _step(self, servos, goal):
        if self.steps == 0:
            self.model.opt.solver = self.solver
        super()._step(servos, goal)
        self.steps += 1
        settle_ticks = round(SETTLE_S / self.model.opt.timestep)
        if self.steps <= settle_ticks:
            now_ms = self.steps * self.model.opt.timestep * 1000
            if self._ball_contacts() & self.jaw_bodies:
                self.last_seating_jaw_contact_ms = now_ms
            if self.first_seating_table_contact_ms is None and self._touches_table():
                self.first_seating_table_contact_ms = now_ms
        if self.steps == settle_ticks:
            self.settled_count = gripper_rad_to_count(self.data.qpos[5])


def f3c_scores():
    forecast = load_forecast("throw_f3c")
    logs = [json.loads(path.read_text())
            for path in sorted((forecast_dir("throw_f3c") / "real").glob("throw*.json"))]
    observed_landing = []
    observed_close = []
    for log in logs:
        meta = log["meta"]
        landing = meta["landing"]
        x = landing["x_cm"]
        if meta["name"] in F3C_TRAY_RELATIVE_LOGS:
            x += F3C_TRAY_OFFSET_CM
        observed_landing.append((x, landing["y_cm"]))
        observed_close.append(meta["gripper_after_close"])
    if len(logs) != 4:
        raise ValueError("Expected the four archived F3c trials")
    real_landing = np.median(observed_landing, axis=0)
    real_close = np.median(observed_close)

    models = [SolverThrow(solver) for solver in SOLVERS]
    simulations = [model.run(forecast["start"], forecast["goal"], forecast["throw"]["t_open"], record=True)
                   for model in models]
    ends = [result["trace"]["t"][-1] for result in simulations
            if result["ok"] and len(result["trace"]["t"])]
    end = min([F3C_MOVE_WINDOW, *ends])
    scores = []
    for result, model in zip(simulations, models):
        row = {"settled_count": model.settled_count,
               "last_seating_jaw_contact_ms": model.last_seating_jaw_contact_ms,
               "first_seating_table_contact_ms": model.first_seating_table_contact_ms}
        if result["ok"] and result["landing"] is not None and result["release_t"] is not None:
            landing = (to_ruler(result["landing"]) - [config.THROW_F3_EDGE_X, 0]) * 100
            time = result["trace"]["t"]
            counts = [gripper_rad_to_count(angle) for angle in result["trace"]["qpos"][:, 5]]
            residuals = []
            for log in logs:
                jaw = log["samples"]["6"]
                sample_times, real = np.asarray(jaw["t"]), np.asarray(jaw["position"])
                keep = (sample_times >= time[0]) & (sample_times <= end)
                residuals.append(np.interp(sample_times[keep], time, counts) - real[keep])
            row.update(jaw_rmse=rmse(residuals), squeeze_error=abs(model.settled_count - real_close),
                       release_ms=1000 * result["release_t"], landing=landing,
                       landing_error=np.linalg.norm(landing - real_landing), touched=result["touched"])
        else:
            row["failure"] = result.get("why", "did not record release and landing")
        scores.append(row)
    return real_close, real_landing, end, scores


def main():
    print(f"MuJoCo {mujoco.__version__}")
    steps = step_scores()
    print("\nStep position RMSE and largest absolute stop error (counts), PGS / Newton")
    for (folder, p_gain, amplitude), scores in steps.items():
        pairs = "  ".join(f"{pgs:7.3f}/{newton:7.3f}" for pgs, newton in scores.T)
        print(f"{folder:20} P{p_gain:2} A{amplitude:3}  {pairs}")
    step_failures = [label for label, scores in steps.items()
                     if np.any(scores[1, :2] - scores[0, :2] > PARITY_LIMIT)]
    print("Step gate failures", step_failures)

    f2 = f2_scores()
    print("\nF2 crossing times (ms), observed mean ± SD, PGS, Newton")
    for goal, (real, std, pgs, newton) in f2.items():
        print(f"{goal}: {real:.2f} ± {std:.2f}, {pgs:.2f}, {newton:.2f}")
    f2_pass = all(abs(newton - real) <= F2_TIMING_MARGIN_MS for real, _, _, newton in f2.values())

    real_close, landing, end, (pgs, newton) = f3c_scores()
    print(f"\nF3c observed squeeze {real_close:.1f}, landing {landing} cm. Jaw scores through {end:.3f} s")
    print("PGS", pgs)
    print("Newton", newton)
    f3c_pass = ("failure" not in pgs and "failure" not in newton
                and newton["squeeze_error"] - pgs["squeeze_error"] <= F3C_JAW_MARGIN
                and newton["jaw_rmse"] - pgs["jaw_rmse"] <= F3C_JAW_MARGIN
                and newton["landing_error"] - pgs["landing_error"] <= config.THROW_F3_RULE_CM)
    print(f"\nNewton gates: steps={not step_failures}, F2={f2_pass}, F3c={f3c_pass}")
    print("Switch to Newton" if not step_failures and f2_pass and f3c_pass else "Keep PGS")


if __name__ == "__main__":
    main()
