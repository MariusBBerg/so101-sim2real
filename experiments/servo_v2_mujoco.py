"""Compare six live MuJoCo servos to frozen stand-alone v2 on every recorded step."""

import mujoco
import numpy as np

import config
from experiments.pan_step_sim import counts_to_sim_angles
from experiments.predict_servo_model_v2 import BACK, GAIN_SETTLE, HOLD, UP
from experiments.servo_model_v2_steps import WINDOW, read_run, rmse
from sim.fitted_servo import COUNTS_TO_RAD, MODEL_PATH
from sim.servo_model_v2 import DT, JointLoad, simulate_hold
from sim.servo_v2 import ArmServos

DATA_ROOT = config.DATA_DIR
FOLDERS = {
    "exp1": (200,), "exp2": (50, 100, 200, 400), "exp5_extended": (50, 100, 200, 400),
    "exp7_elbow": (50, 100, 200, 400), "servo_model_v2_base": (150, 300),
    "servo_model_v2_elbow": (150, 300), "exp10_lift": (50, 100),
}
PARITY_LIMIT = 1.0  # counts RMSE per run


class Replay:
    """Evolve the two models independently in a common encoder frame."""

    def __init__(self, meta):
        self.pose = {int(k): v for k, v in meta["start_pose"].items()}
        self.motor = meta["motor"]
        self.joint = self.motor - 1
        self.angles = counts_to_sim_angles(self.pose)
        self.zero = self.angles[self.joint] - self.pose[self.motor] * COUNTS_TO_RAD
        held = meta.get("held_pose", self.pose)
        self.goal = counts_to_sim_angles({int(k): v for k, v in held.items()})
        self.load = JointLoad.from_pose(self.pose, self.motor)
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.model.opt.timestep = DT
        self.servos = ArmServos(self.model, range(6), 32)
        self.data = mujoco.MjData(self.model)

    def reset(self, x0, previous_goal):
        self.state = (x0, 0.0)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.angles
        self.data.qpos[self.joint] = self.zero + x0 * COUNTS_TO_RAD
        self.goal[self.joint] = self.zero + previous_goal * COUNTS_TO_RAD
        self.servos.reset(self.goal)
        mujoco.mj_forward(self.model, self.data)

    def interval(self, p, before, after, duration):
        times, reference, v = simulate_hold(self.load, p, before, after, *self.state, duration)
        self.state = (reference[-1], v)
        return times, self.plant_interval(p, after, times) - reference

    def plant_interval(self, p, goal_count, times):
        """Advance only the MuJoCo plant on the 1 ms grid and return absolute counts."""
        self.goal[self.joint] = self.zero + goal_count * COUNTS_TO_RAD
        self.servos.p_gain[self.joint] = p
        angles = np.empty_like(times)
        angles[0] = self.data.qpos[self.joint]
        for i in range(1, len(times)):
            self.servos.update_pose(self.model, self.data)
            self.data.ctrl[self.servos.actuators] = self.servos.torque(
                self.goal, self.data.qpos, self.data.qvel)
            mujoco.mj_step(self.model, self.data)
            angles[i] = self.data.qpos[self.joint]
        return (angles - self.zero) / COUNTS_TO_RAD


def validate(data_root):
    rows = []
    for folder, amplitudes in FOLDERS.items():
        session = None
        for p in (16, 32):
            for amp in amplitudes:
                suffix = "" if folder == "exp1" else f"_A{amp}"
                meta, segments = read_run(data_root / folder / f"pan_step_real_P{p}{suffix}.json")
                first = segments[0].before
                if (meta["p_gain"], segments[0].after - first) != (p, amp):
                    raise ValueError(f"Unexpected command in {folder}, P={p}, amplitude={amp}")
                edges = Replay(meta)
                if session is None:
                    session = Replay(meta)
                    session.reset(session.pose[session.motor], first)
                elif session.pose != edges.pose or session.motor != edges.motor:
                    raise ValueError(f"Pose or motor changed during {folder}")
                # Full-protocol comparison carries both models through every edge
                # and gain change without feeding either one a measured position.
                session.interval(p, first, first, GAIN_SETTLE + HOLD)
                edge_errors, session_errors = [], []
                for s, duration in zip(segments, (UP, BACK)):
                    t, delta = session.interval(p, s.before, s.after, duration)
                    session_errors.append(np.interp(s.t, t, delta))
                    # The second comparison uses the development convention:
                    # same observed pre-edge state, reset independently at each edge.
                    edges.reset(s.x0, s.before)
                    t, delta = edges.interval(p, s.before, s.after, WINDOW)
                    edge_errors.append(np.interp(s.t, t, delta))
                rows.append((folder, p, amp, rmse(edge_errors), rmse(session_errors)))
    return rows


def main():
    rows = validate(DATA_ROOT)
    print("dataset                P  size   edge reset  continuous   (counts RMSE)")
    for label, p, amp, edge, continuous in rows:
        print(f"{label:20} {p:3} {amp:5} {edge:11.4f} {continuous:11.4f}")
    scores = np.array([r[3:] for r in rows])
    print("Means", scores.mean(axis=0).round(4), "maxima", scores.max(axis=0).round(4))
    if not np.all(scores <= PARITY_LIMIT):
        raise SystemExit("At least one run exceeded the model parity limit")


if __name__ == "__main__":
    main()
