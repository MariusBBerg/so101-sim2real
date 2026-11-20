"""Sim stress-test of the GPU-trained cup-throw policies (policies/gpu_throw/seed{0,1,2}.npz).

Tests unrandomized sim-to-real gaps listed in notes/throw_sim_to_real_gaps.md inside the
reference CPU fine-cup ThrowEnv (v4) without modifying sim/. Uses 100 deterministic targets
uniform over config.THROW_RL_TARGET_X (27-39 cm from the base edge), disjoint from the
frozen B2 gate list (notes/gpu_throw_gate_targets.json).

Run:  .venv/bin/python -m experiments.throw.stress_test_gpu
Output: outputs/throw_gpu_stress_test.json
"""

import dataclasses
import json
import multiprocessing as mp
import time
import warnings

import mujoco
import numpy as np

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from sim.arm import COUNTS_TO_RAD
from sim.servo_model_v2 import FITTED
from sim.throw_env import (
    CHECK_EVERY,
    MOUNT_MARGIN_IN_CUP_M,
    MOUNT_MARGIN_M,
    PHYSICS_PER_CONTROL,
    RELEASE_MS,
    SEAT_JITTER_M,
    SEATED_RADIUS_M,
    SEATS,
    ThrowEnv,
)
from sim.throw_frame import to_ruler
from sim.throw_tray import arm_clear, rim_clearance

warnings.filterwarnings("ignore", message=".*coplanar face.*")

STRESS_SEED = 700_000
N_TARGETS = 100
WORKERS = 11
SAFETY = ("clearance", "tray_clearance", "near_mount", "touched_arm")
EDGE = config.THROW_F3_EDGE_X
OUT_PATH = config.ROOT / "outputs" / "throw_gpu_stress_test.json"


# Each condition runs on top of standard ThrowEnv(seat="cup", randomize=True, cup_collision="fine").
CONDITIONS = (
    ("baseline", {}),
    ("delay_10ms", {"delay_ms": 10}),
    ("delay_20ms", {"delay_ms": 20}),
    ("qvel_sts3215", {"qvel_mode": "sts3215"}),
    ("qvel_fd_33ms", {"qvel_mode": "fd_33ms"}),
    ("qvel_zero", {"qvel_mode": "zero"}),
    ("stiffness_0.85", {"stiffness_scale": 0.85}),
    ("stiffness_1.15", {"stiffness_scale": 1.15}),
    ("accel_0.85", {"accel_scale": 0.85}),
    ("accel_1.15", {"accel_scale": 1.15}),
    ("cup_pitch_+2deg", {"cup_pitch_deg": +2.0}),
    ("cup_pitch_-2deg", {"cup_pitch_deg": -2.0}),
    ("cup_roll_2deg", {"cup_roll_deg": 2.0}),
    ("cup_friction_0.4", {"cup_friction_scale": 0.4}),
    ("cup_friction_2.5", {"cup_friction_scale": 2.5}),
    ("ball_mass_0.85", {"ball_mass_scale": 0.85}),
    ("ball_mass_1.15", {"ball_mass_scale": 1.15}),
    ("combined_realistic", {
        "delay_range_ms": (4, 12),
        "qvel_mode": "sts3215",
        "stiffness_range": (0.90, 1.10),
        "cup_pitch_choices_deg": (-1.5, -0.75, 0.0, 0.75, 1.5),
    }),
    ("combined_fd_vel", {
        "delay_range_ms": (4, 12),
        "qvel_mode": "fd_33ms",
        "stiffness_range": (0.90, 1.10),
        "cup_pitch_choices_deg": (-1.5, -0.75, 0.0, 0.75, 1.5),
    }),
)


def stress_episodes():
    rng = np.random.default_rng(STRESS_SEED)
    lo, hi = config.THROW_RL_TARGET_X
    targets = rng.uniform(lo, hi, N_TARGETS)
    return [(STRESS_SEED + i, float(t)) for i, t in enumerate(targets)]


def _rotate_cup(model, base_quat, pitch_deg=0.0, roll_deg=0.0):
    """Compose local-frame pitch (about y_cup) and roll (about x_cup) onto base_quat."""
    q = base_quat.copy()
    if pitch_deg:
        dq = np.array([np.cos(np.deg2rad(pitch_deg) / 2), 0.0, np.sin(np.deg2rad(pitch_deg) / 2), 0.0])
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, dq)
        q = out
    if roll_deg:
        dq = np.array([np.cos(np.deg2rad(roll_deg) / 2), np.sin(np.deg2rad(roll_deg) / 2), 0.0, 0.0])
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, dq)
        q = out
    model.body_quat[model.body("throw_cup").id] = q


class StressThrowEnv(ThrowEnv):
    """ThrowEnv subclass injecting unrandomized sim-to-real perturbations cleanly."""

    def __init__(self, cfg):
        self.cfg = dict(cfg)
        super().__init__(seat="cup", randomize=True, cup_collision="fine")
        m = self.model
        self.cup_id = m.body("throw_cup").id
        self.base_cup_quat = m.body_quat[self.cup_id].copy()

        # Optional ball mass perturbation (applied once per env).
        if "ball_mass_scale" in self.cfg:
            s = float(self.cfg["ball_mass_scale"])
            m.body_mass[self.sim.ball_body] *= s
            m.body_inertia[self.sim.ball_body] *= s
            mujoco.mj_setConst(m, self.data)

        # Pre-seat states for tilted cup configurations so reset() stays fast and exact.
        pitch_choices = self.cfg.get("cup_pitch_choices_deg")
        fixed_pitch = float(self.cfg.get("cup_pitch_deg", 0.0))
        fixed_roll = float(self.cfg.get("cup_roll_deg", 0.0))
        self.tilt_table = None
        if pitch_choices is not None:
            self.tilt_table = []
            for p_deg in pitch_choices:
                _rotate_cup(m, self.base_cup_quat, pitch_deg=p_deg, roll_deg=fixed_roll)
                seats, rests = self._seat_states()
                self.tilt_table.append((p_deg, m.body_quat[self.cup_id].copy(), seats, rests))
            m.body_quat[self.cup_id] = self.base_cup_quat
        elif fixed_pitch or fixed_roll:
            _rotate_cup(m, self.base_cup_quat, pitch_deg=fixed_pitch, roll_deg=fixed_roll)
            self.seated, self.rests = self._seat_states()

        self._prev_command = None
        self._step_delay_ms = 0
        self._q_hist = []
        self._sts_phase_ms = 0
        self._sts_vel = np.zeros(3)
        self._prev_obs_q = None
        self._fd_vel = np.zeros(3)

    def _seat_states(self):
        rng = np.random.default_rng(0)
        shifts = [None] + [rng.uniform(-SEAT_JITTER_M, SEAT_JITTER_M, 3) for _ in range(SEATS - 1)]
        seated, rests = [], []
        for shift in shifts:
            r = self.sim.seat_cup(self.start, place_shift=shift)
            if r["ok"]:
                state = mujoco.MjData(self.model)
                mujoco.mj_copyData(state, self.model, self.data)
                seated.append(state)
                rests.append(self._ball_in_gripper())
        if not seated:
            raise RuntimeError("ball not held in tilted cup at the start pose")
        return seated, rests

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        m, d = self.model, self.data

        # Extra RNG stream derived from episode seed so base randomization draws stay identical.
        extra_rng = np.random.default_rng(int(seed) + 123_456 if seed is not None else 0)

        # If multi-tilt table is used, pick a tilt and copy a matching pre-seated state.
        if self.tilt_table is not None:
            idx = int(extra_rng.integers(len(self.tilt_table)))
            _, quat, seats, rests = self.tilt_table[idx]
            m.body_quat[self.cup_id] = quat
            seat = int(extra_rng.integers(len(seats)))
            mujoco.mj_copyData(d, m, seats[seat])
            self.rest = rests[seat]

        # Override specific servo / contact factors when requested.
        params = self.servos.params
        if "accel_scale" in self.cfg:
            params = dataclasses.replace(params, acceleration=FITTED.acceleration * float(self.cfg["accel_scale"]))
        if "stiffness_scale" in self.cfg:
            params = dataclasses.replace(params, stiffness=FITTED.stiffness * float(self.cfg["stiffness_scale"]))
        elif "stiffness_range" in self.cfg:
            lo, hi = self.cfg["stiffness_range"]
            params = dataclasses.replace(params, stiffness=FITTED.stiffness * float(extra_rng.uniform(lo, hi)))
        self.servos.params = params
        self.servos.acceleration = params.acceleration * COUNTS_TO_RAD

        if "cup_friction_scale" in self.cfg:
            m.geom_friction[:, 0] = self.base_friction
            m.geom_friction[self.gripper_geoms, 0] *= float(self.cfg["cup_friction_scale"])

        if "delay_ms" in self.cfg:
            self._ep_delay_ms = int(self.cfg["delay_ms"])
        elif "delay_range_ms" in self.cfg:
            lo, hi = self.cfg["delay_range_ms"]
            self._ep_delay_ms = int(extra_rng.integers(lo, hi + 1))
        else:
            self._ep_delay_ms = 0

        self._prev_command = self.command.copy()
        self._step_delay_ms = 0
        self._q_hist = [d.qpos[1:4].copy()] * 25
        self._sts_phase_ms = int(extra_rng.integers(0, 20))
        self._sts_vel = np.zeros(3)
        self._prev_obs_q = obs[1:4].astype(np.float64)
        self._fd_vel = np.zeros(3)

        if self.cfg.get("qvel_mode"):
            obs = obs.copy()
            obs[6:9] = 0.0
        return obs, info

    def step(self, action):
        self._prev_command = self.command.copy()
        self._step_delay_ms = self._ep_delay_ms if self.step_count < self.steps else 0
        return super().step(action)

    def _physics(self, n):
        """Identical to ThrowEnv._physics, adding command delay and 1 ms qpos history."""
        sim, d = self.sim, self.data
        for k in range(n):
            cmd = self._prev_command if k < self._step_delay_ms else self.command
            sim._step(self.servos, cmd)
            self._q_hist.append(d.qpos[1:4].copy())
            if len(self._q_hist) > 45:
                self._q_hist.pop(0)
            touching = sim._ball_contacts()
            if touching & self.not_jaws:
                return "touched_arm"
            if k % CHECK_EVERY == 0:
                failure = arm_clear(sim.clearance, d)
                if failure:
                    return failure
            margin = MOUNT_MARGIN_IN_CUP_M if self._seated(touching) else MOUNT_MARGIN_M
            if sim.mount_distance() < margin:
                return "near_mount"
            self.tick += 1
            if (self.tick + self._sts_phase_ms) % 20 == 0:
                # STS3215 PRESENT_SPEED: 20 ms window updated every 20 ms, quantized to 50 counts/s.
                q_now = self._q_hist[-1]
                q_prev = self._q_hist[-21]
                v_counts_s = (q_now - q_prev) / COUNTS_TO_RAD / 0.020
                self._sts_vel = (np.round(v_counts_s / 50.0) * 50.0) * COUNTS_TO_RAD
            if self.seat == "cup" and not self.released:
                if self._seated(touching):
                    self.left_seat = self.left_seat_tick = None
                elif self.left_seat is None and \
                        np.linalg.norm(self._ball_in_gripper() - self.rest) > SEATED_RADIUS_M:
                    self.left_seat = (d.xpos[sim.ball_body].copy(), d.qvel[sim.ball_v:sim.ball_v + 3].copy())
                    self.left_seat_tick = self.tick
            on_support = not sim.jaw_bodies.isdisjoint(touching)
            if on_support:
                if self.released:
                    return "recaught"
                self.supported_once = True
                self.off_support_ms = 0
                self.support_tick = self.tick
                self.release_pos = d.xpos[sim.ball_body].copy()
            elif self.supported_once:
                self.off_support_ms += 1
                if not self.released and self.off_support_ms >= RELEASE_MS:
                    v = d.qvel[sim.ball_v:sim.ball_v + 3]
                    self.release_vel = v - np.array([0.0, 0.0, -9.81]) * (self.off_support_ms * 1e-3)
                    self.released = True
            if self.released:
                ball = d.xpos[sim.ball_body]
                x, y = to_ruler(ball[:2])
                if rim_clearance(x, y, ball[2]) < 0:
                    return "hit_tray"
            if sim._touches_table():
                return "landed" if self.released else "dropped_on_table"
        return None

    def _observation(self):
        obs = super()._observation()
        mode = self.cfg.get("qvel_mode")
        if not mode:
            return obs
        q_obs = obs[1:4].astype(np.float64)
        if mode == "sts3215":
            obs[6:9] = (self._sts_vel * 0.1).astype(np.float32)
        elif mode == "fd_33ms":
            if self._prev_obs_q is None:
                v = np.zeros(3)
            else:
                v = (q_obs - self._prev_obs_q) / (PHYSICS_PER_CONTROL * 1e-3)
            self._prev_obs_q = q_obs.copy()
            obs[6:9] = (v * 0.1).astype(np.float32)
        elif mode == "zero":
            obs[6:9] = 0.0
        else:
            raise ValueError(f"unknown qvel_mode {mode!r}")
        return obs


def _worker(args):
    cond_name, cfg, seed_paths, episodes = args
    policies = {s: NumpyPolicy(p) for s, p in seed_paths}
    env = StressThrowEnv(cfg)
    rows = []
    for p_seed, policy in policies.items():
        for ep_seed, target in episodes:
            obs, _ = env.reset(seed=ep_seed, options={"target_x": target})
            done = False
            while not done:
                action = np.append(np.clip(policy.mean(obs), -1, 1), 0.0)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            rows.append({
                "policy_seed": p_seed,
                "ep_seed": ep_seed,
                "target_x": target,
                "outcome": info["outcome"],
                "distance": float(info["distance"]) if "distance" in info else None,
                "landing_x": float(info["landing"][0]) if "landing" in info else None,
                "landing_y": float(info["landing"][1]) if "landing" in info else None,
            })
    return cond_name, rows


def summarize(rows):
    n = len(rows)
    throws = [r for r in rows if r["outcome"] == "landed"]
    within_3 = sum(r["outcome"] == "landed" and r["distance"] <= 0.03 for r in rows)
    within_5 = sum(r["outcome"] == "landed" and r["distance"] <= 0.05 for r in rows)
    safety = sum(r["outcome"] in SAFETY for r in rows)
    med_err = float(np.median([r["distance"] for r in throws]) * 100) if throws else float("nan")
    p90_err = float(np.percentile([r["distance"] for r in throws], 90) * 100) if throws else float("nan")
    bias_x = float(np.median([r["landing_x"] - r["target_x"] for r in throws]) * 100) if throws else float("nan")
    bias_y = float(np.median([r["landing_y"] for r in throws]) * 100) if throws else float("nan")
    slope = float(np.polyfit([r["target_x"] for r in throws], [r["landing_x"] for r in throws], 1)[0]) \
        if len(throws) > 2 else float("nan")
    outcomes = {o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})}
    return {
        "episodes": n,
        "throw_pct": 100.0 * len(throws) / n,
        "within_3cm_pct": 100.0 * within_3 / n,
        "within_5cm_pct": 100.0 * within_5 / n,
        "median_err_cm": med_err,
        "p90_err_cm": p90_err,
        "bias_x_cm": bias_x,
        "bias_y_cm": bias_y,
        "slope": slope,
        "safety_fail_pct": 100.0 * safety / n,
        "outcomes": outcomes,
    }


def main():
    t0 = time.monotonic()
    episodes = stress_episodes()
    seed_paths = [(s, str(config.GPU_THROW_POLICY_DIR / f"seed{s}.npz")) for s in config.GPU_THROW_SEEDS]

    # Parallelize across conditions (and split across workers).
    tasks = []
    for name, cfg in CONDITIONS:
        # Split 100 episodes across 2 chunks per condition so all 11 cores stay busy.
        tasks.append((name, cfg, seed_paths, episodes[:N_TARGETS // 2]))
        tasks.append((name, cfg, seed_paths, episodes[N_TARGETS // 2:]))

    grouped = {name: [] for name, _ in CONDITIONS}
    with mp.Pool(WORKERS) as pool:
        for name, rows in pool.imap_unordered(_worker, tasks):
            grouped[name].extend(rows)

    results = {}
    hdr = (f"{'condition':<20} {'throw%':>6} {'<=3cm':>6} {'<=5cm':>6} {'med_cm':>6} "
           f"{'p90_cm':>6} {'bias_x':>7} {'slope':>6} {'safe%':>6}  outcomes")
    print(hdr)
    print("-" * len(hdr))
    for name, cfg in CONDITIONS:
        rows = grouped[name]
        agg = summarize(rows)
        per_seed = {str(s): summarize([r for r in rows if r["policy_seed"] == s]) for s in config.GPU_THROW_SEEDS}
        results[name] = {"config": cfg, "all": agg, "per_seed": per_seed}
        non_land = {k: v for k, v in agg["outcomes"].items() if k != "landed"}
        print(f"{name:<20} {agg['throw_pct']:6.1f} {agg['within_3cm_pct']:6.1f} {agg['within_5cm_pct']:6.1f} "
              f"{agg['median_err_cm']:6.2f} {agg['p90_err_cm']:6.2f} {agg['bias_x_cm']:+7.2f} "
              f"{agg['slope']:6.2f} {agg['safety_fail_pct']:6.1f}  {non_land}")

    print("\nPer-seed comparison on combined_realistic (<=3cm% / med_cm / safe% / throws%):")
    for s in config.GPU_THROW_SEEDS:
        ps = results["combined_realistic"]["per_seed"][str(s)]
        print(f"  seed {s}: <=3cm {ps['within_3cm_pct']:5.1f}% | <=5cm {ps['within_5cm_pct']:5.1f}% | "
              f"med {ps['median_err_cm']:.2f} cm | bias {ps['bias_x_cm']:+.2f} cm | "
              f"slope {ps['slope']:.2f} | throws {ps['throw_pct']:.1f}% | safe {ps['safety_fail_pct']:.1f}%")

    elapsed = time.monotonic() - t0
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "stress_seed": STRESS_SEED,
        "n_targets": N_TARGETS,
        "elapsed_s": elapsed,
        "results": results,
    }, indent=1))
    print(f"\nDone in {elapsed:.1f}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
