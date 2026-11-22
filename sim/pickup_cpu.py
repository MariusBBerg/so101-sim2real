"""Step 5 pickup episode on NATIVE MuJoCo (CPU): the physics of experiments/pickup/teacher_cpu.py as a steppable env,
for the teacher, the DAgger expert and the student's rollouts (Step 5c). Sim only.

Moved verbatim out of teacher_cpu.run_episode (2026-11-22; the teacher's 64 episodes reproduce per episode). Same
model as there: sim/pickup_model.py (fine cup by default, the pickup table proxies / jaw pairs), servo v2 on all six
joints (sim/servo_v2.ArmServos, PGS solver), the torque clip and the command latency, the safety screen's pickup rule
on every goal (sim/pickup_safety.py; a refused goal is held, a gripper-only move tried), the 47-value observation and
the success / knock-away rules of sim/pickup_env_mjx.py.

State the two views of the arm apart:
- data.qpos: the PHYSICAL plant (the hidden lift sag applied). Render this (sim/pickup_scene.set_state).
- encoders(): what the real encoders would read (sag removed, per-step noise). Give this to a policy / student.

Episode draws (`draw`) and constants (`const`) come from PickupMJX.sample_episode / teacher_cpu.make_job_data.
"""

import math

import mujoco
import numpy as np

from sim.arm import COUNTS_TO_RAD
from sim.pickup_env_mjx import (BALL_NOISE_M, BALL_VEL_NOISE, IN_CUP_ABOVE_M, IN_CUP_BELOW_M, IN_CUP_MAX_TILT_DEG,
                                IN_CUP_RADIAL_M, KNOCKED_AWAY_M, NEAR_MIN_HEIGHT_M, NEAR_SEAT_M, OBS_NOISE_COUNTS,
                                SUCCESS_GRIPPER_MIN, SUCCESS_HEIGHT_M, SUCCESS_STEPS, SUCCESS_TILT_DEG)
from sim.pickup_model import pickup_spec, set_pickup_contacts, widen_to_calibration
from sim.pickup_safety import screen_pose
from sim.servo_v2 import ArmServos
from sim.throw_cup import CUP_BODY
from sim.throw_model import BALL_RADIUS, counts_to_angles

SUBSTEPS = 33                   # 1 ms physics steps per 30 Hz control step


def counts_to_q(counts, lift_offset):
    """Joint angles (rad) for encoder counts (calibrated mapping), the hidden lift offset added to the lift."""
    q = counts_to_angles({m + 1: float(c) for m, c in enumerate(counts)}, calibrated=True)
    q[1] += lift_offset
    return q


def unsafe(goal):
    problems, _ = screen_pose({m + 1: int(round(c)) for m, c in enumerate(goal)}, "pickup")
    return bool(problems)


class PickupCPU:
    def __init__(self, const, cup="fine"):
        model = widen_to_calibration(set_pickup_contacts(pickup_spec(0.001, cup_collision=cup).compile()))
        self.servos = ArmServos(model, range(6), 32)                 # sets the PGS solver, as the CPU reference envs
        model.geom_friction[model.geom("table").id] = [0.05, 0.0001, 1e-6]   # as the MJX env: the ball's row wins
        grip = {model.body(n).id for n in ("gripper", "moving_jaw_so101_v1", "camera_mount", CUP_BODY)}
        self.model, self.const = model, const
        self.base_friction = model.geom_friction.copy()
        self.jaw_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in grip]
        self.cup = model.body(CUP_BODY).id
        self.ball = model.body("ball").id
        self.tip = model.geom("moving_jaw_sph_tip1").id
        self.ball_q = model.jnt_qposadr[model.joint("ball").id]
        self.ball_v = model.jnt_dofadr[model.joint("ball").id]
        self.ball_geom = model.geom("ball").id
        rot, axis = const["rot"], const["axis"]
        self.rot, self.axis = rot, axis
        self.to_ruler = lambda xy: (xy - axis) @ rot.T + axis

    def reset(self, draw, seed):
        """Start one episode from a draw (start pose, ball, randomization). Returns nothing; see the attributes."""
        e, c, m = draw, self.const, self.model
        self.draw = e
        self.rng = np.random.default_rng(seed)
        m.geom_friction[:] = self.base_friction
        m.geom_friction[self.jaw_geoms, 0] *= float(e["jaw_friction"])
        m.geom_friction[self.ball_geom, [0, 2]] = [float(e["ball_slide"]), float(e["ball_roll"])]
        self.data, self.kin = mujoco.MjData(m), mujoco.MjData(m)
        d = self.data
        self.lift = float(e["lift_offset"])
        q = counts_to_q(e["start"], self.lift)
        d.qpos[:6] = q
        d.qpos[self.ball_q:self.ball_q + 3] = [*e["ball_xy"], BALL_RADIUS + 5e-4]
        d.qpos[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        servos = self.servos
        servos.reset(q)
        servos.friction_scale = np.asarray(e["joint_friction"], float)
        servos.acceleration = servos.params.acceleration * COUNTS_TO_RAD * float(e["acceleration"])
        self.tau_max = c["torque_max"] * float(e["torque_scale"])
        self.delay = int(e["delay_ticks"])
        self.ball0 = d.xpos[self.ball][:2].copy()
        # The seen ball at the start (world frame): the true start + the episode's observation bias.
        self.seen0 = (self.to_ruler(self.ball0) + e["ball_bias"] - self.axis) @ self.rot + self.axis
        self.goal, self.command, self.prev_action = np.asarray(e["start"], float), q.copy(), np.zeros(6)
        self.held, self.knocked = 0, False

    def encoders(self):
        """Joint angles as the encoders read them (rad): the physical angles minus the hidden lift sag, + noise."""
        enc = self.data.qpos[:6].copy()
        enc[1] -= self.lift
        return enc + self.rng.normal(size=6) * OBS_NOISE_COUNTS * COUNTS_TO_RAD

    def observe(self, clock):
        """The teacher policy's 47-value observation (privileged: the seen ball). clock = steps since the handoff /
        the policy's horizon (run 8 policy)."""
        d, m, kin, c = self.data, self.model, self.kin, self.const
        rot, axis = self.rot, self.axis
        enc = self.encoders()
        ball = d.xpos[self.ball]
        seen = np.r_[self.to_ruler(ball[:2]) - axis + self.draw["ball_bias"], ball[2]] + self.rng.normal(size=3) * BALL_NOISE_M
        v = d.qvel[self.ball_v:self.ball_v + 3]
        v_seen = np.r_[v[:2] @ rot.T, v[2]] + self.rng.normal(size=3) * BALL_VEL_NOISE
        if self.frozen_ball:                # the typed start: what a real run without ball tracking would give
            seen = np.r_[self.to_ruler(self.ball0) - axis + self.draw["ball_bias"], BALL_RADIUS]
            v_seen = np.zeros(3)
        kin.qpos[:] = d.qpos
        kin.qpos[:6] = enc
        mujoco.mj_kinematics(m, kin)
        cr = kin.xmat[self.cup].reshape(3, 3)
        seat = kin.xpos[self.cup] + cr @ c["rest"]
        ball_world = np.r_[(seen[:2] + axis - axis) @ rot + axis, seen[2]]
        tip = kin.geom_xpos[self.tip]
        return np.r_[enc, d.qvel[:6] * 0.1, (self.goal - 2048) / 1000, seen, v_seen * 0.5, self.prev_action, 1.0, clock,
                     cr.T @ (ball_world - seat) * 10, cr.T @ (ball_world - tip) * 10, cr[:, 2], counts_to_q(self.goal, 0.0) - enc]

    frozen_ball = False
    end_on_knock = True             # False: a pushed ball can be re-approached (the DAgger expert's recovery tests)

    def step(self, action):
        """Apply one 30 Hz action (6 goal deltas in units of max_delta; screened), run the physics. Returns
        "success", "knocked_away" or None (the outcome rules of sim/pickup_env_mjx.py)."""
        c, m, d, servos = self.const, self.model, self.data, self.servos
        proposed = np.clip(self.goal + action * c["max_delta"], c["low"], c["high"])
        if unsafe(proposed):
            grip_only = self.goal.copy()
            grip_only[5] = proposed[5]
            if not unsafe(grip_only):
                self.goal = grip_only
        else:
            self.goal = proposed
        new_command = counts_to_q(np.round(self.goal), self.lift)
        for k in range(SUBSTEPS):
            cmd = self.command if k < self.delay else new_command
            servos.update_pose(m, d)
            torque = np.clip(servos.torque(cmd, d.qpos[:6], d.qvel[:6]), -self.tau_max, self.tau_max)
            d.ctrl[servos.actuators] = torque
            mujoco.mj_step(m, d)
        self.command, self.prev_action = new_command, action
        return self.outcome()

    def ball_in_cup(self):
        """(in_cup, near, tilt deg, ball height above the table m) by the env's rules."""
        c, d = self.const, self.data
        cr = d.xmat[self.cup].reshape(3, 3)
        ball = d.xpos[self.ball]
        rel = cr.T @ (ball - d.xpos[self.cup]) - c["rest"]
        tilt = math.degrees(math.acos(np.clip(cr[2, 2], -1, 1)))
        height = ball[2] - BALL_RADIUS
        in_cup = (math.hypot(rel[0], rel[1]) < IN_CUP_RADIAL_M and -IN_CUP_BELOW_M < rel[2] < IN_CUP_ABOVE_M
                  and tilt < IN_CUP_MAX_TILT_DEG)
        near = np.linalg.norm(rel) < NEAR_SEAT_M and height > NEAR_MIN_HEIGHT_M
        return in_cup, near, tilt, height

    def outcome(self):
        d = self.data
        in_cup, near, tilt, height = self.ball_in_cup()
        ok = in_cup and height >= SUCCESS_HEIGHT_M and tilt <= SUCCESS_TILT_DEG and self.goal[5] >= SUCCESS_GRIPPER_MIN
        self.held = self.held + 1 if ok else 0
        if self.held >= SUCCESS_STEPS:
            return "success"
        if not (in_cup or near) and np.linalg.norm(d.xpos[self.ball][:2] - self.ball0) > KNOCKED_AWAY_M:
            self.knocked = True
            if self.end_on_knock:
                return "knocked_away"
        return None
