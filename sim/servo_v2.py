"""Six-joint MuJoCo torque controller for the frozen STS3215 v2 model.

Goals, reference positions and velocities are in rad and rad/s. Call reset with
the previous command at episode start. For each physics tick call update_pose,
write torque(...) to data.ctrl[servos.actuators], then call mujoco.mj_step.
Use implicitfast at 1 ms for parity with the stand-alone model.
"""

import mujoco
import numpy as np

from sim.fitted_servo import COUNTS_TO_RAD
from sim.servo_model_v2 import FITTED


class ArmServos:
    """One profiled reference and one torque actuator per selected SO-101 hinge."""

    def __init__(self, model, joints, p_gain, params=FITTED):
        self.joints = np.asarray(list(joints), dtype=int)
        self.dofs = model.jnt_dofadr[self.joints]
        self.qpos_indices = model.jnt_qposadr[self.joints]
        self.actuators = np.array([model.actuator(model.joint(j).name).id for j in self.joints])
        self.p_gain = np.broadcast_to(p_gain, self.joints.shape).astype(float).copy()
        self.params = params
        self.friction_scale = np.ones(len(self.joints))
        self.acceleration = params.acceleration * COUNTS_TO_RAD
        self.dt = model.opt.timestep
        self.reference = None
        # Unit-gain torque motors. MuJoCo supplies gravity, linkage dynamics,
        # joint limits, contacts and the bounded friction constraint.
        model.actuator_gainprm[self.actuators] = 0
        model.actuator_gainprm[self.actuators, 0] = 1
        model.actuator_biasprm[self.actuators] = 0
        model.actuator_ctrllimited[self.actuators] = False
        model.actuator_forcelimited[self.actuators] = False
        # Put backward-Euler damping inside the mass seen by the friction
        # solver: (M+hB) Δv = h (spring + gravity - B v + friction).
        # This replaces the stock rotor armature with a numerical diagonal hB.
        # torque() supplies -B v. The two terms together give -B v_next.
        model.dof_armature[self.dofs] = self.dt * params.damping
        model.dof_damping[self.dofs] = 0
        model.dof_frictionloss[self.dofs] = params.friction
        # Project onto the dry-friction bounds each tick. Use the shortest
        # positive solref supported by MuJoCo and nearly rigid impedance.
        model.opt.solver = mujoco.mjtSolver.mjSOL_PGS
        model.dof_solref[self.dofs] = (2 * self.dt, 1)
        model.dof_solimp[self.dofs, :2] = 0.9999
        self._static = mujoco.MjData(model)
        mujoco.mj_setConst(model, self._static)
        self._bias = np.empty(model.nv)

    def reset(self, goal_rad):
        """Start a fresh reference at a stationary commanded goal."""
        self.reference = np.broadcast_to(goal_rad, self.joints.shape).astype(float).copy()
        self.speed = np.zeros_like(self.reference)

    def update_pose(self, model, data):
        """Update load-dependent friction from gravity alone at the current pose."""
        self._static.qpos[:] = data.qpos
        mujoco.mj_kinematics(model, self._static)
        mujoco.mj_comPos(model, self._static)
        # The scratch data has zero velocity. Live qfrc_bias also includes
        # velocity-dependent forces and can still describe the previous tick.
        mujoco.mj_rne(model, self._static, 0, self._bias)
        load = np.abs(self._bias[self.dofs])
        model.dof_frictionloss[self.dofs] = self.friction_scale * (
            self.params.friction + self.params.load_friction * load)

    def _advance_reference(self, goal):
        # Time-optimal acceleration then braking, starting with the current
        # reference speed. A new command can arrive in either phase.
        r, v, a = self.reference, self.speed, self.acceleration
        distance = goal - r
        direction = np.where(distance >= v * np.abs(v) / (2 * a), 1.0, -1.0)
        peak = np.sqrt(np.maximum(0, a * direction * distance + 0.5 * v**2))
        accelerate = np.maximum(0, (peak - direction * v) / a)
        brake = peak / a
        t1 = np.minimum(self.dt, accelerate)
        t2 = np.minimum(self.dt - t1, brake)
        acc = direction * a
        r += v * t1 + 0.5 * acc * t1**2
        v += acc * t1
        r += v * t2 - 0.5 * acc * t2**2
        v -= acc * t2
        arrived = self.dt >= accelerate + brake
        r[arrived] = goal[arrived]
        v[arrived] = 0

    def torque(self, goal_rad, q_rad, v_rad):
        """Compute this tick's torque, then advance the reference one tick."""
        if self.reference is None:
            self.reset(q_rad)
        torque = self.params.stiffness * (self.p_gain / 16) * (self.reference - q_rad)
        self._advance_reference(np.broadcast_to(goal_rad, self.joints.shape))
        return torque - self.params.damping * np.asarray(v_rad)
