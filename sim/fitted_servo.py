"""The fitted STS3215 servo model (experiments/servo_model.py) inside MuJoCo.

Replaces one joint's stock Menagerie position actuator with a pure torque motor,
driven by the fitted firmware model:

    torque        = I_eff * clip(k*P*error - kd*speed, -U, U)   (error seen after `delay`)
    joint damping = I_eff * c
    frictionloss  = I_eff * f

The fit only identifies acceleration-level quantities (counts/s^2). Converting to torque
with MuJoCo's inertia assumes the motor produces a fixed TORQUE, so the model should
transfer to other arm poses. That is a hypothesis to test.
"""

import json
import math

import mujoco
import numpy as np

import config

MODEL_PATH = config.ROOT / "sim" / "robotstudio_so101" / "so101.xml"
PARAMS_PATH = config.ROOT / "sim" / "servo_params.json"  # written by experiments/servo_model.py
COUNTS_TO_RAD = 2 * math.pi / 4096
STALL_TORQUE = 2.94  # N*m, the force limit Menagerie uses for the STS3215
# Friction constraint stiffness (time constant s, damping ratio). MuJoCo's default 0.02 s
# lets the joint creep under sub-friction forces (stops ~35% too close to the goal).
# Chosen on the fit steps only (LAB_NOTES exp 5); plateau from ~0.005 s. Keep >= 2x timestep.
FRICTION_SOLREF = (0.005, 1.0)


def load_params():
    return json.loads(PARAMS_PATH.read_text())


def effective_inertia(model, data, joint):
    """Diagonal of the joint-space mass matrix, including rotor armature. Pose dependent."""
    mujoco.mj_forward(model, data)
    full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, full)  # MuJoCo 4 signature: (model, data, dst)
    return full[joint, joint]


class FittedServo:
    """Torque controller for one joint, called once per MuJoCo step."""

    def __init__(self, model, data, joint, p_gain, params):
        self.joint = joint
        self.p_gain = p_gain
        self.p = params
        self.inertia = effective_inertia(model, data, joint)

        # Turn the stock position actuator into a pure motor: force = ctrl.
        model.actuator_gainprm[joint, :] = 0
        model.actuator_gainprm[joint, 0] = 1.0
        model.actuator_biasprm[joint, :] = 0
        model.actuator_ctrllimited[joint] = 0
        model.actuator_forcelimited[joint] = 0
        # Damping and friction move from "per unit inertia" to physical units.
        dof = model.jnt_dofadr[joint]
        model.dof_damping[dof] = self.inertia * params["c"]
        model.dof_frictionloss[dof] = self.inertia * params["f"] * COUNTS_TO_RAD
        model.dof_solref[dof] = FRICTION_SOLREF

    def peak_torque(self):
        return self.inertia * self.p["U"] * COUNTS_TO_RAD

    def torque(self, goal_rad, q_rad, v_rad):
        """Goal must already be delayed by params['delay_s'] by the caller."""
        error_counts = (goal_rad - q_rad) / COUNTS_TO_RAD
        speed_counts = v_rad / COUNTS_TO_RAD
        drive = self.p["k"] * self.p_gain * error_counts - self.p["kd"] * speed_counts
        drive = max(-self.p["U"], min(self.p["U"], drive))
        return self.inertia * drive * COUNTS_TO_RAD
