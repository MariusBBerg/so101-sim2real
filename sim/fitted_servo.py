"""The fitted STS3215 servo model (experiments/servo_model.py) inside MuJoCo.

Replaces one joint's stock Menagerie position actuator with a pure torque motor,
driven by the fitted firmware model:

    torque        = I_fit * clip(k*P*error - kd*speed, -U, U)   (error seen after `delay`)
    joint damping = I_fit * c
    frictionloss  = I_fit * f

The fit only identifies acceleration-level quantities (counts/s^2). The inertia used to
turn them into torques decides how the servo reacts to a heavier pose (LAB_NOTES exp 6):
  mode="acceleration" (default, won exp 6): inertia of the CURRENT pose. It cancels out in
      MuJoCo, so the servo gives the same acceleration in every pose.
  mode="torque": inertia of the FITTED pose. A heavier pose accelerates proportionally
      slower. Lost exp 6 clearly (mean RMSE 11.5 vs 6.4 counts).
Neither reproduces the ringing seen at P=32 in the stretched-out pose. Gravity-loaded
joints are untested with either mode.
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

    def __init__(self, model, data, joint, p_gain, params, mode="acceleration"):
        self.joint = joint
        self.p_gain = p_gain
        self.p = params
        self.inertia = effective_inertia(model, data, joint)  # current pose
        if mode == "acceleration":
            self.scale = self.inertia
        elif mode == "torque":
            self.scale = params["fit_inertia"]
        else:
            raise ValueError(f"Unknown servo mode: {mode}")

        # Turn the stock position actuator into a pure motor: force = ctrl.
        model.actuator_gainprm[joint, :] = 0
        model.actuator_gainprm[joint, 0] = 1.0
        model.actuator_biasprm[joint, :] = 0
        model.actuator_ctrllimited[joint] = 0
        model.actuator_forcelimited[joint] = 0
        # Damping and friction move from "per unit inertia" to physical units.
        dof = model.jnt_dofadr[joint]
        model.dof_damping[dof] = self.scale * params["c"]
        model.dof_frictionloss[dof] = self.scale * params["f"] * COUNTS_TO_RAD
        model.dof_solref[dof] = FRICTION_SOLREF

    def peak_torque(self):
        return self.scale * self.p["U"] * COUNTS_TO_RAD

    def torque(self, goal_rad, q_rad, v_rad):
        """Goal must already be delayed by params['delay_s'] by the caller."""
        error_counts = (goal_rad - q_rad) / COUNTS_TO_RAD
        speed_counts = v_rad / COUNTS_TO_RAD
        drive = self.p["k"] * self.p_gain * error_counts - self.p["kd"] * speed_counts
        drive = max(-self.p["U"], min(self.p["U"], drive))
        return self.scale * drive * COUNTS_TO_RAD
