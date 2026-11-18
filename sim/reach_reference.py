"""Non-learned references for stage 3 (LAB_NOTES exp 9, change 4).

IK, then integral correction on the forward-kinematics error:
    goal_0     = IK(target), from the current joint readings
    goal_t+1   = goal_t + gain * J+ (target - tip_FK(q_read))
J+ is the damped pseudo-inverse of the 4-joint tip Jacobian. gain = 0 is the open-loop
IK oracle. Uses only the joint readings (obs[:4]), like a policy and like the real arm.

Why integral: holding error (gravity sag, friction stop) is a steady error. A goal that
keeps moving while the error persists pushes the joint through it. Risk: with the 74 ms
delay, too high a gain overshoots or limit-cycles against friction.

Anti-windup: integrate only within INTEGRATE_WITHIN of the target. Without it, the large
error during the reach itself piles up in the goal (first version: worse than open loop
even in the stock sim).
"""

import mujoco
import numpy as np

import config
from sim.reach_env import ACTUATED

DAMPING = 0.01   # m, damped least squares: keeps steps small near singular poses
INTEGRATE_WITHIN = 0.03  # m, anti-windup gate (holding error is ~1-2 cm, the reach is 5-25 cm)


def tip_and_jacobian(model, data, q_arm):
    data.qpos[:ACTUATED] = q_arm
    data.qpos[ACTUATED:6] = np.radians(config.REACH_HOLD_ROLL_GRIPPER)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)  # needed by mj_jacSite
    site = model.site("gripperframe").id
    jac = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jac, None, site)
    return data.site_xpos[site].copy(), jac[:, :ACTUATED]


def dls_step(jac, error):
    """Joint change that moves the tip by `error` (least squares, damped)."""
    return jac.T @ np.linalg.solve(jac @ jac.T + DAMPING**2 * np.eye(3), error)


class Reference:
    def __init__(self, env, gain):
        self.env = env
        self.gain = gain
        self.data = mujoco.MjData(env.model)  # own scratch data: never touches the sim state

    def _clip(self, q):
        return np.clip(q, self.env.goal_low, self.env.goal_high)

    def solve_ik(self, target, q_start, iterations=200):
        q = q_start.copy()
        for _ in range(iterations):
            tip, jac = tip_and_jacobian(self.env.model, self.data, q)
            q = self._clip(q + dls_step(jac, target - tip))
        return q

    def reset(self, target, q_read):
        self.target = np.asarray(target, dtype=float)
        self.goal = self.solve_ik(self.target, q_read)

    def act(self, q_read):
        """Returns the env action for this step. q_read = obs[:4]."""
        if self.gain > 0:
            tip, jac = tip_and_jacobian(self.env.model, self.data, q_read)
            if np.linalg.norm(self.target - tip) > INTEGRATE_WITHIN:
                return self.env._goal_to_action(self.goal)
            self.goal = self._clip(self.goal + self.gain * dls_step(jac, self.target - tip))
        return self.env._goal_to_action(self.goal)
