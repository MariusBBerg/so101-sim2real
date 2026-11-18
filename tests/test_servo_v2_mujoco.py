"""Check reference timing, gravity isolation and simultaneous six-joint retargeting."""

import unittest

import mujoco
import numpy as np

from sim.fitted_servo import COUNTS_TO_RAD, MODEL_PATH
from sim.servo_model_v2 import DT, FITTED, position_reference
from sim.servo_v2 import ArmServos


class ArmServoTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.model.opt.timestep = DT
        self.servos = ArmServos(self.model, range(6), 32)
        self.data = mujoco.MjData(self.model)

    def test_rest_profile_and_episode_reset(self):
        initial = np.arange(6) * 0.02
        goal = initial + np.array([150, -50, 0, 300, -100, 400]) * COUNTS_TO_RAD
        self.servos.reset(initial)
        positions = []
        for _ in range(700):
            positions.append(self.servos.reference.copy())
            self.servos.torque(goal, initial, np.zeros(6))
        for j in range(6):
            expected = position_reference(np.arange(700) * DT, initial[j], goal[j],
                                          FITTED.acceleration * COUNTS_TO_RAD)
            np.testing.assert_allclose(np.array(positions)[:, j], expected, atol=1e-12, rtol=0)
        self.servos.reset(initial)
        np.testing.assert_array_equal(self.servos.reference, initial)
        np.testing.assert_array_equal(self.servos.speed, np.zeros(6))

    def test_friction_uses_static_gravity_at_live_pose(self):
        static = mujoco.MjData(self.model)
        self.servos.friction_scale = np.linspace(0.6, 1.4, 6)
        for tilt in (-1.0, 0.7):
            self.data.qpos[:] = [0.4, tilt, 0.6, 0.4, 0.8, 0.5]
            self.data.qvel[:] = [1, -2, 3, -4, 5, -6]
            mujoco.mj_forward(self.model, self.data)
            static.qpos[:] = self.data.qpos
            mujoco.mj_forward(self.model, static)
            self.assertGreater(np.max(np.abs(static.qfrc_bias - self.data.qfrc_bias)), 1e-3)
            self.servos.update_pose(self.model, self.data)
            expected = self.servos.friction_scale * (
                FITTED.friction + FITTED.load_friction * np.abs(static.qfrc_bias))
            np.testing.assert_allclose(self.model.dof_frictionloss, expected, atol=1e-14)

    def test_simultaneous_retarget_while_moving(self):
        start = np.array([0, -0.8, 0.8, 0.4, 0, 0.6])
        self.data.qpos[:] = start
        self.servos.reset(start)
        final = start + np.array([-0.2, 0.2, -0.2, 0.2, -0.2, 0.2])
        for i in range(1200):
            goal = 2 * start - final if i < 33 else final
            speed = self.servos.speed.copy()
            self.servos.update_pose(self.model, self.data)
            self.data.ctrl[:] = self.servos.torque(goal, self.data.qpos, self.data.qvel)
            self.assertLessEqual(np.max(np.abs(self.servos.speed - speed)),
                                 self.servos.acceleration * DT + 1e-12)
            mujoco.mj_step(self.model, self.data)
        np.testing.assert_array_equal(self.servos.reference, final)
        np.testing.assert_array_equal(self.servos.speed, np.zeros(6))
        self.assertTrue(np.all((self.data.qpos - start) / (final - start) > 0.5))


if __name__ == "__main__":
    unittest.main()
