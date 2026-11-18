import unittest

import mujoco
import numpy as np

from sim.fitted_servo import COUNTS_TO_RAD, MODEL_PATH
from sim.servo_model_v2 import DT, JointLoad, simulate_hold
from sim.servo_v2 import ArmServos
from sim.servo_v2_stream import StreamServo


class StreamTests(unittest.TestCase):
    def test_step_and_back_match_frozen_joint(self):
        load = JointLoad(0.005, 1100, 0.3, 0.16)
        stream = StreamServo(load, 16, 1100, 1105)
        x0, v0 = 1105, 0
        for before, after in [(1100, 1400), (1400, 1100)]:
            _, pos, v0 = simulate_hold(load, 16, before, after, x0, v0, 1.5)
            got = [stream.step(after) for _ in pos[1:]]
            np.testing.assert_allclose(got, pos[1:], atol=1e-9, rtol=0)
            x0 = pos[-1]

    def test_midmotion_reference_matches_mujoco(self):
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        model.opt.timestep = DT
        arm = ArmServos(model, [0], 16)
        arm.reset(0)
        stream = StreamServo(JointLoad(0.01, 0, 0, 0), 16, 0, 0)
        for count, goal in [(67, 300), (33, -90), (33, -90), (33, 450), (700, -25)]:
            for _ in range(count):
                stream.step(goal)
                arm.torque([goal * COUNTS_TO_RAD], [0], [0])
                self.assertAlmostEqual(stream.reference, arm.reference[0] / COUNTS_TO_RAD, places=8)
                self.assertAlmostEqual(stream.reference_speed, arm.speed[0] / COUNTS_TO_RAD, places=7)
        self.assertEqual(stream.reference, -25)
        self.assertEqual(stream.reference_speed, 0)


if __name__ == "__main__":
    unittest.main()
