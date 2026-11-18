"""Read-only acquisition tests with an in-memory device. No serial port is opened."""

import unittest

import numpy as np

from experiments.log_kinematic_calibration import SAMPLES, capture
from experiments.simulate_kinematic_calibration import RecordedBurst
from sim.kinematic_mapping import calibrated_angles


class CalibrationTests(unittest.TestCase):
    def test_stationary_across_encoder_wrap(self):
        samples = np.full((SAMPLES, 6), 4095)
        samples[1::2] = 0
        median, raw = capture(RecordedBurst(samples), wait=lambda _: None)
        self.assertEqual(median, [4095]*6)
        self.assertEqual(len(raw), SAMPLES)

    def test_motion_rejected(self):
        samples = np.zeros((SAMPLES, 6), dtype=int)
        samples[:, 3] = np.arange(SAMPLES)*2
        median, _ = capture(RecordedBurst(samples), wait=lambda _: None)
        self.assertIsNone(median)

    def test_enabled_motor_aborts_before_reading_positions(self):
        class TorqueOn:
            def read(self, motor, address, size):
                if (address, size) != (40, 1):
                    raise AssertionError("Read position with torque enabled")
                return bytes([int(motor == 3)])
        with self.assertRaisesRegex(RuntimeError, "Motor 3"):
            capture(TorqueOn())

    def test_encoder_origin_wrap_with_reversed_joint(self):
        mapping = dict(center_counts=[4095]*6, sign=[-1]*6, offset_deg=[10]*6)
        angles = calibrated_angles({str(i): 0 for i in range(1, 7)}, mapping)
        np.testing.assert_allclose(np.degrees(angles), 10 - 360/4096)


if __name__ == "__main__":
    unittest.main()
