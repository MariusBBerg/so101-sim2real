"""The SO-101 arm as the simulation sees it: model file, joint names, counts <-> sim angles,
calibrated count ranges, and the pose-dependent inertia of a joint.

Library code (sim/, so101/, new experiments) imports these from here. Until stage 3 they lived
in experiment scripts (experiments/pan_step_sim.py, pan_step_real.py, sim/fitted_servo.py);
those files re-export them, so old scripts and LAB_NOTES commands still work unchanged.

The counts <-> angles mapping here is the ORIGINAL one used for every result up to stage 3.
The fitted six-joint calibration (sim/kinematic_mapping.py) is opt-in and not used here.
"""

import json
import math

import mujoco
import numpy as np

import config

MODEL_PATH = config.ROOT / "sim" / "robotstudio_so101" / "so101.xml"
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
COUNTS_TO_RAD = 2 * math.pi / 4096


def counts_to_sim_angles(pose):
    """ASSUMPTION: sim angle 0 = middle of the calibrated range, same sign as the servo.
    That matches LeRobot's convention, but signs are not verified against the model."""
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    angles = []
    for name in JOINT_NAMES:
        item = calibration[name]
        middle = (item["range_min"] + item["range_max"]) / 2
        angles.append((pose[item["id"]] - middle) * COUNTS_TO_RAD)
    return np.array(angles)


def sim_angles_to_counts(angles, motors=(1, 2, 3, 4, 5, 6)):
    """Inverse of counts_to_sim_angles (same assumption). Returns {motor: raw count}."""
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    by_id = {item["id"]: item for item in calibration.values()}
    counts = {}
    for motor, angle in zip(motors, angles):
        middle = (by_id[motor]["range_min"] + by_id[motor]["range_max"]) / 2
        counts[motor] = int(round(middle + angle / COUNTS_TO_RAD))
    return counts


def load_limits():
    """Calibrated count range per motor: {motor: (range_min, range_max)}."""
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    return {item["id"]: (item["range_min"], item["range_max"]) for item in calibration.values()}


def effective_inertia(model, data, joint):
    """Diagonal of the joint-space mass matrix, including rotor armature. Pose dependent."""
    mujoco.mj_forward(model, data)
    full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, full)  # MuJoCo 4 signature: (model, data, dst)
    return full[joint, joint]
