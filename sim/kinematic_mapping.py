"""Opt-in follower encoder mapping. All existing simulation callers keep their current mapping."""

import json
from pathlib import Path

import numpy as np

import config

MAPPING_FILE = config.DATA_DIR / "kinematic_calibration" / "mapping.json"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
RAD_PER_COUNT = 2 * np.pi / 4096


def center_counts():
    cal = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    return np.array([(cal[n]["range_min"] + cal[n]["range_max"]) / 2 for n in JOINTS])


def calibrated_angles(counts, mapping=None):
    """Six raw counts in motor order (or keyed by motor ID) -> six angles in radians.

    Pass a loaded mapping in a loop. Omission loads the explicitly fitted real-session file.
    Maps to the principal revolution, without clamping to simulated joint limits.
    """
    if mapping is None:
        mapping = json.loads(Path(MAPPING_FILE).read_text())
    if isinstance(counts, dict):
        keyed = {int(k): v for k, v in counts.items()}
        counts = [keyed[i] for i in range(1, 7)]
    raw = np.asarray(counts, dtype=float)
    if raw.shape != (6,):
        raise ValueError("Expected counts for motors 1 through 6")
    q = ((raw - mapping["center_counts"]) * RAD_PER_COUNT * np.asarray(mapping["sign"])
         + np.radians(mapping["offset_deg"]))
    return (q + np.pi) % (2 * np.pi) - np.pi
