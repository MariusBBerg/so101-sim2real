"""All hardware settings in one place. Edit here, not in the scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# USB serial ports. The suffix is the adapter board's serial number, so it
# stays the same across reboots. Check with: ls /dev/cu.usbmodem*
LEADER_PORT = "/dev/cu.usbmodem5C932085811"
FOLLOWER_PORT = "/dev/cu.usbmodem5C940819641"

# LeRobot-format calibration files (range_min/range_max per joint).
LEADER_CALIBRATION = ROOT / "calibration" / "leader.json"
FOLLOWER_CALIBRATION = ROOT / "calibration" / "follower.json"

# Teleoperation
COMMAND_HZ = 30                # control loop rate
MAX_COUNTS_PER_SECOND = 512    # follower speed cap (4096 counts = 1 turn)
MAX_TRACKING_ERROR = 120       # max distance a goal may lead the follower, in counts
GRIPPER_TORQUE_LIMIT = 500     # cap on gripper torque (register 48)
LEADER_VOLTAGE_GRACE = 0.25    # seconds a leader voltage alert may last before stopping

# Expected supply voltage, in units of 0.1 V (register 62).
LEADER_VOLTAGE_RANGE = (45, 60)      # 5 V supply
FOLLOWER_VOLTAGE_RANGE = (110, 126)  # 12 V supply

# Raw measurements from the real arm. Tracked in Git (outputs/ is not).
DATA_DIR = ROOT / "data"

# Touching this file stops teleop cleanly (Ctrl+C does the same).
STOP_FILE = ROOT / ".stop_teleop"

# Step-response test (experiments/pan_step_real.py and pan_step_sim.py)
STEP_MOTOR = 3                 # 1 = shoulder_pan (no gravity load), 3 = elbow_flex
STEP_DIRECTION = 1             # +1 or -1: which way the step goes. Check with so101.pose_check
MIN_CLEARANCE_M = 0.05         # refuse to step if the sim puts the gripper closer to the table
STEP_AMPLITUDES = (50, 100, 200, 400)  # counts (4096 = one turn, 200 = 17.6 degrees)
STEP_FIT_AMPLITUDES = (50, 200)        # model is fitted on these only
STEP_HELDOUT_AMPLITUDES = (100, 400)   # validation: never used for fitting
STEP_P_VALUES = (16, 32)       # servo P gains to test. LeRobot uses 16, factory is 32
STEP_HOLD_BEFORE = 1.0         # seconds at start before the step
STEP_HOLD_UP = 1.5             # seconds at start + amplitude
STEP_HOLD_BACK = 1.5           # seconds after stepping back
STEP_DATA_DIR = DATA_DIR / "exp7_elbow"  # where pan_step_real writes / pan_step_analyze reads. New run -> new folder
SIM_TIMESTEP = 0.001           # finer than the model's 5 ms, to resolve the step
