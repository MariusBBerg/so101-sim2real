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

# Stage 3: fast reaching (plans/stage3_reach.md, sim/reach_env.py). Angles in degrees.
REACH_ACTUATOR = "fitted"      # "stock" (Menagerie position actuators, no delay) or "fitted"
REACH_RANDOMIZE = True         # domain randomization (see REACH_RAND_*). Pre-registered per variant
REACH_P_GAIN = 16              # servo P on every joint. Menagerie's stock gains assume 16
REACH_CONTROL_HZ = 30          # policy rate, like teleop
REACH_PHYSICS_STEPS = 20       # physics steps per control step -> timestep 1/600 s
REACH_EPISODE_S = 2.0          # 1 s to get there, 1 s to stay
REACH_SUCCESS_FROM_S = 1.0     # success: distance <= threshold at every step from here on
REACH_SUCCESS_M = 0.01
REACH_READY_POSE = (0, -60, 60, 60)     # pan, lift, elbow, wrist_flex. Tip ~ (21, 0, 7) cm
REACH_START_NOISE = 3.0                 # +- uniform on the ready pose, per joint
REACH_HOLD_ROLL_GRIPPER = (0, 0)        # wrist_roll and gripper goals, never changed
# Targets: random joint configs in this box, kept if the tip lands in the region below.
REACH_TARGET_BOX = ((-45, 45), (-85, -20), (20, 95), (20, 95))
REACH_TARGET_Z = (0.03, 0.20)           # m above the table
REACH_TARGET_RADIUS = (0.12, 0.32)      # m from the base axis, horizontal
REACH_TARGET_MIN_MOVE = 0.05            # m from the start tip, so every trial needs a reach
# Action -> absolute joint goals inside these bounds (wider than the target box: allows
# commanding past the target to move faster). Must lie inside the real calibrated range.
REACH_GOAL_BOX = ((-65, 65), (-100, 0), (0, 97), (0, 95))
# Randomization, fitted variant (LAB_NOTES exp 7: elbow friction 2.2x, dead time 63-110 ms).
REACH_RAND_FRICTION = (1.0, 2.5)        # x fitted friction, per joint, per episode
REACH_RAND_DELAY_S = (0.060, 0.110)     # actuation delay, per episode (fixed 0.074 if off)
REACH_RAND_OBS_NOISE_COUNTS = 1.0       # Gaussian sigma on observed joint positions
REACH_EVAL_SEED = 2026                  # fixed seed -> the same 20 targets on the real arm
