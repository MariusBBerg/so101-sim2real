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
# Fast teleop for trying throws by hand (so101/teleop_fast.py). Deliberate exception to the caps
# above: no speed profile, ~4x the speed. Human-controlled: nothing is screened for clearance.
TELEOP_FAST_MAX_COUNTS_PER_SECOND = 2500   # ~220 deg/s, near the servos' measured top speed
TELEOP_FAST_ACCELERATION = 0               # 0 = no acceleration limit (as the throw scripts)
TELEOP_FAST_MAX_TRACKING_ERROR = 400       # counts a goal may lead the follower
TELEOP_FAST_DIR = ROOT / "data" / "throw_teleop"

# Expected supply voltage, in units of 0.1 V (register 62).
LEADER_VOLTAGE_RANGE = (45, 60)      # 5 V supply
FOLLOWER_VOLTAGE_RANGE = (110, 126)  # 12 V supply

# Raw measurements from the real arm. Tracked in Git (outputs/ is not).
DATA_DIR = ROOT / "data"

# Touching this file stops teleop cleanly (Ctrl+C does the same).
STOP_FILE = ROOT / ".stop_teleop"

# Step-response test (experiments/pan_step_real.py, pan_step_analyze.py, so101/pose_check.py)
# Pick the experiment with ONE switch. Each preset sets motor, direction, step sizes, folder.
STEP_PRESET = "lift_hold"
STEP_PRESETS = {
    # Arm session 2026-11-18 (b): scores the pre-registered servo model v2 (branch servo-model).
    "v2_base":   {"motor": 1, "direction": +1, "amplitudes": (150, 300), "folder": "servo_model_v2_base"},
    "v2_elbow":  {"motor": 3, "direction": +1, "amplitudes": (150, 300), "folder": "servo_model_v2_elbow"},
    # Shoulder_lift holding band (exp 10), same pose as v2_elbow. +100 = with gravity (~0.65 N*m).
    "lift_hold": {"motor": 2, "direction": +1, "amplitudes": (50, 100), "folder": "exp10_lift"},
}
_preset = STEP_PRESETS[STEP_PRESET]
STEP_MOTOR = _preset["motor"]
STEP_DIRECTION = _preset["direction"]
STEP_AMPLITUDES = _preset["amplitudes"]   # counts (4096 = one turn, 200 = 17.6 degrees)
STEP_DATA_DIR = DATA_DIR / _preset["folder"]
STEP_P_VALUES = (16, 32)       # servo P gains to test. LeRobot uses 16, factory is 32
MIN_CLEARANCE_M = 0.05         # refuse to step if the sim puts the gripper closer to the table
STEP_HOLD_BEFORE = 1.0         # seconds at start before the step
STEP_HOLD_UP = 1.5             # seconds at start + amplitude
STEP_HOLD_BACK = 1.5           # seconds after stepping back

# Step sizes of the recorded exp 2/6/7 data. Fixed: the analyses of those experiments use these,
# not the current preset.
HISTORIC_AMPLITUDES = (50, 100, 200, 400)
HISTORIC_FIT_AMPLITUDES = (50, 200)        # servo model fitted on these only
SIM_TIMESTEP = 0.001           # finer than the model's 5 ms, to resolve the step

# Stage 3: fast reaching (plans/stage3_reach.md, sim/reach_env.py). Angles in degrees.
# The two pre-registered variants (LAB_NOTES exp 9). "fitted" switches to servo model v2 once
# sim/servo_v2.py is merged; do not train it before that.
#   action "absolute": action = goal in REACH_GOAL_BOX. "delta": goal += action * REACH_DELTA_MAX_DEG.
REACH_VARIANTS = {
    "stock": {"actuator": "stock", "randomize": False, "action": "absolute"},  # original, failed gate (seed 0)
    "stock_delta": {"actuator": "stock", "randomize": False, "action": "delta"},    # (a) after change 5
    "fitted_delta": {"actuator": "fitted", "randomize": True, "action": "delta"},   # (b), after v2 merge
}
REACH_DELTA_MAX_DEG = 6.0      # goal change per step at |action| = 1: 180 deg/s, ~1.5x the real
                               # servo's top speed (~123 deg/s), so some overdrive is possible
REACH_CHATTER_GATE_DEG = 1.0   # gate: mean over episodes of the largest per-joint goal std, 1-2 s
REACH_P_GAIN = 16              # servo P on every joint. Menagerie's stock gains assume 16
REACH_CONTROL_HZ = 30          # policy rate, like teleop
REACH_PHYSICS_STEPS = 20       # physics steps per control step -> timestep 1/600 s
REACH_EPISODE_S = 2.0          # 1 s to get there, 1 s to stay
REACH_SUCCESS_FROM_S = 1.0     # success: distance <= threshold at every step from here on
REACH_SUCCESS_M = 0.01
REACH_READY_POSE = (0, -65, 55, 60)     # pan, lift, elbow, wrist_flex. Tip ~ (22, 0, 10) cm,
                                        # gripper 8.3 cm above the table (exp 9 change 7)
REACH_START_NOISE = 3.0                 # +- uniform on the ready pose, per joint
REACH_HOLD_ROLL_GRIPPER = (0, -10)      # wrist_roll and gripper, never changed. Gripper -10 =
                                        # what the real check sees (real reading clamped to range)
# Targets: random joint configs in this box, kept if the tip lands in the region below AND the
# gripper's lowest point (sim/clearance.py) is >= MIN_CLEARANCE_M, the real-arm safety rule.
# During training, the episode ends as a failure if the actual or the commanded pose breaks it.
REACH_TARGET_BOX = ((-45, 45), (-85, -20), (20, 95), (20, 95))
REACH_TARGET_MAX_Z = 0.20               # m above the table, tip
REACH_TARGET_RADIUS = (0.12, 0.32)      # m from the base axis, horizontal
REACH_TARGET_MIN_MOVE = 0.05            # m from the start tip, so every trial needs a reach
# Action -> absolute joint goals inside these bounds (wider than the target box: allows
# commanding past the target to move faster). Must lie inside the real calibrated range.
REACH_GOAL_BOX = ((-65, 65), (-100, 0), (0, 97), (0, 95))
# Randomization, fitted variant = servo model v2 (exp 9 change 8; numbers from
# experiments/v2_residuals.py and the warm step tests). Per joint, per episode.
REACH_RAND_FRICTION = (0.6, 1.4)        # x v2 friction. Measured real/v2: 0.65-1.3 per joint (exp 11,
                                        # cold), 0.95-1.18 (warm step tests). Was 1.0-2.5 (v1)
REACH_RAND_STIFFNESS = (0.9, 1.1)       # x v2 stiffness (via P). Holding-band centres real/v2: 0.97-1.10
REACH_RAND_DELAY_S = (0.0, 0.012)       # previous goal held this long into each step: v2 best lag
                                        # 0-4 ms (exp 11) + eval-loop latency ~4-8 ms (estimated).
                                        # Was 60-110 ms pure delay (v1; does not exist, exp 11)
REACH_RAND_OBS_NOISE_COUNTS = 1.0       # Gaussian sigma on observed joint positions (encoder ~1 count)
REACH_EVAL_SEED = 2026                  # fixed seed -> the same 20 targets on the real arm
# Real-arm eval of exp 9 (experiments/reach_real.py). One trial per (target, controller).
REACH_REAL_DIR = DATA_DIR / "reach_real"
REACH_REAL_TARGETS = 20                 # eval_targets(n, REACH_EVAL_SEED): same for every controller
REACH_REFERENCE_GAIN = 0.15             # closed-loop reference (exp 9 change 8, chosen in v2 + DR)
REACH_REAL_ROLL_TOL_DEG = 5.0           # wrist_roll is never commanded: its reading must be this
                                        # close to REACH_HOLD_ROLL_GRIPPER[0] (what sim assumes)
REACH_REAL_PRE_HOLD_S = 0.5             # hold at the ready pose before each trial (pre-registered)

# Stage 3 training (experiments/train_reach.py). PPO with stable-baselines3 defaults.
TRAIN_VARIANT = "fitted_delta" # which REACH_VARIANTS entry to train
TRAIN_SEEDS = (0, 1, 2)
TRAIN_STEPS = 3_000_000        # env steps per seed
TRAIN_ENVS = 8                 # parallel envs (processes)
TRAIN_EVAL_EPISODES = 200      # fresh targets for seed selection, in the policy's own sim
TRAIN_EVAL_SEED_OFFSET = 100_000  # episode seeds for evaluation, disjoint from training
POLICY_DIR = ROOT / "policies"    # trained policies (tracked: the real-arm policy must be kept)

# Streamed-goal test (before training exp 9 variant (b)): does the servo model hold up when the
# goal changes every 33 ms? Commands: experiments/stream_test_commands.py; real run:
# experiments/stream_test_real.py. Both v1 and v2 predictions are frozen before the real run.
STREAM_DIR = DATA_DIR / "stream_test"
STREAM_COMMAND_DIR = STREAM_DIR / "commands"   # commands/<batch>/<test>.json (tracked, frozen)
STREAM_REAL_DIR = STREAM_DIR / "real"           # real/<batch>/<test>.json (real-arm logs)
# Batches are generated (and frozen) separately; the real script runs all of them in one session.
#   synthetic: include the synthetic per-joint signals. policy: policies/<name> to roll out.
STREAM_BATCHES = {
    # Seed-0 rollouts were planned here but dropped: that policy chatters (goals jump +-25 deg
    # every step, LAB_NOTES exp 11) and its goals fail the clearance check.
    "batch1": {"synthetic": True, "policy": None},
    "batch2": {"synthetic": False, "policy": "stock_delta"},   # delta-action policy (once it passes)
}
STREAM_GENERATE_BATCH = "batch2"  # which batch experiments.stream_test_commands writes
STREAM_POLICY_TARGET_SEED = 7     # NOT the exp 9 eval seed: keep stream data apart from eval targets
STREAM_POLICY_ROLLOUTS = 4
STREAM_STEP_COUNTS = 300          # synthetic signal size, counts (26 degrees)
STREAM_PRE_HOLD_S = 1.0           # at the start pose, before the stream (gravity sag settles)
STREAM_POST_HOLD_S = 1.0          # at the last goal, after the stream
STREAM_RAMP_COUNTS_PER_S = 200    # slow move between tests (not part of the test)
STREAM_MAX_FROM_READY = 300       # counts: the held start pose must be this close to the ready pose
STREAM_PATH_CHECK_POINTS = 5      # clearance checked at this many points between consecutive goals

# Throw project, F1: speed limit of the throwing joints (plans/throw.md, LAB_NOTES "Throw F1").
# Large single-joint steps, no ball. Forecast: experiments/throw/f1_forecast.py (frozen before the
# session); arm: experiments/throw/f1_speed_real.py; scoring: experiments/throw/f1_score.py.
# Deliberate exception to MAX_COUNTS_PER_SECOND (a teleop cap): steps are unprofiled, as in exp 1-11.
THROW_F1_DIR = DATA_DIR / "throw_f1"
THROW_F1_P_GAIN = 32                 # on motors 1-4 for the whole session (factory value)
THROW_F1_HOLD_DEG = (0, 0, -10)      # pan, wrist_roll, gripper: never moved (roll is checked)
# Run order = risk order: light wrist first, the heavy shoulder sweep last. start_deg = (lift,
# elbow, wrist) in sim degrees; direction = sign of the step (the "throw" direction in the sim:
# tip forward/up). Picked in the sim: >= 24 cm table clearance over the whole 1200-count sweep.
THROW_F1_JOINTS = (
    {"motor": 4, "start_deg": (0, -60, 40), "direction": -1},
    {"motor": 3, "start_deg": (-40, 25, -40), "direction": -1},
    {"motor": 2, "start_deg": (-70, -70, 0), "direction": +1},
)
THROW_F1_AMPLITUDES = (400, 800, 1200, 1200)  # counts; 400 overlaps old data, 1200 twice (noise)
THROW_F1_HOLD_BEFORE_S = 1.0         # at the start goal before the step
THROW_F1_HOLD_UP_S = 2.0             # at start + step
THROW_F1_HOLD_BACK_S = 2.0           # back at the start goal
THROW_F1_OVERSHOOT_MARGIN = 100      # counts past both ends of a step that are screened too
THROW_F1_ROLL_TOL_DEG = 5.0          # wrist_roll reading must be this close to THROW_F1_HOLD_DEG[1]
# Pre-registered decision rules (LAB_NOTES "Throw F1"):
THROW_F1_SPEED_TOLERANCE = 0.15      # R1: |real - v2| / v2 peak speed, 800 and 1200 steps
THROW_F1_CEILING_RATIO = 1.15        # R2: peak(1200) / peak(400) below this = speed ceiling
THROW_F1_MIN_RANGE_M = 0.25          # R3: upper-bound throw range below this = rethink the task

# Gripper jaw gap (cm, tip to tip) vs count, measured by hand 2026-11-18 (torque off, ruler; 6 cm
# is approximate). Cable strips on the gripper (camera mount without screws) make 3260 a HARD
# STOP, below the calibrated 3513: never command above THROW_GRIPPER_MAX_GOAL. Re-measure when
# the mount changes.
THROW_GRIPPER_GAP_POINTS = ((2034, 0.0), (2379, 4.0), (2550, 6.0), (3260, 13.0))
THROW_GRIPPER_MAX_GOAL = 3200

# Throw F2: gripper release delay (calibration of one sim parameter, not a thesis test).
# Arm held at F1's wrist start pose (>= 32 cm clearance); only the gripper moves, no ball.
THROW_F2_DIR = DATA_DIR / "throw_f2"
THROW_F2_ARM_DEG = (0, -60, 40)      # lift, elbow, wrist (sim degrees), pan 0
THROW_F2_CLOSED = 2379               # jaws touching the 40 mm ball
THROW_F2_RELEASE = 2550              # ~6 cm gap: ball clear with ~1 cm per side
THROW_F2_GOALS = (2600, 3200)        # "just past release" vs "far": does a far goal clear sooner?
THROW_F2_REPEATS = 5                 # per goal, alternating
THROW_F2_HOLD_S = 1.0                # at closed before, and at the goal after each step

# Throw RL (sim/throw_env.py, experiments/throw/train_throw.py). Provisional, first overnight run
# 2026-11-18 (plans/throw.md). PPO with stable-baselines3 defaults, as exp 9.
THROW_RL_SEEDS = (0, 1, 2)
THROW_RL_STEPS = 10_000_000     # per seed (~1.8 h at ~1,500 steps/s, measured in the smoke run)
THROW_RL_ENVS = 9
THROW_RL_EVAL_EPISODES = 100
THROW_RL_EVAL_SEED = 50_000     # eval targets, disjoint from training seeds
THROW_RL_DIR = POLICY_DIR / "throw_cup"   # run 1 (grip, env v1): policies/throw
THROW_RL_SEAT = "cup"                     # sim/throw_env.py seat mode
THROW_RL_CUP_COLLISION = "fine"           # "coarse" opts into the faster ball-only cup
# Env v2 (sim/throw_env.py): target x in the ruler frame (sim origin; minus THROW_F3_EDGE_X = from the
# base edge). Set from experiments/throw/rl_reach_sweep.py (v3 sweep, tray moved out, 2026-11-19).
THROW_RL_TARGET_X = (0.335, 0.455)   # 27-39 cm from the base edge: where the v3 sweep's real throws
                                      # landed (tray 19-42 cm, handle); 31-35 cm strictly supported

# Throw F3: does the sim predict a real scripted throw? (LAB_NOTES "Throw F3", pre-registered.)
# Throw A and its sequence come from the frozen forecast; the script refuses any other file.
# Sim world frame: x forward, y left, origin 3.9 cm behind the pan axis. The ruler is laid
# against the base's front edge, at world x = THROW_F3_EDGE_X (base mesh; tests check it).
# Frozen forecasts: data/<name>/forecast.json -> its pre-registered sha256. The real script and the
# scorer use THROW_F3_ACTIVE; logs go to data/<name>/real/. (F3 = throw A, FAILED; F3b = redesign.)
THROW_F3_FORECASTS = {
    "throw_f3": "d28ea210503b1c27aa316efb9662fd7e5a894bda75b1b880328a8474043ea5bc",
    "throw_f3b": "d40329500732d0caa980a7813be047b6d7c9918f0666a9c7641aec48c76e86ed",
    "throw_f3c": "0ac3b23cd1fba1e9bb71afe4eb9140e2bdfe523f3fe9a0ac5fae4d3e7bdab1c1",
}
THROW_F3_ACTIVE = "throw_f3c"
# The ruler's centre line (measurement frame) = pan count 1381, read with the arm pointed along it
# by hand (2026-11-19). Old mapping says 1522 (12.4 deg off: throws A and B aimed right of the
# line), calibrated says 1334 (4.2 deg). From F3c on, throws use this pan and the forecast is
# rotated into the ruler frame (f3_plan.to_ruler).
THROW_STRAIGHT_PAN_COUNT = 1381
THROW_F3_THROWS = 10
THROW_F3_EDGE_X = 0.065
# Flour tray (a baking dish), measured by the user from the base's front edge, ruler frame.
# F3-F3c (until 2026-11-19 afternoon): walls at 11.5 and 34.5 cm. Moved out 2026-11-19 (env v3 sweep:
# the old place blocked most cup throws): walls at 19 and 42 cm; the near HANDLE (a flat lip) reaches
# to 14.5 cm, assumed at rim height (not measured). Width 16.8 cm (centred), rim 6 cm.
# Landing area = between the walls. The handle is a solid block for the ball, and the arm must stay
# MIN_CLEARANCE_M above the rim over the whole footprint from the handle tip on.
THROW_F3_TRAY_X = (0.065 + 0.19, 0.065 + 0.42)
THROW_F3_TRAY_HANDLE_X = 0.065 + 0.145
THROW_F3_TRAY_HALF_WIDTH = 0.084
THROW_F3_TRAY_RIM_M = 0.06
THROW_F3_LOG_BEFORE_S = 0.3          # logging before the arm's step command (covers the open command)
THROW_F3_LOG_AFTER_S = 1.5           # and after it (the ball lands at ~0.5 s in the sim)
THROW_F3_ROLL_COUNTS_PER_S = 200     # slow wrist-roll ramp to throw A's roll (90 deg)
THROW_F3_GRIPPER_COUNTS_PER_S = 300  # slow gripper moves (as F2)
THROW_F3_BALL_MIN_COUNT = 2374       # after closing: below this the jaws met no ball (ball touches at 2379)
# Decision rule (pre-registered): median landing within 3 cm of the forecast, >= 8/10 land.
THROW_F3_RULE_CM = 3.0
THROW_F3_MIN_LANDED = 8

# SO-101 fixed-jaw throw cup. Dimensions in mm. The print frame has +x toward the
# fingertip and +z out of the cup. The mount origin is in the MuJoCo gripper frame.
THROW_CUP = {
    "opening_diameter_mm": 46.0,
    "depth_mm": 9.0,
    "wall_mm": 2.0,
    "lip_slope_deg": 50.0,
    "bowl_floor_mm": 7.25,
    "plate_top_mm": 6.5,
    "plate_length_limits_mm": (-22.0, 18.0),
    "plate_width_mm": 24.0,
    "jaw_steps_mm": (-10.7, 9.2),
    "jaw_step_heights_mm": (0.0, 1.7, 3.4),
    "tie_centres_mm": (-15.5, 13.4),
    "tie_width_mm": 4.60,
    "tie_height_mm": 1.55,
    "tie_floor_mm": 0.75,
    "mount_origin_mm": (-13.1, -0.218, -75.0),  # 0.20 mm clearance at the CAD steps
    "pla_density_kg_m3": 1240.0,
    "friction": 0.35,  # nominal sliding friction for the taped ball in simulation
}

# Passive fixed-jaw roll-off. Counts are hand-placement references only.
THROW_JAW_POSE = {1: 1381, 2: 1168, 3: 2507, 4: 2800, 5: 2048, 6: 3100}
# Wrist count and ball-centre depth (mm from the distal end along the finger).
THROW_JAW_CONDITIONS = {"A": (2700, 30), "B": (2946, 30), "H": (2800, 20)}
THROW_JAW_DIR = ROOT / "data" / "throw_jaw"

# GPU port, stage A: the reach env on MJX (sim/reach_env_mjx.py, experiments/gpu/, notes/gpu_port.md).
# PPO = SB3 defaults (experiments/gpu/ppo.py); same 16,384 samples per update as 8 envs x 2048 steps.
GPU_REACH_SEEDS = (0, 1, 2)
GPU_REACH_STEPS = 3_000_000           # per seed, as TRAIN_STEPS
GPU_REACH_ENVS = 256                  # parallel envs on the GPU
GPU_REACH_ROLLOUT = 64                # steps per env per update (episodes are 60 steps)
GPU_REACH_LOCAL_STEPS = 16_384        # one update: local smoke test with impl="jax" on the Mac
GPU_WARP_CONTACTS_PER_ENV = 64        # Warp contact buffer per env (naconmax = this x envs)
GPU_WARP_NJMAX = 128                  # Warp constraint rows per env
GPU_POLICY_DIR = POLICY_DIR / "gpu_reach"  # GPU-trained policies (seed<N>.npz) + results

# GPU port, stage B1: the throw env (cup, coarse) on MJX (sim/throw_env_mjx.py, experiments/gpu/throw_*.py).
GPU_THROW_WARP_CONTACTS_PER_ENV = 256 # Warp contact + BROADPHASE pair buffer per env (naconmax = this x envs): >= the 222
                                      # MJX candidate pairs (32 overflowed the broadphase in most worlds)
GPU_THROW_WARP_NJMAX = 384            # Warp constraint rows per env (192 overflowed in ~0.5 % of worlds)

# GPU port, stage B2: PPO on the MJX throw env (experiments/gpu/ppo_throw.py; LAB_NOTES "Throw RL on
# the GPU (stage B2) PRE-REGISTRATION + env v4"). Settings as pre-registered.
GPU_THROW_SEEDS = (0, 1, 2)
GPU_THROW_STEPS = 30_000_000          # env steps per seed (upper limit; flight steps included)
GPU_THROW_ENVS = 1024
GPU_THROW_ROLLOUT = 128               # steps per env per update
GPU_THROW_MINIBATCH = 2048
GPU_THROW_EPOCHS = 5
GPU_THROW_GAMMA = 0.995
GPU_THROW_GAE_LAMBDA = 0.95
GPU_THROW_ENT_COEF = 0.005
GPU_THROW_LOG_STD_RANGE = (-2.0, 0.5)
GPU_THROW_HIDDEN = (128, 128)
GPU_THROW_LR = (3e-4, 3e-5)           # linear decay over the run
GPU_THROW_COLD_START_MIN = 0.0005     # untrained valid-throw rate below this -> behaviour-cloning warm start
GPU_THROW_POLICY_DIR = POLICY_DIR / "gpu_throw"
GPU_THROW_GATE_EPISODES = 300         # CPU gate: fixed targets uniform over THROW_RL_TARGET_X, fine cup
GPU_THROW_GATE_SEED = 70_000          # gate episode seeds 70000..70299 (target list from its own rng)
GPU_THROW_WARP_CCD_PER_ENV = 32       # Warp convex-collision (CCD) buffer per env; default = naconmax made a
                                      # 132 MB scratch array per call and training ran out of GPU memory

# Throw step 2/3 (plans/throw.md): the GPU-trained cup policy on the real arm. LAB_NOTES
# "Throw RL on the real arm". experiments/throw/rl_real_plan.py writes the frozen forecast,
# experiments/throw/rl_throw_real.py runs the session.
THROW_RL_REAL_DIR = DATA_DIR / "throw_rl_real"   # forecast.json (frozen) + real/throw<NN>.json
THROW_RL_REAL_SEED = 2               # lowest CPU-gate median (0.58 cm; seeds 0, 1: 0.61, 0.59 cm), fixed before real data
# Targets in cm from the base's front edge (ruler frame), in throw order: 5 targets over the trained
# 27-39 cm, each twice, order mixed so a drift over the session does not line up with distance.
THROW_RL_REAL_TARGETS_CM = (33, 28, 38, 31, 35, 33, 38, 28, 35, 31)
THROW_RL_REAL_FORECAST_SHA256 = "221e2353bacaa39c805a292a9a542b454793f856d25d6388d4f0e674d0de9015"  # data/throw_rl_real/forecast.json
THROW_RL_GRIPPER_MIN = 2900          # hard minimum on EVERY gripper goal with the cup on. Sim: the moving
                                     # jaw meets the cup at ~2129 and a seated ball at ~2456 (LAB_NOTES cup entry)
THROW_RL_REAL_P_GAIN = 32            # all motors, as the sim (ArmServos P 32)
THROW_RL_REAL_SETTLE_S = 1.0         # ball still in the cup, hands away, before the throw
THROW_RL_REAL_LOG_AFTER_S = 1.0      # logging after the last policy step (holds the last goals)
THROW_RL_REAL_HIT_CM = 3.0           # decision rule: landing within this of the target = hit
THROW_RL_REAL_MAX_MISSES = 3         # 4th miss settles FAIL (needs >= 7/10 hits): stop the session
# Session 1 bug: for throws 02-05 only x was typed (logged as no landing). x from the typed text,
# y from the user's recollection the same day ("all were pretty straight"): 0. Raw logs unchanged.
# 05 hit the tray's near wall; 02 and 03 landed just inside it and rolled.
THROW_RL_REAL_LANDING_FIX = {"throw02": (20.0, 0.0), "throw03": (21.0, 0.0),
                             "throw04": (37.0, 0.0), "throw05": (19.0, 0.0)}
# Ball noise in the cup (sim/throw_env.py ball_noise), calibrated on real session 1 with seed 2
# (experiments/throw/ball_noise_calibrate.py, 80 sim episodes per level): push_g 0.125 gives 50 %
# hits (real 4/8), tight hits, short misses. Tilt alone (push 0) changes nothing (99 % hits).
THROW_RL_BALL_NOISE = {"tilt_deg": 5.0, "push_g": 0.125, "push_ms": 20}
# Env v5 (retrain after real session 1): start with the wrist near level (cup tilt ~3 deg at rest
# instead of 33; 6 of 8 jittered seats settle vs 4 of 8 at 2946) and ball noise in training with the
# push strength drawn per episode over the range real session 1 allows (4/8 hits fits 0.10-0.20 g).
THROW_RL_START_WRIST = 2600
THROW_RL_BALL_NOISE_TRAIN = {"tilt_deg": 5.0, "push_g": (0.0, 0.2), "push_ms": 20}
GPU_THROW_V5_POLICY_DIR = POLICY_DIR / "gpu_throw_v5"   # env v5 policies (seed<N>.npz) + gate.json
# Real-arm throw sessions (experiments/throw/rl_throw_real.py, rl_real_plan.py). Session 1 = the
# pre-registered v4 test above (FAIL 4/8). Session 2 = descriptive check of the ball-noise model with
# v5 seed 2 (sim gate: 65 % within 3 cm under 0.125 g): all 10 throws, no stop rule.
THROW_RL_REAL_SESSIONS = {
    1: {"dir": THROW_RL_REAL_DIR, "policy": GPU_THROW_POLICY_DIR / "seed2.npz", "start": "f3c",
        "targets_cm": THROW_RL_REAL_TARGETS_CM, "forecast_sha256": THROW_RL_REAL_FORECAST_SHA256,
        "max_misses": THROW_RL_REAL_MAX_MISSES, "landing_fix": THROW_RL_REAL_LANDING_FIX},
    2: {"dir": DATA_DIR / "throw_rl_real_v5", "policy": GPU_THROW_V5_POLICY_DIR / "seed2.npz", "start": "v5",
        "targets_cm": THROW_RL_REAL_TARGETS_CM, "forecast_sha256": "1d68947b1c581c22dd81a7a7844281e1b699af6d349e082d42d76cf2a07a9325",
        "max_misses": None, "landing_fix": {}},
}
THROW_RL_REAL_SESSION = 3
THROW_RL_REAL_PREDICT_EPISODES = 40   # session 2 forecast: noisy sim episodes per target (0.125 g)
# Env v6 (Option B, after real session 2: 8/10, no roll-outs, misses = 28 cm too long): milder training
# noise (0-0.14 g) with 25 % clean episodes, and the in-cup mount margin by distance ("zone") so a
# one-tick bounce inside the bowl is no near_mount. Start and gate noise as v5.
THROW_RL_BALL_NOISE_TRAIN_V6 = {"tilt_deg": 5.0, "push_g": (0.0, 0.14), "push_ms": 20, "clean_share": 0.25}
THROW_RL_MOUNT_RULE_V6 = "zone"
GPU_THROW_V6_POLICY_DIR = POLICY_DIR / "gpu_throw_v6"
# Env v7 screening (2026-11-20, after v6: from the level start the ball leaves the cup ~3.5 cm further
# out, and the 10 cm minimum flight makes 27-30 cm unreachable). Start wrist 2800 (cup 20 deg, 30 deg
# margin to the lip). v7a = v6 training noise; v7b = noise up to 0.16 g with a curriculum (clean for
# 8M steps, ramp to full over 12M) and the entropy coefficient annealed 0.005 -> 0.0005. 1 seed each.
THROW_RL_START_WRIST_V7 = 2800
THROW_RL_BALL_NOISE_TRAIN_V7B = {"tilt_deg": 5.0, "push_g": (0.0, 0.16), "push_ms": 20, "clean_share": 0.25}
THROW_RL_V7B_SCHEDULE = {"clean_steps": 8_000_000, "ramp_steps": 12_000_000, "ent": (0.005, 0.0005)}
GPU_THROW_V7A_POLICY_DIR = POLICY_DIR / "gpu_throw_v7a"
GPU_THROW_V7B_POLICY_DIR = POLICY_DIR / "gpu_throw_v7b"
# Session 3 (descriptive, like session 2): v7a seed 2 from wrist 2800 (sim gate 78 % within 3 cm under
# 0.125 g; NO-GO in sim by 2 points). Added after its definition so the session dict can see it.
THROW_RL_REAL_SESSIONS[3] = {"dir": DATA_DIR / "throw_rl_real_v7a", "policy": GPU_THROW_V7A_POLICY_DIR / "seed2.npz",
                             "start": "v7", "targets_cm": THROW_RL_REAL_TARGETS_CM,
                             "forecast_sha256": "a7439bda99b36c176cbde7b8dba888430ec64a5ac7d0d781af51f2bdb57e6861",
                             "max_misses": None, "landing_fix": {}}

# Throw Step 4a (plans/throw.md): v7a seed 2, unchanged, throws into a rice-filled bowl aimed by pan.
# Bowl geometry, measured by the user 2026-11-20: inner opening 11.5 cm across the middle (rounded corners,
# ~13 cm corner to corner), wall ~1 mm, rim 6.7 cm, rice ~3.5 cm deep. Placed with one side facing the arm.
THROW_BOWL_INNER_M = 0.115           # inner opening, side of the rounded square
THROW_BOWL_WALL_M = 0.001            # wall thickness at the rim
THROW_BOWL_RIM_M = 0.067             # rim height above the table
THROW_BOWL_RICE_M = 0.035            # rice depth (not modelled in the sim; logged in the forecast)
# Equivalent distance along the aimed line (cm from the base edge) -> policy target (cm), frozen from
# experiments/throw/bowl_check.py (LAB_NOTES "Step 4a bowl check"): per 0.5 cm, the tested integer
# target with the highest in-bowl share, randomized (real bias -1..+2 cm) + under 0.125 g. Nearest row,
# no interpolation; outside 30-37 cm refused (under 0.125 g < 70 % beyond 37 cm).
THROW_BOWL_AIM_TABLE = ((30.0, 32), (30.5, 32), (31.0, 32), (31.5, 32), (32.0, 33), (32.5, 33), (33.0, 33),
                        (33.5, 33), (34.0, 33), (34.5, 34), (35.0, 36), (35.5, 38), (36.0, 38), (36.5, 38),
                        (37.0, 38))
# Rim-centered aim table (2026-11-25 audit of 32 real throws + bowl_check.json): uses the exact same 5 frozen
# screened targets {32, 33, 34, 36, 38} in throw_4b_throws/plan.json, achieving 100 % sim bowl entry across real
# throw biases from -1.5 cm to +0.5 cm (fixes short misses at 32.9 / 33.6 / 34.4 cm with zero risk of overshooting).
THROW_BOWL_AIM_TABLE_RIM = ((30.0, 32), (30.5, 32), (31.0, 33), (31.5, 33), (32.0, 34), (32.5, 34), (33.0, 34),
                            (33.5, 36), (34.0, 36), (34.5, 36), (35.0, 36), (35.5, 38), (36.0, 38), (36.5, 38),
                            (37.0, 38))
# Step 4a session (pre-registered in LAB_NOTES before any throw): 5 bowl places x 2 = 10 throws, the straight
# one first. Bowl centres in cm from the base's front edge (x out, y + = LEFT seen from behind), rounded to
# 0.5 cm for placing: P1 (33, 0) line 33.0 cm; P2/P5 (28, +-14) line 31.0 at +-24.6 deg; P3/P4 (32.5, -+16.5)
# line 36.2 at -+25.2 deg. Hit = the ball ends up in the bowl and stays. Rule: >= 7/10; the 4th miss settles FAIL.
_P1, _P2, _P3, _P4, _P5 = (33.0, 0.0), (28.0, 14.0), (32.5, -16.5), (32.5, 16.5), (28.0, -14.0)
THROW_BOWL_SESSION = {"dir": DATA_DIR / "throw_bowl_4a", "policy": GPU_THROW_V7A_POLICY_DIR / "seed2.npz",
                      "bowls_cm": (_P1, _P1, _P2, _P3, _P4, _P5, _P3, _P2, _P5, _P4),
                      "forecast_sha256": "9f8d46a6b3b2ff1a9542e8735b85fcaf1c374feda2c71d22a5bcadd1282d1989", "max_misses": 3}
# Step 4b (plans/throw.md): one C920 frame -> bowl (X, Y). Snapshots are for framing only, never training data.
THROW_4B_CAMERA_INDEX = 1            # the C920 (user, from experiments/throw/vision_cameras.py, 2026-11-20)
THROW_4B_SNAPSHOT_DIR = DATA_DIR / "throw_4b_snapshots"
# C920 pose, nominal (user's rough measurement 2026-11-20 + the snapshots): lens 59 cm out from the base's front
# edge on the centre line, 50 cm above the table, looking back at the robot, tilted ~49 deg down (solved from the
# base edge in the frame; with the datasheet 78 deg diagonal field of view it puts the 33 cm ball and the 45 cm
# rim within ~0.3 deg of where they appear), yaw ~0, roll ~0. The frame ends ~41-44 cm out on the centre line.
# The renderer randomizes around this. Ruler frame: x cm from the base edge, y cm (+ = robot's left), z cm.
THROW_4B_CAMERA_NOMINAL = {"x_cm": 59.0, "y_cm": 0.0, "z_cm": 50.0, "pitch_down_deg": 49.0, "yaw_deg": 0.0,
                           "roll_deg": 0.0, "fov_diag_deg": 78.0, "size": (1920, 1080)}
# The torque-off vision gate's tape marks (bowl centres, cm; plans/throw.md Step 4b step 2). In the band
# (30-37 cm along the aimed line, >= 1 cm inside the 29.75/37.25 refusal edges, Neon): G1-G6; out of band: G7 (25 cm),
# G8 (39 cm). The gate scores the (X, Y) error on all 8 and refusal only on G7, G8.
THROW_4B_MARKS_CM = {"G1": (31.0, 0.0), "G2": (36.0, 0.0), "G3": (26.5, 17.0), "G4": (30.0, -19.0),
                     "G5": (33.0, 9.5), "G6": (31.0, -9.0), "G7": (23.5, -9.5), "G8": (36.5, 14.0)}
# Step 4b torque-off vision GATE (pre-registered in LAB_NOTES before any gate frame): the frozen head (sha256, set
# when training ends, before capture) on the 8 tape marks x 4 camera poses + 1 empty frame per pose. Arm held at the
# start pose. Rule (revised 2026-11-21, before any gate frame; the first version needed 24/24 <= 2.0 cm, which even a
# 0.8 cm-median sim model meets only ~55 % of the time): G1-G6 (in band, 24 frames): median error <= 1.0 cm AND at
# least 22/24 <= 2.0 cm AND max <= 2.5 cm (2.5 cm + a typical +1 cm real throw stays inside the +-3.7 cm entry window;
# a frame judged "no bowl" counts as a miss); G7 must be refused (outside the band, or "no bowl") in all 4 poses.
# G8 and the empty frames: descriptive. Estimates are computed only after all frames exist (vision_gate_score.py).
THROW_4B_GATE = {
    "dir": DATA_DIR / "throw_4b_gate",
    "marks": THROW_4B_MARKS_CM,
    "head_sha256": "9da6d1f696b85b07d030035d15082e767d80be247b45a81c0d7c8ff2214980cd",   # v3 epoch 20 (run vision_20261121_090843), frozen 2026-11-21
    "poses": (("P1", "NOMINAL: the camera where it was for the snapshots (59 cm out, 50 cm up, centred)."),
              ("P2", "SIDE: move the camera ~10 cm to the robot's RIGHT (the image's left side) and turn it back "
                     "toward the robot so the base stays near the top centre."),
              ("P3", "HIGHER: raise the camera ~8 cm and tilt it down a little, so the base and all marks are in view."),
              ("P4", "LEFT: move the camera ~10 cm to the robot's LEFT (the image's right side) and turn it back "
                     "toward the robot so the base stays near the top centre. (Was 'closer'; changed 2026-11-21 before "
                     "any gate frame: the camera cannot move closer/back, only up and sideways.)")),
    "orders": {"P1": ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"),
               "P2": ("G5", "G8", "G2", "G7", "G4", "G1", "G6", "G3"),
               "P3": ("G3", "G6", "G1", "G4", "G7", "G2", "G8", "G5"),
               "P4": ("G7", "G4", "G6", "G2", "G3", "G8", "G5", "G1")},
}
# Step 4b real VALIDATION set (2026-11-21): precise marks and frames we MAY iterate on (unlike the gate). Marks in the
# band, as far from the G marks as the band allows (5-6 cm); camera poses differ from the gate's P2-P4.
THROW_4B_VALIDATION = {
    "dir": DATA_DIR / "throw_4b_validation",
    "marks": {"V1": (30.0, 22.0), "V2": (33.5, -14.5), "V3": (36.0, -5.5), "V4": (25.0, -18.5)},
    "head_sha256": "any",      # validation: any model may be scored
    "poses": (("VP1", "NOMINAL: the camera where it was for the snapshots (59 cm out, 50 cm up, centred)."),
              ("VP2", "LEFT: move the camera ~10 cm to the robot's LEFT (the image's right side) and turn it back "
                      "toward the robot so the base stays near the top centre."),
              ("VP3", "LOWER: lower the camera ~6 cm and tilt it up a little, so the base and all marks are in view.")),
    "orders": {"VP1": ("V1", "V2", "V3", "V4"), "VP2": ("V3", "V1", "V4", "V2"), "VP3": ("V2", "V4", "V1", "V3")},
}
# Step 4b option 2 (2026-11-21): a fixed global correction of the frozen v3 model, fitted by least squares per axis on
# the 32 gate frames with a bowl (all 4 poses; estimate = s * truth + b). Applied as truth = (estimate - b) / s. In-sample
# on the gate frames: median 0.72 cm, 24/24 in-band <= 2 cm, max 1.98 cm. It is a REAL-DATA calibration (4 numbers), not
# zero-shot; tested only by the throw session (THROW_4B_THROWS).
THROW_4B_CORRECTION = {"sx": 1.1041, "bx": -2.103, "sy": 1.1352, "by": -0.758}
# Step 4b option 2 throw session (pre-registered in LAB_NOTES before any throw): the camera finds the bowl (frozen v3
# head + THROW_4B_CORRECTION), the 4a pan-aim + v7a seed 2 throw. Camera at the nominal pose (P1). The bowl is placed
# BY EYE near each listed spot (rough on purpose: the camera measures it). Hit = the ball ends up in the bowl and stays.
# A refused estimate (no bowl / out of band) counts as a miss. Rule: >= 7/10; the 4th miss settles FAIL and stops.
THROW_4B_THROWS = {
    "dir": DATA_DIR / "throw_4b_throws",
    "head": POLICY_DIR / "vision_4b" / "head.pt",
    "plan": DATA_DIR / "throw_4b_throws" / "plan.json",
    "poses": None,                # camera at P1 throughout
    "plan_sha256": "8574da1f0c9180739d177d9194a9868b542a797ef9b5b44c8eb86cc82483cdd0",
    "head_sha256": "9da6d1f696b85b07d030035d15082e767d80be247b45a81c0d7c8ff2214980cd",
    "correction": THROW_4B_CORRECTION,
    "spots_cm": ((33, 0), (30, 12), (32, -13), (34, 7), (31, -6), (30, 15), (29, -15), (31, 3), (34, -3), (32, 9)),
    "screen_margin_cm": 3.0,      # the safety screen checks the bowl at the estimate and +-this in x and y
    "max_misses": 3,
}
# Step 4b v4 ZERO-SHOT throw session (pre-registered in LAB_NOTES before any throw): the frozen v4 head, NO correction,
# camera moved between throws (gate pose descriptions), same spots, plan and rule as option 2. Optional truth after
# each throw (where the bowl really stood, by ruler), not used for the verdict.
THROW_4B_THROWS_V4 = {
    **THROW_4B_THROWS,
    "dir": DATA_DIR / "throw_4b_throws_v4",
    "head": POLICY_DIR / "vision_4b" / "head_v4.pt",
    "head_sha256": "6aed0044d38a73e2adfa2b11ed6858f6455d37f1fc514e309211c99c3e887cb4",
    "correction": None,
    "poses": ("P1", "P1", "P1", "P2", "P2", "P2", "P3", "P3", "P4", "P4"),
}
# Step 4b MOVED-CAMERA follow-up (pre-registered in LAB_NOTES before any throw): the v4 session was run with the camera at
# P1 only, so moved-camera throws are untested. 6 throws: P2 x3 (~10 cm right), P4 x3 (~10 cm left); the user types the
# camera's rough place at each move (logged). Rule: >= 4/6 in; the 3rd miss settles FAIL and stops.
THROW_4B_THROWS_MOVED = {
    **THROW_4B_THROWS_V4,
    "dir": DATA_DIR / "throw_4b_throws_moved",
    "spots_cm": ((33, 0), (31, -6), (32, 9), (30, 12), (32, -13), (34, -3)),
    "poses": ("P2", "P2", "P2", "P4", "P4", "P4"),
    "max_misses": 2,
    "rule_hits": 4,
}
THROW_4B_THROW_SESSION = "moved"  # "option2" (done 7/10), "v4" (done 8/10 at P1), "moved" = THROW_4B_THROWS_MOVED

# Step 5 pickup (plans/step5_pickup.md). 5a.1: read-only pose probe (experiments/pickup/pose_probe.py). Torque
# stays off; the user holds the arm at each pose and measures the cup's opening centre with a ruler (ruler frame:
# x from the base's front edge, y + = the robot's LEFT seen from behind, z above the table). One timestamped file
# per run, never overwritten.
PICKUP_POSE_PROBE = {
    "dir": DATA_DIR / "pickup_pose_probe",
    "poses": (
        ("P1", "v7_start: match the start counts shown (each within ~20). Cup tilted ~20 deg, pan straight."),
        ("P2", "low near: pan straight, cup roughly level, opening ~4 cm above the table, ~15 cm out from the edge."),
        ("P3", "low far: pan straight, cup roughly level, opening ~4 cm above the table, ~25 cm out."),
        ("P4", "low side: like P2/P3 at ~20 cm out, with the pan turned ~30 deg to the robot's LEFT."),
    ),
    "reads_per_pose": 5,          # encoder reads per kept pose (median)
    "max_drift_counts": 10,       # pose re-read after the ruler measurement: more than this = flagged (arm moved)
    "jaw_repeats": 3,             # torque-off jaw-contact readings per target (median)
    # Sim references (LAB_NOTES cup entry, 2026-11-20): the moving jaw meets the cup at ~2129, a seated ball at ~2456.
    "sim_jaw_cup_count": 2129,
    "sim_jaw_ball_count": 2456,
}
# Step 5a.2: sim reach sweep (experiments/pickup/reach_sweep.py). How low can the cup's lip get near the table, at each
# tilt and distance? Grid over lift / elbow / wrist counts, pan straight (the result is the same at any pan: a rotation
# about the pan axis on a flat table), roll held at 2048 like the throw, moving jaw at 3200 (open). First run (strict
# rule, other parts >= 1 cm): no pose with the cup tilted < 114 deg, because the fixed jaw sits ~2.2 cm below a level
# cup. So every part except the moving jaw may now touch the table (>= floor_cm) and the sweep reports the cup's
# lowest height. Not modelled: the real wrist camera (the sim's camera_mount is the Menagerie part), link-link contact.
PICKUP_REACH_SWEEP = {
    "step_counts": 16,                  # grid step for motors 2, 3, 4
    "limit_margin_counts": 50,          # from the calibrated range ends and the model's joint stops
    "roll_count": 2048,
    "gripper_count": 3200,
    "floor_cm": 0.0,                    # every part except the moving jaw: at or above the table
    "opening_max_cm": 8.0,              # only poses with the cup opening this low are kept
    "tilt_bins_deg": (10, 20, 30, 45, 60),   # cup axis from vertical
    "x_bin_cm": 3,
    "out": ROOT / "outputs" / "pickup_reach_sweep.json",
}
# Step 5 pickup: safety and actuation (sim/pickup_safety.py, sim/pickup_env_mjx.py). The same limits bind the real arm
# and the sim env, or a cap becomes an unmodelled gap (plans/step5_pickup.md 5a.4).
PICKUP_GRIPPER_FLOOR = 2180          # never below: the moving jaw meets the cup at 2134 real (2128 coarse sim, 5a.1)
PICKUP_GRIPPER_MAX = 3200            # the throw's open goal (the jaw strips at 3260)
PICKUP_LIMIT_MARGIN = 15             # counts from the calibrated range ends (teleop went to 2 counts of the lift's end; 50 before)
PICKUP_MAX_DELTA_COUNTS = (40, 40, 40, 40, 60, 60)   # per 30 Hz step, motors 1-6 (~105 deg/s arm): slow near the table
PICKUP_TORQUE_LIMIT = 500            # STS3215 register 48 (0.1 % of max torque) for the pickup phase, all motors
PICKUP_STALL_TORQUE_NM = 2.94        # max torque at 12 V (datasheet 30 kg*cm; NOT measured): sim clip =
                                     # PICKUP_STALL_TORQUE_NM * PICKUP_TORQUE_LIMIT / 1000
PICKUP_FORBIDDEN_MIN_M = 0.01        # pickup phase: wrist, camera, lower arm etc. stay >= this above the table
PICKUP_CONTACT_MIN_M = -0.003        # pickup phase: a commanded pose may put the jaws / cup at most this far "into"
                                     # the table (the press is then set by the torque limit)
PICKUP_SAG_LIFT_DEG = 4.5            # the screen also checks every pose with the lift this much lower (5a.1: up to
                                     # +3.7 deg hidden lift angle at 27 cm reach)
PICKUP_PATH_POINTS = 20              # interpolation points per straight joint-space move
# Step 5b: PPO for the pickup teacher on the GPU (experiments/gpu/ppo_pickup.py, modal_pickup.py; sim/pickup_env_mjx.py).
PICKUP_TRAIN = {
    "envs": 1024, "rollout": 64,             # run 4: 64 again (a claw pickup takes ~70 steps; runs 2-3: 32)
    "minibatch": 4096, "epochs": 5,
    "gamma": 0.995, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "max_grad_norm": 0.5,   # gamma: run 4 (1-3: 0.99)
    "ent_coef": 0.001, "lr": (3e-4, 3e-5),   # run 1: 0.003 (hovered), run 2: 0.005 (std hit its cap 1.65)
    "curriculum_steps": 20_000_000,          # easy-start share falls EASY_SHARE[0] -> [1] over these steps (runs 2-6: 30M)
    "curriculum_start_steps": 32_768_000,    # ... counted from here (run 7 resumes run 6 at 32.8M steps; runs 2-6: 0)
    "resume_log_std_floor": -1.0,            # on resume, log std raised to at least this (run 6 ended at -1.15 .. -1.44)
    "hidden": (256, 256), "log_std_range": (-2.5, 0.0), "log_std_init": -0.7,   # run 4 (run 3: -0.3)   # std <= 1: no bang-bang clipping
    "steps": 100_000_000,                    # upper limit per seed; stop early once the success rate plateaus
    "checkpoint_every": 20,                  # iterations (a preempted Modal run resumes from the last one)
}
# Warp buffers per env (5a.8): ~341 candidate contact pairs (309 by masks + 32 jaw/lip pairs) vs ~222 in the throw.
PICKUP_WARP_CONTACTS_PER_ENV = 512
PICKUP_WARP_NJMAX = 768
PICKUP_WARP_CCD_PER_ENV = 64
PICKUP_POLICY_DIR = POLICY_DIR / "gpu_pickup"
PICKUP_PINCHED_POOL = ROOT / "outputs" / "pickup_pinched_pool.npz"   # experiments/pickup/pinched_pool.py (run 4)
PICKUP_APPROACHED_POOL = ROOT / "outputs" / "pickup_approached_pool.npz"   # experiments/pickup/approached_pool.py (run 8)
# Step 5c real session 1 (experiments/pickup/real_session1.py, plans/step5_pickup.md 5c step 1): wrist-camera
# calibration snapshots, a dual-camera FPS test, the teacher's approach at 3 ball marks (snapshots), and the 5a.5
# handoff check (ball seated at P2 -> v7_start). Light ceremony (calibration); the handoff result is logged.
PICKUP_SESSION1 = {
    "dir": DATA_DIR / "pickup_session1",
    "c920_index": THROW_4B_CAMERA_INDEX,
    "fps_sizes": ((640, 480), (640, 360)),
    "fps_pairs": 30,
    "p2": {1: 1381, 2: 1994, 3: 2982, 4: 1261, 5: 2048, 6: 3200},   # the teacher's start (real torque-held 5a.1)
    "marks_cm": ((14.0, 0.0), (19.0, 0.0), (17.0, 10.0)),          # ball centres, ruler frame (y + = robot's left)
    "pregrasp_gripper": 2600,
    "handoff_repeats": 8,
    "torque_limit": PICKUP_TORQUE_LIMIT,                            # register 48 for the session (restored after)
}

# Step 5c.2: wrist-camera checkerboard calibration (experiments/pickup/wrist_cam_calib.py; camera only, no arm).
WRIST_CAM_CALIB = {
    "dir": DATA_DIR / "wrist_cam_calib",
    "size": (640, 480),          # calibrate at the runtime mode: K holds only for this mode (session-1 frames: 640x480)
    "board": (9, 6),             # inner corners (10 x 7 squares); K and distortion do not depend on the square size
    "min_views": 15,
}

# Step 5c.2: wrist-camera hand-eye calibration (experiments/pickup/wrist_handeye.py; READ-ONLY bus, torque off).
WRIST_HANDEYE = {
    "dir": DATA_DIR / "wrist_handeye",
    "calib": DATA_DIR / "wrist_cam_calib" / "20261122_104703" / "calib.json",   # K + distortion (checkerboard)
    "square_mm": None,           # None: typed at the start (measure the board as shown on the phone)
    "min_views": 15,
    "min_rotation_deg": 15.0,    # hint: a new view should be rotated at least this much from every saved one
    "max_motion_counts": 3,      # a view is refused if any encoder moved more between the reads around the frame
    "solve_folder": None,        # a saved session folder: solve + check only, no bus or camera
}

# Step 5c-A.4: autonomous pick-and-throw on the real arm (Factorized Perception + PickupExpert/RL -> v7a throw).
# Pre-registered in LAB_NOTES 2026-11-22 before any real trial.
PICKUP_5CA_REAL = {
    "dir": DATA_DIR / "pickup_5ca_real",
    "trials": 10,
    "c920_size": (640, 360),     # 16:9 matching Step 4b and c920.pt training renders (NEVER 640x480 4:3)
    "wrist_size": (640, 480),    # matching wrist_cam_calib calib.json undistortion map
    "wrist_calib": DATA_DIR / "wrist_cam_calib" / "20261122_104703" / "calib.json",
    "c920_ckpt": POLICY_DIR / "pickup_vision" / "c920.pt",
    "c920_sha256": "d0fa9bbd2d248df561fd5374ecd8822bfc0a14abf0523a9a8141666b809558bc",
    "wrist_ckpt": POLICY_DIR / "pickup_vision" / "wrist.pt",
    "wrist_sha256": "b4f3b50c0a9c65b67b144ab05b1aec00f0b898e0f2631feb40643c8162adb617",
    "pickup_policy": POLICY_DIR / "gpu_pickup" / "run8_final.pkl",
    "pickup_policy_sha256": "0aebf81bfe1e05cebd09c66ac09440014a3b81b74014418f5890546f77579450",
    "throw_head": THROW_4B_THROWS_V4["head"],
    "throw_head_sha256": THROW_4B_THROWS_V4["head_sha256"],
    "throw_plan": THROW_4B_THROWS_V4["plan"],
    "throw_plan_sha256": THROW_4B_THROWS_V4["plan_sha256"],
    "p2": dict(PICKUP_SESSION1["p2"]),
    "pickup_torque_limit": PICKUP_TORQUE_LIMIT,   # 500 during pickup (register 48)
    "throw_torque_limit": 1000,                   # restored to full 1000 at v7_start before every throw!
    "wrist_vis_thresh": 0.38,                     # tuned from cam check if needed (mark_19_0 glare was 0.473, empty 0.12)
    "max_pickup_steps": 240,                      # 8 s at 30 Hz per pickup attempt
    "allow_retry": True,                          # at most 1 retry from P2 if pickup missed & ball still on table
    "screen_margin_cm": 3.0,                      # bowl clearance margin during throw
}

# Step 5c-B: autonomous pick-and-throw with the END-TO-END GRU student (experiments/pickup/real_5cb_pick_and_throw.py).
# Same hardware rules and 10-trial protocol as PICKUP_5CA_REAL; the pickup starts at v7_start (no P2).
# Pre-registered in LAB_NOTES 2026-11-23 (sim gates); the real head-to-head is pre-registered before it runs.
PICKUP_5CB_REAL = {
    "dir": DATA_DIR / "pickup_5cb_real",
    "trials": 10,
    "wrist_calib": PICKUP_5CA_REAL["wrist_calib"],
    "student_ckpt": POLICY_DIR / "pickup_e2e" / "student.pt",
    "student_sha256": "410e8d58b274e32b649ba047c5082a8614fbd01abbf30e7247e428d5b0629657",   # student_r3, frozen 2026-11-23
    "c920_ckpt": PICKUP_5CA_REAL["c920_ckpt"],
    "c920_sha256": PICKUP_5CA_REAL["c920_sha256"],
    "throw_head": PICKUP_5CA_REAL["throw_head"],
    "throw_head_sha256": PICKUP_5CA_REAL["throw_head_sha256"],
    "throw_plan": PICKUP_5CA_REAL["throw_plan"],
    "throw_plan_sha256": PICKUP_5CA_REAL["throw_plan_sha256"],
    "pickup_torque_limit": PICKUP_TORQUE_LIMIT,   # 500 during pickup (register 48)
    "throw_torque_limit": 1000,                   # restored (verified) before every throw
    "c920_every": 5,                              # accept a new C920 output every 5 steps (the sim's cadence)
    "done_thresh": 0.5,                           # the student's done probability ...
    "done_steps": 10,                             # ... for this many steps in a row (jaw goal >= 2900) -> handoff
    "max_pickup_steps": 240,                      # 8 s per attempt, as 5c-A
    "allow_retry": True,                          # at most 1 retry, from v7_start
}

# Step 6 Stage 2 (plans/step6_rl_pickup.md): asymmetric recurrent PPO on sim/pickup_rl_mjx.py, warm-started from the
# SFT actor (policies/rl_pickup/sft.npz). experiments/rl_pickup/ppo_rnn.py; launched by experiments/rl_pickup/modal_ppo.py.
RL_PICKUP_PPO = {
    "envs": 1024, "episode_steps": 240,          # synchronous full episodes: one rollout = one episode per env
    "minibatch_episodes": 256, "epochs": 4,      # PPO replays whole episodes from h0 = 0 (lax.scan BPTT)
    "gamma": 0.995, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "max_grad_norm": 0.5,
    "ent_coef": 0.0,                             # no entropy bonus: the std is learned from a tight start
    "lr": (1e-4, 2e-5),                          # actor + critic, linear decay over the run
    "critic_lr": 3e-4,                           # critic warm-up
    "log_std_init": -2.3,                        # std 0.10: at 0.22 the SFT policy fell 64 % -> ~13 % (bench + std sweep)
    "log_std_range": (-3.5, -0.7),
    "critic_hidden": (256, 256),
    "critic_warmup_max": 30,                     # iterations with the actor and log_std frozen ...
    "critic_warmup_ev": 0.7,                     # ... until the critic's explained variance reaches this
    "kl_coef": (0.05, 0.0), "kl_decay_iterations": 50,   # reverse KL to N(SFT mean, SFT std), linear decay to 0
                                                         # (1.0 at std 0.10 would freeze the actor: user, 2026-11-23)
    "target_kl": 0.02,                           # per iteration: stop the remaining minibatch updates past this
    "done_coef": 0.2, "done_pos_weight": 1.0,    # supervised BCE on the done head (privileged label); SFT used 5,
                                                 # which biases p up (27 % false handoffs on the bench's validation)
    "iterations": 200,                           # 200 x 1024 x 240 = 49M env steps (upper limit per run)
    "eval_every": 10,                            # seed 3900 draws x 16 noise replicas, clean / moderate halves
    "checkpoint_every": 10,
}
# Per-run overrides of RL_PICKUP_PPO (experiments/rl_pickup/modal_ppo.py train <seed> <run name> <settings key>).
# nudge_cfg = (share nudged, geometric share, trigger height lo, hi (m), shove lo, hi (m)); see sim/pickup_rl_mjx.py.
RL_PICKUP_RUNS = {
    1: {},
    # Run 2 (LAB_NOTES Step 6 run 2): from run 1's final state, target nudge recovery (run 1: 8-10 % on the CPU).
    2: {"init_run": "rl_pickup_run1", "iterations": 200,
        "lr": (1e-4, 2e-5),                       # a fresh schedule (user): run 1 ended at 2e-5
        "kl_coef": (0.0, 0.0),                    # no SFT anchor: run 1's policy is the start
        "nudge_cfg_start": (0.7, 0.8, 0.03, 0.10, 0.015, 0.04),   # small shoves first: dense re-centering signal (user)
        "nudge_cfg": (0.7, 0.8, 0.03, 0.10, 0.03, 0.06),          # ... ramped to 3-6 cm
        "nudge_ramp_iterations": 45,
        "eval_nudge": True},                      # validation quarters: {clean, moderate} x {none, nudge}
    # Run 3 (2026-11-25): from run 2's final state, fix post-pickup spilling/carelessness (40-step calm level hold,
    # 1.33 s), add 15 % mid-lift drops (empty-lift guardrail), run-3 lift-blindness sensor model, and +-42 deg zone.
    3: {"init_run": "rl_pickup_run2", "iterations": 110, "init_warmup": 10,
        "lr": (8e-5, 1.5e-5), "kl_coef": (0.0, 0.0),
        "nudge_cfg": (0.5, 0.8, 0.03, 0.10, 0.03, 0.06), "nudge_ramp_iterations": 1,
        "eval_nudge": True, "sensor_model": "sensor_model_run3.npz",
        "success_steps": 40, "drop_p": 0.15, "hold_still_coef": 0.25, "zone_angle_deg": 42.0},
}

# Step 6 real arm (experiments/rl_pickup/real_step6_pick_and_throw.py): the PPO GRU (sim final gate passed, LAB_NOTES
# Step 6) in the 5c-A / 5c-B 10-trial pick-and-throw protocol + 5 descriptive nudge trials. Hardware rules as 5c-B.
PICKUP_STEP6_REAL = {
    "dir": DATA_DIR / "pickup_step6_real",
    "trials": 10,
    "nudge_trials": 5,                            # descriptive bonus, after the 10: the user pokes the ball 3-5 cm
    "wrist_calib": PICKUP_5CA_REAL["wrist_calib"],
    "actor": POLICY_DIR / "rl_pickup" / "ppo_run3.npz",
    "actor_sha256": "589f94837f8bd4bb82c0eb9a76e7fecd2aeee5bbce666a2e8b9a2d9d732b272a",   # run 3, it 60 (40-step hold)
    "wrist_ckpt": POLICY_DIR / "pickup_vision" / "wrist_v4.pt",
    "wrist_sha256": "b23b5ea4ea4f6209285a6a23e2768d6bb0bfea8ba7f8cf4105e5ba30280c028b",   # HDR auto-exposure v4
    "c920_ckpt": PICKUP_5CA_REAL["c920_ckpt"],
    "c920_sha256": PICKUP_5CA_REAL["c920_sha256"],
    "throw_head": PICKUP_5CA_REAL["throw_head"],
    "throw_head_sha256": PICKUP_5CA_REAL["throw_head_sha256"],
    "throw_plan": PICKUP_5CA_REAL["throw_plan"],
    "throw_plan_sha256": PICKUP_5CA_REAL["throw_plan_sha256"],
    "throw_aim_table": THROW_BOWL_AIM_TABLE_RIM,
    "pickup_torque_limit": PICKUP_TORQUE_LIMIT,   # 500 during pickup (register 48), verified by readback
    "throw_torque_limit": 1000,                   # restored (verified) before every throw
    "c920_every": 5,                              # a new C920 output every 5 steps (the sim gates' cadence)
    "done_thresh": 0.5,                           # done probability ...
    "done_steps": 10,                             # ... this many steps in a row with the jaw goal >= 2900 -> handoff
    "max_pickup_steps": 240,                      # 8 s per attempt, as 5c-A / 5c-B (and the RL episode length)
    "allow_retry": True,                          # at most 1 retry, from v7_start
}

# Step 7 multi-object RL pickup (experiments/multi_obj/modal_ppo_multi.py; LAB_NOTES Step 7 pickup PRE-REGISTRATION).
# Engine: experiments/multi_obj/ppo_rnn_fast.py on MultiObjectMJX(impl="warp", worlds=envs), env defaults (15 % drops,
# 5 % empty-cup starts, 50 % nudges, 40-step hold). Warm start = the winner of the validation compare (sft vs ppo_run2).
MULTI_OBJ_PPO = {
    "envs": 1024, "chunk_steps": 32,
    "iterations": 900,                    # 900 x 1024 x 32 = 29.5M env steps (~42 min at the bench's 11.8k steps/s)
    "checkpoint_every": 75,               # resume point + validation eval (12 evals per run)
    "val_seed": 3900,                     # validation: may steer choices (warm start, best checkpoint)
    "gate_seed": 4900,                    # held-out: run once, after the checkpoint is chosen; never tuned on
    "eval_per_cell": 64,                  # validation: 4 shapes x 4 arms (clean, empty_start, drop, nudge) x 64 = 1024
    "gate_per_cell": 256,                 # held-out gate: x 256 = 4096 episodes (4 batches; Neon: 64 too noisy)
    # Engine overrides of ppo_rnn_fast.CONFIG (Neon pre-training audit 2026-11-24, each checked in the code):
    "engine": {
        "norm_preroll_chunks": 8,         # fit the critic normalization over 256 steps, not chunk 0 (steps 0-31)
        "bootstrap_timeout": False,       # the critic sees step_count / 240 and the episode really ends at 240
        "kl_coef": (0.0, 0.0),            # no anchor to the warm start (as Step 6 run 2): it would pull the hold
                                          # back toward ppo_run2's dumping
        "critic_warmup_ev": 0.9,          # a longer critic warm-up (chunks are 7.5x shorter than Step 6's episodes)
        "critic_warmup_max": 60,
        "replay_max": 1e-2,               # max |logp error| scales with 1/sigma; the mean check (1e-5) stays
    },
    "warm_starts": {"sft": POLICY_DIR / "rl_pickup" / "sft.npz", "ppo_run2": POLICY_DIR / "rl_pickup" / "ppo_run2.npz"},
}

# Step 7 C920 object locator: empty-desk background difference (sim/table_locator.py; check:
# experiments/multi_obj/c920_bgdiff_check.py, read-only; LAB_NOTES Step 7 PRE-REGISTRATION D).
MULTI_OBJ_C920 = {
    "dir": DATA_DIR / "multi_obj_c920",
    "size": (640, 360),                        # the Step 6 C920 capture size (head_v4.pt uses the same frames)
    # Homography from the BALL, no ruler (user, 2026-11-25): the 40 mm ball at >= 10 spread spots; the Step 6 ball net
    # c920.pt (real median 1.0 cm) gives each spot's cm, the background difference its pixel centre.
    "calib_ball_spots": 10,
    "ball_ckpt": PICKUP_5CA_REAL["c920_ckpt"],
    "ball_sha256": PICKUP_5CA_REAL["c920_sha256"],
    "ball_diameter_cm": 4.0,                   # measured (sim/throw_model.BALL_RADIUS): the ruler-free scale check
    # Attempt 2 (LAB_NOTES Step 7 D'): leave-one-out median 0.54 / max 1.86 cm; ball sizes +0.33 / +0.05 cm: PASS
    "homography": DATA_DIR / "multi_obj_c920" / "20261125_153322" / "homography.json",
    # Attempt 1's map (failed D' on leave-one-out max only), used ONLY to pick which blob is the ball during the next
    # calibration (the user's moving shirt made ball-like blobs); never as a fit target.
    "calib_prior_homography": DATA_DIR / "multi_obj_c920" / "20261125_152150" / "homography.json",
    "calib_prior_radius_px": 45,               # the ball's blob centre must lie this close to the prior's prediction
    "camera_cm": (THROW_4B_CAMERA_NOMINAL["x_cm"], THROW_4B_CAMERA_NOMINAL["y_cm"], THROW_4B_CAMERA_NOMINAL["z_cm"]),
    "zone_margin_cm": 3.0,                     # the mask reaches this far beyond the 10-25 cm, +-35 deg pickup zone
    "reference_frames": 5,
    "empty_checks": 3,
}

# Step 7 real multi-object pick -> weigh -> throw (experiments/multi_obj/real_multi_pick_and_throw.py). Hardware rules
# as Step 6. The actor stays None until the held-out sim gate (LAB_NOTES Step 7 C) passes: the runner refuses without it.
MULTI_OBJ_REAL = {
    "dir": DATA_DIR / "multi_obj_real",
    "trials": 10,
    # Run 2A-cont it 400 = outputs/multi_obj/multi_obj_run2A_cont/actor_it0400.npz. Gate C NOT met (held-out 4900:
    # clean 87/73/66/80 %); used for DESCRIPTIVE real trials by user decision (LAB_NOTES Step 7, 2026-11-25).
    "actor": POLICY_DIR / "multi_object_pickup" / "run2A_cont_it0400.npz",
    "actor_sha256": "9e9b891084bc218d24c2e38b987a7677fe0f3f16780cfda0e37b84cbde0bad6d",
    "wrist_obj_ckpt": POLICY_DIR / "multi_object_vision" / "wrist_obj.pt",
    "wrist_obj_sha256": "2cfd5f72f5c911e2380f3e52221e1343537ea63bc67c3658f2b4effabaa58527",
    "throw_policy": GPU_THROW_V7A_POLICY_DIR / "seed2.npz",
    "throw_policy_sha256": "6ec2e19d27fedaf72b38af9b1cecf4f28335f75d7264f42fda15bf8d67191c70",
    "known_ball_g": 28.5,                         # session tare for the throw's mass (LAB_NOTES Step 7 heft caveat)
    "empty_threshold_g": 1.5,                     # paired mass minus the EMPTY-cup tare below this -> cup empty, no throw
    "heft_torque_limit": 1000,
    "extents_min_p": 0.5,                         # wrist_obj frames with p >= this give the object's size at handoff
}

# Step 7 PPO runs after run 1 (LAB_NOTES Step 7 runs 2A / 2B PRE-REGISTRATION). Each: env kwargs for MultiObjectMJX
# (training, validation and gate alike) and engine overrides on top of MULTI_OBJ_PPO["engine"]. Run 1 = MULTI_OBJ_PPO.
_STEP6_REGIME = {"chunk_steps": 240,             # full-episode BPTT and Step 6's update rate: 200 x 4 epochs x 4
                 "iterations": 200,              # minibatches = 3,200 updates over 49 M steps (run 1: 14,400 / 29.5 M)
                 "checkpoint_every": 20,
                 "norm_preroll_chunks": 1,       # one chunk already spans an episode
                 # A FIXED 15-iteration critic warm-up (EV target unreachable): an EV-gated exit could differ between 2A
                 # and 2B (the timeout penalty changes the return variance) and confound them (Neon high review).
                 "critic_warmup_ev": 1.01, "critic_warmup_max": 15,
                 "replay_mean": 1e-4}            # 240-step unrolls accumulate more fp32 drift (run 1: ~2e-6 at 32)
MULTI_OBJ_RUNS = {
    "2A": {"env": {"post_seat_hold_steps": 0, "min_extent_m": 0.025, "timeout_penalty": False},
           "engine": _STEP6_REGIME},
    "2B": {"env": {"post_seat_hold_steps": 0, "min_extent_m": 0.025, "timeout_penalty": True},
           "engine": _STEP6_REGIME},
    # 2A continued (LAB_NOTES Step 7 run 2A-cont PRE-REGISTRATION): from 2A's final state (critic, Adam, normalization),
    # +200 iterations with a fresh LR schedule over them, as Step 6 run 2 (1e-4 -> 2e-5; 2A ended at 2e-5).
    "2A_cont": {"init_run": "multi_obj_run2A",
                "env": {"post_seat_hold_steps": 0, "min_extent_m": 0.025, "timeout_penalty": False},
                "engine": {**_STEP6_REGIME, "iterations": 400, "lr_restart_at": 200, "lr": (1e-4, 2e-5)}},
    # 2A-cont + a 30-step post-seat hold (LAB_NOTES Step 7 run 2A-hold PRE-REGISTRATION): real trial 1 seated the ball,
    # then the policy, never trained past a 10-step hold, tilted it out. Success = 40 held steps; val.json is NOT
    # copied (measured at hold 0): it 400 is re-scored under hold 30 as the baseline.
    "2A_hold": {"init_run": "multi_obj_run2A_cont", "copy_val": False,
                "env": {"post_seat_hold_steps": 30, "min_extent_m": 0.025, "timeout_penalty": False},
                "engine": {**_STEP6_REGIME, "iterations": 500, "lr_restart_at": 400, "lr": (1e-4, 2e-5)}},
}
