"""Step 5c: the DAgger expert = the 5b teacher made STATE-BASED, defined for any state the student visits.

PolicyMLP: the 5b RL grasp policy (policies/gpu_pickup/run8_final.pkl) in numpy, moved from teacher_cpu (unchanged).

PickupExpert (privileged: it reads the true ball and the plant from sim/pickup_cpu.PickupCPU). All transitions are
driven by observable physical state (cup-frame pinch geometry, cup height, encoder settling at hover, ball speed, jaw
width) with minimal hidden state (only anchor hysteresis for the discrete 718-pose lookup and hover_reached to prevent
corner-cutting from P2):

  POLICY  if the ball is lifted (> LIFTED_M), in_cup, or near; OR the ball sits in the cup-frame pinch window
          (centered in front of the opening, |rel_y| < PINCH_SIDE_M) and the jaw is closed (<= GRIP_CLOSED to enter,
          <= GRIP_POLICY_MAX while already in policy so jaw noise does not kick it out). Escapes back to approach if
          the policy stalls on unsafe() actions while the ball is still on the table.
  APPROACH otherwise (arm [:5] and jaw [5] actions decoupled so jaw motion does not throttle arm tracking):
     close   -> goal near pre-grasp (hysteresis via observable jaw < 3100 once closing) and ball still: hold pre-grasp
                and close jaw to 2600;
     descend -> hover_reached, goal within SEGMENT_TOL of hover->target on joints 1-4, ball slow: follow a lookahead
                carrot along hover->target with jaw open (3200);
     retreat -> cup height below CLEAR_Z and not near retreat hover: rise straight up at current pan/roll with jaw
                width held fixed (no sideways jaw-opening swat into a nearby ball);
     hover   -> cup clear: fly to target's hover with jaw open (3200), wait until BOTH goal and physical encoders
                settle at hover and the ball slows down before setting hover_reached.

No hidden time: the teacher's 10 settle steps are dropped (settle 0: 60 / 64 vs 59 / 64) and the policy's clock input
is held at 0 (58 / 64; a clock frozen at 0.3 gives 1 / 64: the policy does read it).
"""

import pickle

import numpy as np

from sim.pickup_cpu import unsafe
from sim.pickup_ik import lookup

SEAT_NEAR_M = 0.052
PINCH_SIDE_M = 0.020           # cup-frame |y| (clean on-table policy max 1.3 cm; 4 cm sideways nudges >= 2.7 cm)
PINCH_X_MIN, PINCH_X_MAX = -0.015, 0.032
PINCH_Z_MIN, PINCH_Z_MAX = 0.0, 0.048
GRIP_CLOSED = 2650.0
GRIP_POLICY_MAX = 2850.0       # hysteresis once in policy so jaw noise (sigma 0.3 = 18 counts) does not exit policy
LIFTED_M = 0.005
POLICY_UNSAFE_MAX = 10         # consecutive refused policy steps on the table before retreating
POLICY_EXIT_STREAK = 7         # consecutive non-policy frames (~0.23 s) required before exiting policy under perception

NEAR_TARGET_ARM, NEAR_TARGET_ROLL = 35.0, 55.0
CLOSE_EXIT_ARM, CLOSE_EXIT_ROLL = 80.0, 110.0   # once closing (goal[5] < 3100), stay in close instead of snapping open
NEAR_HOVER_ARM, NEAR_HOVER_ROLL = 35.0, 60.0
HOVER_QVEL_MAX = 0.40          # rad/s (joints 1-4) to brake/settle at hover before descending (no lag sweep, no torque-droop hang)
SEGMENT_TOL = 120.0            # counts off hover->target on joints 1-4 before aborting descent back to hover
DESCEND_LOOKAHEAD = 0.25       # carrot fraction along hover->target to pull lateral noise back onto the vertical line
CLEAR_Z = 0.080                # m: cup height to reach before cruising horizontally or opening jaw during retreat
LOW_OPEN_Z = 0.060             # m: if jaw is already open, only retreat when genuinely near the table (not P2 transit droop)
BALL_STILL_MPS = 0.06          # wait at hover while a knocked/nudged ball is still rolling fast
RETARGET_M = 0.015
RETARGET_PERCEPTION_HOVER_M = 0.022
RETARGET_PERCEPTION_DESCEND_M = 0.025
ANCHOR_REFINE_MIN_M = 0.005    # fine-center anchor during perception descent without resetting hover_reached
ANCHOR_REFINE_ALPHA = 0.35
ANCHOR_REFINE_CLOSE_M = 0.060  # snap directly once wrist is within 6 cm (~3.5 mm accurate)
PAN_HOLD_HEIGHT_M = 0.04       # hold pan steady (action[0]=0) once lifted >4 cm or curled <65 deg in policy
PAN_HOLD_TILT_DEG = 65.0
JAW_OPEN, JAW_PREGRASP = 3200.0, 2600.0


class PolicyMLP:
    def __init__(self, path):
        params = pickle.load(open(path, "rb"))["params"]
        self.layers = [(np.asarray(l["w"], float), np.asarray(l["b"], float)) for l in params["pi"]]

    def __call__(self, obs):
        x = obs
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.layers[-1]
        return np.clip(x @ w + b, -1, 1)


def toward(goal, waypoint, max_delta):
    """Straight joint-space step to waypoint, arm [:5] and jaw [5] scaled independently within max_delta."""
    diff = waypoint - goal
    arm = diff[:5] / max(float(np.max(np.abs(diff[:5]) / max_delta[:5])), 1.0) / max_delta[:5]
    jaw = float(np.clip(diff[5] / max_delta[5], -1.0, 1.0))
    return np.r_[arm, jaw]


class PickupExpert:
    def __init__(self, policy_path, const):
        self.policy = PolicyMLP(policy_path)
        self.const = const
        self.reset()

    def reset(self):
        """Call at the start of every episode."""
        self.anchor = None
        self.hover_reached = False
        self.in_policy = False
        self.policy_unsafe = 0
        self.policy_exit_streak = 0

    def seen_ball(self, env):
        """The ball's current place as the camera would see it (true + the episode's bias, no noise), world xy."""
        xy = env.data.xpos[env.ball][:2]
        return (env.to_ruler(xy) + env.draw["ball_bias"] - env.axis) @ env.rot + env.axis

    def _ball_speed(self, env, perception=None):
        if perception is not None:
            return float(np.linalg.norm(perception.ball_vel[:2]))
        return float(np.linalg.norm(env.data.qvel[env.ball_v:env.ball_v + 2]))

    def _update_anchor(self, env, perception=None):
        seen = perception.ball_world[:2].copy() if perception is not None else self.seen_ball(env)
        if perception is not None:
            thresh = RETARGET_PERCEPTION_DESCEND_M if self.hover_reached else RETARGET_PERCEPTION_HOVER_M
        else:
            thresh = RETARGET_M
        if self.anchor is None:
            self.anchor = seen
            self.hover_reached = False
            return
        err = float(np.linalg.norm(seen - self.anchor))
        if err > thresh:
            self.anchor = seen
            self.hover_reached = False
        elif perception is not None and self.hover_reached and env.goal[5] >= 3100.0 and err > ANCHOR_REFINE_MIN_M:
            # Fine-center self.anchor during descent as wrist.pt sharpens from ~10 mm (hover) to ~3.5 mm (close)
            # without resetting hover_reached = False (genuine nudges > thresh still reset cleanly above).
            close_wrist = (perception.source == "wrist" and perception.rel_cup is not None
                           and float(np.linalg.norm(perception.rel_cup)) < ANCHOR_REFINE_CLOSE_M)
            alpha = 1.0 if close_wrist else ANCHOR_REFINE_ALPHA
            self.anchor = alpha * seen + (1.0 - alpha) * self.anchor

    def _targets_for_anchor(self):
        c = self.const
        target, hover = lookup(c["table"], self.anchor)
        target, hover = np.clip(target, c["low"], c["high"]), np.clip(hover, c["low"], c["high"])
        hover[5] = JAW_OPEN
        return target, hover

    def _in_pinch_window(self, env, perception=None):
        if perception is not None:
            rel = perception.rel_cup
        else:
            d, c = env.data, self.const
            cr = d.xmat[env.cup].reshape(3, 3)
            seat = d.xpos[env.cup] + cr @ c["rest"]
            rel = cr.T @ (d.xpos[env.ball] - seat)
        return (np.linalg.norm(rel) < SEAT_NEAR_M and abs(rel[1]) < PINCH_SIDE_M
                and PINCH_X_MIN < rel[0] < PINCH_X_MAX and PINCH_Z_MIN < rel[2] < PINCH_Z_MAX)

    def _want_policy(self, env, perception=None):
        if perception is not None:
            in_cup, near, _, height = perception.ball_in_cup()
            rel = perception.rel_cup
        else:
            in_cup, near, _, height = env.ball_in_cup()
            d, c = env.data, self.const
            cr = d.xmat[env.cup].reshape(3, 3)
            seat = d.xpos[env.cup] + cr @ c["rest"]
            rel = cr.T @ (d.xpos[env.ball] - seat)
        rel_norm = float(np.linalg.norm(rel))
        jaw_ok = env.goal[5] <= (GRIP_POLICY_MAX if self.in_policy else GRIP_CLOSED)
        # Gate lift trigger on proximity (< SEAT_NEAR_M) and closed/active policy so wrist depth jitter while
        # hovering 7-10 cm away with jaw open can never falsely fire policy mid-air.
        lifted = (
            in_cup
            or (near and (self.in_policy or jaw_ok))
            or (height > LIFTED_M and rel_norm < SEAT_NEAR_M and (self.in_policy or jaw_ok))
        )
        if lifted:
            return True, True
        if self.policy_unsafe >= POLICY_UNSAFE_MAX:
            return False, False
        return bool(jaw_ok and self._in_pinch_window(env, perception)), False

    def _retreat_waypoint(self, env, perception=None):
        """Straight-up hover above the arm's current cup xy, holding pan, roll and jaw width fixed."""
        c = self.const
        cup_xy = perception.cup_pos_enc[:2] if perception is not None else env.data.xpos[env.cup][:2]
        _, h_cur = lookup(c["table"], cup_xy)
        wp = env.goal.copy()
        wp[1:4] = h_cur[1:4]
        return np.clip(wp, c["low"], c["high"])

    def _approach_action(self, env, target, hover, perception=None):
        goal, c = env.goal, self.const
        arm_err_t = float(np.max(np.abs(goal[:4] - target[:4])))
        roll_err_t = float(abs(goal[4] - target[4]))
        ball_spd = self._ball_speed(env, perception)

        # 1. Close jaw at pre-grasp (hysteresis via observable goal[5] < 3100 once closing).
        closing = goal[5] < 3100.0
        t_arm = CLOSE_EXIT_ARM if closing else NEAR_TARGET_ARM
        t_roll = CLOSE_EXIT_ROLL if closing else NEAR_TARGET_ROLL
        close_centered = True
        if not closing and perception is not None and perception.source == "wrist" and perception.rel_cup is not None:
            rel = perception.rel_cup
            if (rel[0] > 0.035 or abs(rel[1]) > 0.015) and (arm_err_t > 8.0 or roll_err_t > 15.0):
                close_centered = False
        if (arm_err_t <= t_arm and roll_err_t <= t_roll and ball_spd < BALL_STILL_MPS
                and (self.hover_reached or closing) and close_centered):
            return toward(goal, target, c["max_delta"]), "close"

        # 2. Check if goal is at hover and physical arm has braked/settled while ball is still -> allow descent.
        arm_err_h = float(np.max(np.abs(goal[:4] - hover[:4])))
        roll_err_h = float(abs(goal[4] - hover[4]))
        qvel_arm = float(np.max(np.abs(env.data.qvel[:4])))
        if arm_err_h <= NEAR_HOVER_ARM and roll_err_h <= NEAR_HOVER_ROLL and qvel_arm <= HOVER_QVEL_MAX and ball_spd < BALL_STILL_MPS:
            self.hover_reached = True

        # 3. Descend along hover->target using a lookahead carrot to correct lateral noise without aborting.
        if self.hover_reached:
            seg = target[:5] - hover[:5]
            s = float(np.clip(np.dot(goal[:5] - hover[:5], seg) / max(float(np.dot(seg, seg)), 1e-9), 0.0, 1.0))
            proj = hover[:5] + s * seg
            off_arm = float(np.max(np.abs(goal[:4] - proj[:4])))
            if off_arm <= SEGMENT_TOL and ball_spd < BALL_STILL_MPS * 1.5:
                carrot = hover[:5] + min(1.0, s + DESCEND_LOOKAHEAD) * seg
                return toward(goal, np.r_[carrot, JAW_OPEN], c["max_delta"]), "descend"
            self.hover_reached = False

        # 4. Observable retreat: if cup is low and not already close to target's hover, rise straight up first
        #    with jaw width held fixed so opening the jaw does not swat a nearby ball.
        cup_z = float(perception.cup_pos_enc[2]) if perception is not None else float(env.data.xpos[env.cup][2])
        low_for_retreat = (cup_z < CLEAR_Z and goal[5] < 3100.0) or cup_z < LOW_OPEN_Z
        if low_for_retreat and arm_err_h > NEAR_HOVER_ARM:
            retreat_wp = self._retreat_waypoint(env, perception)
            if float(np.max(np.abs(goal[1:4] - retreat_wp[1:4]))) > NEAR_HOVER_ARM:
                return toward(goal, retreat_wp, c["max_delta"]), "retreat"

        # 5. Cruise high to hover with jaw open.
        return toward(goal, hover, c["max_delta"]), "hover"

    def act(self, env, perception=None, enc=None):
        """(action, phase, stage) for the env's current state. When perception (PickupPerceptionFusion) is given,
        drives both phase/approach and run8_final.pkl strictly from vision + encoders (zero privileged ball access)."""
        want_pol, lifted = self._want_policy(env, perception)
        # Debounce policy exit under perception so brief 1-3 frame wrist glitches/blur mid-lift never kick
        # an upright lifted cup back into approach/hover (immediate escape on policy_unsafe while on table stays intact).
        if want_pol:
            self.policy_exit_streak = 0
        elif self.in_policy and perception is not None and self.policy_unsafe < POLICY_UNSAFE_MAX:
            self.policy_exit_streak += 1
            if self.policy_exit_streak < POLICY_EXIT_STREAK:
                want_pol = True

        if want_pol:
            if perception is not None:
                e = env.encoders() if enc is None else enc
                obs = perception.policy_obs(e, env.data.qvel[:6], env.goal, env.prev_action, 0.0)
                in_cup, _, tilt, height = perception.ball_in_cup()
            else:
                obs = env.observe(0.0)
                in_cup, _, tilt, height = env.ball_in_cup()
            c = self.const
            if in_cup and height >= 0.06 and tilt <= 20.0:
                # Ball is already seated upright above 6 cm: hold arm steady (zero pan drift) and finish
                # opening the jaw to JAW_OPEN (run8_final.pkl otherwise waits on pan hitting the stop to open).
                action = toward(env.goal, np.r_[env.goal[:5], JAW_OPEN], c["max_delta"])
            else:
                action = self.policy(obs).copy()
                # Hold pan steady once clearly lifted or curling upright so run8_final.pkl does not swing +120 deg.
                if height > PAN_HOLD_HEIGHT_M or tilt < PAN_HOLD_TILT_DEG:
                    action[0] = 0.0
            proposed = np.clip(env.goal + action * c["max_delta"], c["low"], c["high"])
            if not lifted and unsafe(proposed):
                self.policy_unsafe += 1
            else:
                self.policy_unsafe = 0
            if self.policy_unsafe < POLICY_UNSAFE_MAX or lifted:
                self.in_policy = True
                self.hover_reached = False
                return action, "policy", None

        # Transitioning out of policy (or already in approach): update anchor cleanly.
        if self.in_policy:
            self.in_policy = False
            self.policy_exit_streak = 0
            self.hover_reached = False
            self.anchor = None
        cup_z = float(perception.cup_pos_enc[2]) if perception is not None else float(env.data.xpos[env.cup][2])
        if self.policy_unsafe >= POLICY_UNSAFE_MAX and cup_z >= CLEAR_Z:
            self.policy_unsafe = 0
        self._update_anchor(env, perception)
        target, hover = self._targets_for_anchor()
        action, stage = self._approach_action(env, target, hover, perception)
        return action, "approach", stage
