"""Step 5c: the DAgger expert = the 5b teacher made STATE-BASED, defined for any state the student visits.

PolicyMLP: the 5b RL grasp policy (policies/gpu_pickup/run8_final.pkl) in numpy, moved from teacher_cpu (unchanged).

PickupExpert (privileged: it reads the true ball and the plant from sim/pickup_cpu.PickupCPU). Phase rule, written
down from the teacher's own rollouts (LAB_NOTES 2026-11-22: 0 / 2194 policy steps and 0 / 4227 approach steps
disagree on the 60 successful clock-0 episodes):
  POLICY  if (the ball is within SEAT_NEAR_M of the cup's seat point AND the gripper goal <= GRIP_CLOSED)
          or the ball is > LIFTED_M off the table, or it is in / near the cup (the env's rules);
  APPROACH otherwise. The approach targets come from the ball's CURRENT place (seen with the episode's bias) every
  step, so a nudged ball sends the arm back automatically; the stage comes from the commanded goal (proprioception):
     goal within NEAR_TARGET counts of the pre-grasp -> move there and close the jaw (2600, the pre-grasp opening);
     goal on the hover -> pre-grasp segment (within SEGMENT_TOL counts)  -> descend, jaw open (3200);
     anywhere else                                                     -> go to the hover (8 cm up), jaw open.
Two small memories (first evaluation, LAB_NOTES 2026-11-22: 51 / 64 clean, 11 of 13 failures from these):
  - an ANCHOR: the ball place the targets were built for; re-target only when the ball moves > RETARGET_M from it
    (the lookup picks one of 718 discrete poses, so mm of ball motion could jump the target and send the arm back
    up: close -> hover -> descend -> hover ... thrash);
  - HOVER REACHED: descend only after the goal reached the hover for the current anchor (the P2 -> hover transit
    crossed the descent band 89-224 counts before the hover in 63 / 64 episodes: a corner cut that brings back the
    nudges the 8 cm hover removed).
  - RETREAT (pre-registered fix for the nudge test < 50 %): on a re-target, first rise to the OLD anchor's hover
    (straight up over where the arm was), then cross high to the new hover. Going straight from a low pose to the
    new hover swept the low cup / jaws through the ball again: push, re-target, loop.
  The PHASE stays state-based; also POLICY when the goal is at the pre-grasp with the jaw closed (the teacher's own
  handoff; one episode waited there forever with the ball just outside SEAT_NEAR_M).
No hidden time: the teacher's 10 settle steps are dropped (settle 0: 60 / 64 vs 59 / 64) and the policy's clock input
is held at 0 (58 / 64; a clock frozen at 0.3 gives 1 / 64: the policy does read it). The student therefore has no
clock to infer.
"""

import pickle

import numpy as np

from sim.pickup_ik import lookup

SEAT_NEAR_M = 0.055
GRIP_CLOSED = 2650.0
LIFTED_M = 0.005
NEAR_TARGET = 25.0             # counts (max over joints 1-5). 10 (first version) was tighter than a noisy student's goal
NEAR_HOVER = 30.0              # jitter: with action noise 0.3 (~12 counts per step) it never "arrived": 0 / 64
RETARGET_M = 0.015
SEGMENT_TOL = 40.0             # counts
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
    """The teacher's approach action: a straight joint-space step to the waypoint, each joint within its max delta."""
    diff = waypoint - goal
    return diff / max(np.max(np.abs(diff) / max_delta), 1.0) / max_delta


class PickupExpert:
    def __init__(self, policy_path, const):
        self.policy = PolicyMLP(policy_path)
        self.const = const
        self.reset()

    def reset(self):
        """Call at the start of every episode."""
        self.anchor, self.hover_reached, self.retreat = None, False, None

    def seen_ball(self, env):
        """The ball's current place as the camera would see it (true + the episode's bias, no noise), world xy."""
        xy = env.data.xpos[env.ball][:2]
        return (env.to_ruler(xy) + env.draw["ball_bias"] - env.axis) @ env.rot + env.axis

    def targets(self, env):
        """(pre-grasp, hover) for the anchor; the anchor follows the ball only when it moved > RETARGET_M."""
        c = self.const
        seen = self.seen_ball(env)
        if self.anchor is None or np.linalg.norm(seen - self.anchor) > RETARGET_M:
            if self.anchor is not None:
                self.retreat = np.clip(lookup(c["table"], self.anchor)[1], c["low"], c["high"])
                self.retreat[5] = JAW_OPEN
            self.anchor, self.hover_reached = seen, False
        target, hover = lookup(c["table"], self.anchor)
        target, hover = np.clip(target, c["low"], c["high"]), np.clip(hover, c["low"], c["high"])
        hover[5] = JAW_OPEN
        return target, hover

    def phase(self, env, target):
        d, c = env.data, self.const
        cr = d.xmat[env.cup].reshape(3, 3)
        seat = d.xpos[env.cup] + cr @ c["rest"]
        in_cup, near, _, height = env.ball_in_cup()
        seated_close = np.linalg.norm(d.xpos[env.ball] - seat) < SEAT_NEAR_M and env.goal[5] <= GRIP_CLOSED
        at_pregrasp = np.max(np.abs(env.goal[:5] - target[:5])) <= NEAR_TARGET and env.goal[5] <= GRIP_CLOSED
        return "policy" if (seated_close or at_pregrasp or height > LIFTED_M or in_cup or near) else "approach"

    def approach_stage(self, env, target, hover):
        goal = env.goal
        if np.max(np.abs(goal[:5] - target[:5])) <= NEAR_TARGET:
            return "close"
        if np.max(np.abs(goal[:5] - hover[:5])) <= NEAR_HOVER:
            self.hover_reached = True
        seg = target[:5] - hover[:5]
        s = float(np.clip(np.dot(goal[:5] - hover[:5], seg) / max(np.dot(seg, seg), 1e-9), 0.0, 1.0))
        on_segment = np.max(np.abs(goal[:5] - (hover[:5] + s * seg))) <= SEGMENT_TOL
        if not on_segment:
            self.hover_reached = False
        return "descend" if (self.hover_reached and on_segment) else "hover"

    def act(self, env):
        """(action, phase, stage) for the env's current state. Calls env.observe (its noise draws) in the policy phase."""
        target, hover = self.targets(env)
        if self.phase(env, target) == "policy":
            self.retreat = None
            return self.policy(env.observe(0.0)), "policy", None
        if self.retreat is not None:
            if np.max(np.abs(env.goal[:5] - self.retreat[:5])) > NEAR_HOVER:
                return toward(env.goal, self.retreat, self.const["max_delta"]), "approach", "retreat"
            self.retreat = None
        stage = self.approach_stage(env, target, hover)
        waypoint = {"close": target, "descend": np.r_[target[:5], JAW_OPEN], "hover": hover}[stage]
        return toward(env.goal, waypoint, self.const["max_delta"]), "approach", stage
