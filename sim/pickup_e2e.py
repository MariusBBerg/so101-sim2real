"""Step 5c-B: the end-to-end visuomotor pickup student (plans/step5_pickup.md). Sim-trained only.

One recurrent network replaces, at test time, PickupPerceptionFusion + PickupExpert + the IK lookup + run8_final.pkl:

    wrist frame (30 Hz, undistorted, 160x120)  -> WristBallNet.encode (warm start: policies/pickup_vision/wrist.pt) -> 224
    C920 (async, ~every 5 steps)               -> frozen c920.pt (DINOv2-S/14 + head) -> ball (x, y, p) + fresh + age -> 5
    proprio (30 Hz, no ball state)             -> enc, qvel*0.1, (goal-2048)/1000, prev_action, cup z-axis, q_goal-enc -> 33
        -> fuse (256) -> GRU (256) -> [h, fused] -> 6 goal deltas (tanh) + done logit + aux (ball_cup_m, wrist vis, ball_cm)

Why the C920 branch is the frozen c920.pt and not a new trainable head: c920.pt is already a sim-trained ball
localizer with a checked real transfer (5c-A.2); a new head trained through the GRU on sim frames could only drift
towards sim textures, and training it would need a DINOv2 pass per training step. The GRU gets its 3 outputs plus
how fresh they are (the C920 runs asynchronously and is occluded by the arm during the grasp).

Auxiliary heads keep the wrist features 3D-grounded: the per-frame WristBallNet head (ball in the cup seat frame +
visibility, as wrist.pt was trained) and, from the GRU state, the ball in the cup frame, its visibility and its
table position (cm). The GRU head must know where the ball is even through a flare burst (memory).

done: the ball seated (privileged in-cup rule), >= 6 cm up, cup tilt <= 20 deg, jaw goal >= 2900 (the handoff can
start). The real runner hands off when the done probability stays high (experiments/pickup/real_5cb_pick_and_throw).
"""

import math

import numpy as np
import torch
import torch.nn as nn

from sim.pickup_vision import BALL_X0, BALL_XS, BALL_YS, WRIST_H, WRIST_KEYPOINTS, WRIST_W, WristBallNet

# sim.pickup_env_mjx (JAX) and sim.throw_model are imported inside the functions that need them, so the GPU training
# image (experiments/pickup/modal_pickup_e2e.py) needs only torch, numpy, opencv and mujoco.

V7_START = np.array([1381, 1168, 2507, 2800, 2048, 3200], float)   # sim/throw_env.v7_start() with the jaw open
PROPRIO_DIM = 33
C920_DIM = 5
C920_AGE_MAX = 30                  # steps; the age input saturates at 1 s
HIDDEN = 256
AUX_SCALE_M = 0.10                 # ball_cup outputs in units of 10 cm (as WristBallNet)
# The previous action is NOT given to the network (its 6 slots in the proprio vector are zeros). With it, the BC and
# DAgger students learned to copy it (the copycat problem): zeroing it raised their action error 5-7x offline, and
# closed loop they dithered near the ball (round 0: 15/32, round 1: 4/32 on validation seed 3900; LAB_NOTES 2026-11-23).
PREV_ACTION_INPUT = False
PREV_ACTION_SLICE = slice(18, 24)
PHASES = ("hover", "descend", "close", "retreat", "policy")     # PickupExpert stages (labels only, for weighting)


# ---------------------------------------------------------------------------------------------------------------
# Episodes from v7_start.

def v7_episodes(draws, seed):
    """The same episode draws with the start moved to v7_start + uniform START_JITTER (fixed rng per seed)."""
    from sim.pickup_env_mjx import START_JITTER
    rng = np.random.default_rng(seed + 7_000)
    out = []
    for d in draws:
        e = dict(d)
        e["start"] = V7_START + rng.uniform(-1, 1, 6) * np.asarray(START_JITTER, float)
        out.append(e)
    return out


def sample_v7_draw(rng, const):
    """A numpy episode draw (as PickupMJX.sample_episode / perception_data.sample_draw) starting at v7_start +
    jitter. The randomization ranges are the env's (sim/pickup_env_mjx.py)."""
    import config
    from sim import pickup_env_mjx as E
    x_cm = rng.uniform(*E.ZONE_X_CM)
    ang = math.radians(rng.uniform(-E.ZONE_ANGLE_DEG, E.ZONE_ANGLE_DEG))
    r = x_cm / 100.0 + config.THROW_F3_EDGE_X - const["axis"][0]
    ruler_xy = const["axis"] + r * np.array([math.cos(ang), math.sin(ang)])
    ball_xy = (ruler_xy - const["axis"]) @ const["rot"] + const["axis"]
    start = np.clip(V7_START + rng.uniform(-1, 1, 6) * np.asarray(E.START_JITTER, float), const["low"], const["high"])
    return {
        "start": start, "ball_xy": ball_xy,
        "lift_offset": math.radians(rng.uniform(*E.LIFT_OFFSET_DEG)),
        "jaw_friction": rng.uniform(*E.JAW_FRICTION), "ball_slide": rng.uniform(*E.BALL_SLIDE),
        "ball_roll": rng.uniform(*E.BALL_ROLL), "joint_friction": rng.uniform(*E.JOINT_FRICTION, size=6),
        "acceleration": rng.uniform(*E.ACCELERATION), "torque_scale": rng.uniform(*E.TORQUE_SCALE),
        "delay_ticks": int(rng.integers(E.DELAY_TICKS[0], E.DELAY_TICKS[1] + 1)),
        "ball_bias": rng.normal(0.0, E.BALL_BIAS_M, size=2),
    }


# ---------------------------------------------------------------------------------------------------------------
# Inputs and labels (numpy; identical in the sim and on the real arm).

class Proprio:
    """The 33 proprio inputs from encoders (rad), joint speeds (rad/s), the goal (counts) and the previous action
    (zeros unless PREV_ACTION_INPUT).
    The cup's z axis comes from the encoders' kinematics (no sag knowledge, as on the real arm)."""

    def __init__(self, model):
        import mujoco
        from sim.throw_cup import CUP_BODY
        self._mj = mujoco
        self.model, self.kin = model, mujoco.MjData(model)
        self.cup = model.body(CUP_BODY).id

    def __call__(self, enc, qvel, goal, prev_action):
        from sim.throw_model import counts_to_angles
        self.kin.qpos[:6] = enc
        self._mj.mj_kinematics(self.model, self.kin)
        cr = self.kin.xmat[self.cup].reshape(3, 3)
        q_goal = counts_to_angles({m + 1: float(v) for m, v in enumerate(goal)}, calibrated=True)
        prev = np.asarray(prev_action) if PREV_ACTION_INPUT else np.zeros(6)
        return np.r_[enc, np.asarray(qvel) * 0.1, (np.asarray(goal) - 2048.0) / 1000.0, prev, cr[:, 2],
                     q_goal - enc].astype(np.float32)


def c920_input(out, age):
    """The C920 branch's 5 inputs: the last c920.pt output (x, y normalized as its head, p) + fresh flag + age.
    out None (no frame yet): zeros with p = 0."""
    if out is None:
        return np.array([0.0, 0.0, 0.0, 0.0, 1.0], np.float32)
    x, y = out["ball_cm"]
    return np.array([(x - BALL_X0) / BALL_XS, y / BALL_YS, out["ball_vis"], float(age == 0),
                     min(age, C920_AGE_MAX) / C920_AGE_MAX], np.float32)


def done_label(in_cup, height, tilt, jaw_goal):
    from sim.pickup_env_mjx import SUCCESS_GRIPPER_MIN, SUCCESS_HEIGHT_M, SUCCESS_TILT_DEG
    return bool(in_cup and height >= SUCCESS_HEIGHT_M and tilt <= SUCCESS_TILT_DEG and jaw_goal >= SUCCESS_GRIPPER_MIN)


def wrist_tensor(rgb_small):
    """(H, W, 3) uint8 RGB at 160x120 -> (3, H, W) float in [0, 1] (WristBallEstimator's convention)."""
    return torch.from_numpy(np.ascontiguousarray(rgb_small)).permute(2, 0, 1).float().div_(255.0)


# ---------------------------------------------------------------------------------------------------------------
# The network.

class E2EStudent(nn.Module):
    def __init__(self, hidden=HIDDEN, layers=1):
        super().__init__()
        self.wrist = WristBallNet(WRIST_H, WRIST_W, WRIST_KEYPOINTS)       # encode() + its per-frame aux head
        d = self.wrist.embed_dim
        self.wrist_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU())
        self.c920_proj = nn.Sequential(nn.Linear(C920_DIM, 32), nn.GELU())
        self.prop_proj = nn.Sequential(nn.Linear(PROPRIO_DIM, 96), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(128 + 32 + 96, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 256), nn.GELU(), nn.Linear(256, 6 + 1 + 3 + 1 + 2))
        self.hidden, self.layers = hidden, layers

    def load_wrist(self, ckpt_path):
        """Warm start the wrist branch (encoder + per-frame head) from a WristBallNet checkpoint (5c-A's wrist.pt)."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.wrist.load_state_dict(ckpt["model"])

    def wrist_params(self):
        return list(self.wrist.parameters())

    def other_params(self):
        ids = {id(p) for p in self.wrist.parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    def forward(self, wrist, c920, prop, h0=None):
        """wrist (B, T, 3, 120, 160) in [0, 1], c920 (B, T, 5), prop (B, T, 33). Returns (dict of (B, T, .), h)."""
        b, t = wrist.shape[:2]
        emb = self.wrist.encode(wrist.reshape(b * t, *wrist.shape[2:]))
        frame_aux = self.wrist.head(emb).reshape(b, t, 4)
        fused = self.fuse(torch.cat([self.wrist_proj(emb).reshape(b, t, -1), self.c920_proj(c920),
                                     self.prop_proj(prop)], dim=-1))
        h_seq, h = self.gru(fused, h0)
        y = self.head(torch.cat([h_seq, fused], dim=-1))
        return {"action": torch.tanh(y[..., :6]), "done_logit": y[..., 6], "ball_cup": y[..., 7:10],
                "vis_logit": y[..., 10], "ball_cm": y[..., 11:13], "frame_aux": frame_aux}, h


class E2EPolicy:
    """Step-by-step inference (CPU): one 30 Hz step -> (action (6,), done prob, aux dict). Keeps the GRU state."""

    def __init__(self, ckpt_path, device="cpu"):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.net = E2EStudent(**ckpt.get("arch", {})).to(device)
        self.net.load_state_dict(ckpt["model"])
        self.net.eval()
        self.device = device
        self.reset()

    def reset(self):
        self.h = None

    @torch.no_grad()
    def step(self, wrist_small_rgb, c920_in, prop):
        w = wrist_tensor(wrist_small_rgb)[None, None].to(self.device)
        c = torch.as_tensor(c920_in, dtype=torch.float32, device=self.device)[None, None]
        p = torch.as_tensor(prop, dtype=torch.float32, device=self.device)[None, None]
        out, self.h = self.net(w, c, p, self.h)
        action = out["action"][0, 0].cpu().numpy().astype(float)
        done = float(torch.sigmoid(out["done_logit"][0, 0]))
        aux = {"ball_cup_m": (out["ball_cup"][0, 0] * AUX_SCALE_M).cpu().numpy().astype(float),
               "ball_vis": float(torch.sigmoid(out["vis_logit"][0, 0])),
               "ball_cm": (float(out["ball_cm"][0, 0, 0]) * BALL_XS + BALL_X0, float(out["ball_cm"][0, 0, 1]) * BALL_YS),
               "frame_ball_cup_m": (out["frame_aux"][0, 0, :3] * AUX_SCALE_M).cpu().numpy().astype(float),
               "frame_vis": float(torch.sigmoid(out["frame_aux"][0, 0, 3]))}
        return action, done, aux
