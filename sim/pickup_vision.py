"""Step 5c-A: sim-trained dual-camera perception (C920 overhead + wrist CNN) and closed-loop sensor fusion.

Two models, both trained 100 % on PickupScene renders + sim/image_augment.py:
- C920PickupHead (DINOv2-S/14 @ 448x252 -> spatial softmax -> ball_cm, ball_vis, bowl_cm, bowl_vis):
  extends Step 4b's sim/vision_model.py to find BOTH the loose 40 mm ball and the red bowl across arbitrary arm poses.
- WristBallNet (4-conv GroupNorm + 32-keypoint spatial softmax @ 160x120 -> ball_cup_m (3,), ball_vis):
  runs in ~1.2 ms on CPU every 30 Hz step. Predicts ball 3D position DIRECTLY in the cup seat frame
  `cr.T @ (ball_world - seat)`, which automatically cancels hidden lift sag, base clamp error, and pan offset.
  Its `encode()` method exposes a 224-dim spatially-grounded feature vector to warm-start Step 5c-B's GRU student.
- PickupPerceptionFusion: fuses low-rate C920 with 30 Hz wrist CNN, tracks online table-z sag bias during approach
  so ball_z stays accurate at 2.0 cm on the table under +4.5 deg sag, filters ball_vel cleanly (resetting on
  C920 <-> wrist switches), and builds the exact 47-dim observation for policies/gpu_pickup/run8_final.pkl.
"""

import os
import pathlib

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.vision_model import GRID_H, GRID_W, HEIGHT, WIDTH, normalize_images

# C920 normalization (cm from base edge, y + = robot's left). Bowl constants match Step 4b sim/vision_model.py.
BALL_X0, BALL_XS, BALL_YS = 18.0, 12.0, 20.0
BOWL_X0, BOWL_XS, BOWL_YS = 32.0, 12.0, 20.0
C920_KEYPOINTS = 64

# Wrist CNN input (4:3 matching calibrated undistorted pinhole fovy = 43.137 deg) & output scale (10 cm = 1.0).
WRIST_W, WRIST_H = 160, 120
WRIST_KEYPOINTS = 32
WRIST_SCALE_M = 0.10

# Approach-phase wrist outlier, switch & smoothing guards (prevents glare spikes and hover-height depth jitter
# from poisoning z_bias, triggering >6 cm/s false ball_vel, or thrashing RETARGET_M during hover/descent).
WRIST_APPROACH_Z_MAX_OFFSET = 0.045   # m above BALL_RADIUS (allows up to +4.5 deg lift sag + depth margin, rejects mid-air glare)
WRIST_APPROACH_Z_MIN_OFFSET = -0.030  # m below BALL_RADIUS
WRIST_C920_AGREE_M = 0.075            # max xy disagreement with C920 when switching c920 -> wrist during approach
WRIST_CONFIRM_FRAMES = 2              # consecutive consistent wrist frames needed to switch c920 -> wrist during approach
WRIST_CONFIRM_TOL_M = 0.035           # max 3D world jump between consecutive confirmation frames
WRIST_APPROACH_MAX_STEP_M = 0.025     # max single-frame world-frame jump accepted during approach wrist tracking
WRIST_APPROACH_POS_ALPHA = 0.20       # EMA position smoothing while hovering/descending (||rel|| >= 5 cm)
WRIST_CLOSE_POS_ALPHA = 0.65          # faster EMA near pre-grasp/pinch (||rel|| < 5 cm, wrist.pt ~3.5 mm accurate)
WRIST_CLOSE_DIST_M = 0.050
VEL_WINDOW_APPROACH = 8               # 8 steps (0.27 s @ 30 Hz) finite-diff window on smoothed pos during approach
VEL_WINDOW_POLICY = 2                 # 2 steps (0.067 s) during dynamic policy scoop/lift
WRIST_POLICY_MAX_JUMP_M = 0.038       # reject/clamp 1-frame in-policy rel_cup spikes (e.g. 21 -> 79 mm mid-curl)
WRIST_POLICY_JUMP_CONFIRM = 2         # consecutive consistent frames needed to accept a >3.8 cm in-policy jump
WRIST_POLICY_HOLD_MAX = 5             # max frames (0.17 s) to hold cup-frame rel_cup through brief mid-curl blur dropout
WRIST_CARRIED_SEAT_M = 0.052          # seat proximity below which a lifted upright cup can hold a ball off the table
WRIST_CARRIED_TILT_DEG = 45.0         # max cup tilt (deg) to accept an off-table seated ball while not in_policy

# Vision-estimated seated-ball envelope for PickupPerceptionFusion.ball_in_cup() (matches real monocular wrist.pt
# seated tolerance, e.g. rel_x = +13..+22 mm; privileged PickupCPU.ball_in_cup() remains strictly 12 mm / 8 mm).
VISION_IN_CUP_RADIAL_M = 0.032
VISION_IN_CUP_BELOW_M = 0.020
VISION_IN_CUP_ABOVE_M = 0.035
VISION_IN_CUP_MAX_TILT_DEG = 30.0
VISION_IN_CUP_MIN_HEIGHT_M = 0.05

DINO_LOCAL_CACHE = pathlib.Path(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))


def load_dino_backbone(device):
    """Load DINOv2-S/14 (frozen by default), preferring local torch hub cache when present."""
    if DINO_LOCAL_CACHE.exists():
        backbone = torch.hub.load(str(DINO_LOCAL_CACHE), "dinov2_vits14", source="local", verbose=False)
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    backbone.eval().requires_grad_(False)
    return backbone.to(device)


class C920PickupHead(nn.Module):
    """DINOv2-S/14 patch tokens (B, 32*18, 384) -> (B, 6): ball (x, y, vis) + bowl (x, y, vis)."""

    def __init__(self, channels=384, hidden=128, keypoints=C920_KEYPOINTS):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
        )
        self.attention = nn.Conv2d(hidden, keypoints, 1)
        v, u = torch.meshgrid(torch.linspace(-1, 1, GRID_H), torch.linspace(-1, 1, GRID_W), indexing="ij")
        self.register_buffer("u", u.reshape(1, 1, -1))
        self.register_buffer("v", v.reshape(1, 1, -1))
        self.mlp = nn.Sequential(
            nn.Linear(keypoints * 3 + hidden, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
            nn.Linear(256, 6),
        )

    def forward(self, tokens):
        b = tokens.shape[0]
        fmap = tokens.transpose(1, 2).reshape(b, -1, GRID_H, GRID_W)
        h = self.conv(fmap)
        logits = self.attention(h).flatten(2)
        weights = F.softmax(logits, dim=-1)
        ku, kv = (weights * self.u).sum(-1), (weights * self.v).sum(-1)
        peak = logits.max(-1).values - logits.logsumexp(-1)
        pooled = h.mean((2, 3))
        return self.mlp(torch.cat([ku, kv, peak, pooled], dim=1))


def c920_to_cm(out):
    """Head output (B, 6) -> (ball_cm (B, 2), ball_vis (B,), bowl_cm (B, 2), bowl_vis (B,))."""
    ball_cm = torch.stack([out[:, 0] * BALL_XS + BALL_X0, out[:, 1] * BALL_YS], dim=1)
    ball_vis = torch.sigmoid(out[:, 2])
    bowl_cm = torch.stack([out[:, 3] * BOWL_XS + BOWL_X0, out[:, 4] * BOWL_YS], dim=1)
    bowl_vis = torch.sigmoid(out[:, 5])
    return ball_cm, ball_vis, bowl_cm, bowl_vis


class C920PickupEstimator:
    """One C920 frame -> {ball_cm, ball_vis, bowl_cm, bowl_vis}. Specify order='rgb' or 'bgr'."""

    def __init__(self, ckpt_path, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.backbone = load_dino_backbone(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.head = C920PickupHead(keypoints=ckpt.get("keypoints", C920_KEYPOINTS)).to(self.device)
        self.head.load_state_dict(ckpt["head"])
        tail = ckpt.get("backbone_tail", {})
        if tail:
            missing = set(tail) - set(self.backbone.state_dict())
            if missing:
                raise ValueError(f"Checkpoint backbone keys not in DINOv2: {sorted(missing)[:3]}")
            self.backbone.load_state_dict(tail, strict=False)
        self.head.eval()

    @torch.no_grad()
    def __call__(self, frame_uint8, order):
        if order not in ("rgb", "bgr"):
            raise ValueError("order must be 'rgb' or 'bgr'")
        if order == "bgr":
            frame_uint8 = cv2.cvtColor(frame_uint8, cv2.COLOR_BGR2RGB)
        image = cv2.resize(frame_uint8, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        x = normalize_images(torch.from_numpy(image)[None].to(self.device))
        tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        ball_cm, ball_p, bowl_cm, bowl_p = c920_to_cm(self.head(tokens))
        return {
            "ball_cm": (float(ball_cm[0, 0]), float(ball_cm[0, 1])),
            "ball_vis": float(ball_p[0]),
            "bowl_cm": (float(bowl_cm[0, 0]), float(bowl_cm[0, 1])),
            "bowl_vis": float(bowl_p[0]),
        }


class WristBallNet(nn.Module):
    """Undistorted wrist RGB (B, 3, 120, 160) in [0, 1] -> (B, 4): ball_cup_m / WRIST_SCALE_M (3), ball_vis_logit.

    Spatial softmax over a 20x15 map preserves sub-pixel (u, v) coordinates (~1.2 ms on CPU).
    `encode(x)` outputs a 224-dim feature vector (K*3 + 128) reused to warm-start Step 5c-B's GRU student.
    """

    def __init__(self, height=WRIST_H, width=WRIST_W, keypoints=WRIST_KEYPOINTS):
        super().__init__()
        self.height, self.width, self.keypoints = height, width, keypoints
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, 128, 3, stride=1, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
        )
        self.attn = nn.Conv2d(128, keypoints, 1)
        gh, gw = height // 8, width // 8
        v, u = torch.meshgrid(torch.linspace(-1, 1, gh), torch.linspace(-1, 1, gw), indexing="ij")
        self.register_buffer("u", u.reshape(1, 1, -1))
        self.register_buffer("v", v.reshape(1, 1, -1))
        self.embed_dim = keypoints * 3 + 128
        self.head = nn.Sequential(
            nn.Linear(self.embed_dim, 128), nn.GELU(),
            nn.Linear(128, 4),
        )

    def encode(self, x):
        h = self.conv(x)
        logits = self.attn(h).flatten(2)
        w = F.softmax(logits, dim=-1)
        ku, kv = (w * self.u).sum(-1), (w * self.v).sum(-1)
        peak = logits.max(-1).values - logits.logsumexp(-1)
        return torch.cat([ku, kv, peak, h.mean((2, 3))], dim=1)

    def forward(self, x):
        return self.head(self.encode(x))


def wrist_to_m(out):
    """WristBallNet output (B, 4) -> (ball_cup_m (B, 3), ball_vis_prob (B,))."""
    return out[:, :3] * WRIST_SCALE_M, torch.sigmoid(out[:, 3])


class WristBallEstimator:
    """One undistorted wrist frame -> (ball_cup_m (3,), p_vis). Runs on CPU (~1.2 ms) by default."""

    def __init__(self, ckpt_path, device="cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.net = WristBallNet(
            height=ckpt.get("height", WRIST_H),
            width=ckpt.get("width", WRIST_W),
            keypoints=ckpt.get("keypoints", WRIST_KEYPOINTS),
        ).to(self.device)
        self.net.load_state_dict(ckpt["model"])
        self.net.eval()

    @torch.no_grad()
    def __call__(self, frame_uint8, order):
        if order not in ("rgb", "bgr"):
            raise ValueError("order must be 'rgb' or 'bgr'")
        if order == "bgr":
            frame_uint8 = cv2.cvtColor(frame_uint8, cv2.COLOR_BGR2RGB)
        small = cv2.resize(frame_uint8, (self.net.width, self.net.height), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small).to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        rel_m, p = wrist_to_m(self.net(x))
        return rel_m[0].cpu().numpy().astype(float), float(p[0])


class PickupPerceptionFusion:
    """Fuse low-rate C920 (ball_cm, bowl_cm) + 30 Hz wrist CNN (ball_cup_m) for PickupExpert & run8_final.pkl.

    Key properties:
    - When wrist sees the ball (p_wrist >= wrist_vis_thresh and ||rel_cup|| < wrist_max_m), cup-frame vectors
      `cr.T @ (ball - seat)` and `cr.T @ (ball - tip)` use `rel_cup` directly -> invariant to hidden lift sag.
    - While approaching (ball on table, `not in_policy`), tracks `z_bias = raw_ball_z - BALL_RADIUS` online so
      reconstructed `ball_z` stays accurate at 2.0 cm on the table under up to +4.5 deg hidden lift sag.
    - Velocity filter resets on C920 <-> wrist source switches so there is no step-change spike.
    """

    def __init__(self, model, const, dt=1.0 / 30.0, wrist_vis_thresh=0.5, wrist_max_m=0.22,
                 vel_alpha=0.45, z_bias_alpha=0.25):
        import mujoco
        from sim.throw_cup import CUP_BODY
        self._mj = mujoco
        self.model = model
        self.const = const
        self.kin = mujoco.MjData(model)
        self.cup = model.body(CUP_BODY).id
        self.tip = model.geom("moving_jaw_sph_tip1").id
        self.dt = dt
        self.wrist_vis_thresh = wrist_vis_thresh
        self.wrist_max_m = wrist_max_m
        self.vel_alpha = vel_alpha
        self.z_bias_alpha = z_bias_alpha
        self.reset()

    def reset(self):
        self.c920_ball_world = None
        self._prev_c920_ball = None
        self._steps_since_c920 = 0
        self.bowl_cm = None
        self.bowl_samples = []
        self.ball_world = None
        self.ball_vel = np.zeros(3)
        self.rel_cup = None
        self.source = None
        self.z_bias = None
        self._wrist_streak = 0
        self._wrist_prev_raw = None
        self._smooth_raw_world = None
        self._policy_jump_streak = 0
        self._policy_jump_prev = None
        self._policy_miss_streak = 0
        self._had_policy = False
        self._step_idx = 0
        self._pos_hist = []
        self.cup_pos_enc = None
        self.cr_enc = None
        self.seat_enc = None
        self.tip_enc = None

    def _kinematics(self, enc):
        self.kin.qpos[:6] = enc
        self._mj.mj_kinematics(self.model, self.kin)
        cr = self.kin.xmat[self.cup].reshape(3, 3).copy()
        cup_pos = self.kin.xpos[self.cup].copy()
        seat = cup_pos + cr @ self.const["rest"]
        tip = self.kin.geom_xpos[self.tip].copy()
        self.cup_pos_enc, self.cr_enc, self.seat_enc, self.tip_enc = cup_pos, cr, seat, tip
        return cup_pos, cr, seat, tip

    def update(self, enc, c920_out=None, wrist_out=None, in_policy=False):
        """Update state estimate for one 30 Hz step. Returns (ball_world (3,), ball_vel (3,), rel_cup (3,), source)."""
        import math
        from sim.throw_model import BALL_RADIUS
        from sim.vision_scene import cm_to_world
        cup_pos, cr, seat, _ = self._kinematics(enc)
        cup_tilt = math.degrees(math.acos(float(np.clip(cr[2, 2], -1.0, 1.0))))
        if in_policy:
            self._had_policy = True
        self._step_idx += 1
        self._steps_since_c920 += 1
        fresh_c920 = False
        c920_dt_steps = self._steps_since_c920
        if c920_out is not None:
            if c920_out["ball_vis"] >= 0.5:
                bx, by = c920_out["ball_cm"]
                self._prev_c920_ball = None if self.c920_ball_world is None else self.c920_ball_world.copy()
                self.c920_ball_world = np.r_[cm_to_world(bx, by), BALL_RADIUS]
                self._steps_since_c920 = 0
                fresh_c920 = True
            if c920_out["bowl_vis"] >= 0.5:
                self.bowl_samples.append(c920_out["bowl_cm"])
                self.bowl_cm = tuple(np.median(self.bowl_samples[-10:], axis=0))

        wrist_valid = (
            wrist_out is not None
            and wrist_out[1] >= self.wrist_vis_thresh
            and float(np.linalg.norm(wrist_out[0])) < self.wrist_max_m
        )
        raw_world = None
        rel_cand = None
        carried_cup_cand = False
        if wrist_valid:
            rel_cand = np.asarray(wrist_out[0], float)
            raw_world = cup_pos + cr @ (self.const["rest"] + rel_cand)
            if not in_policy:
                rel_norm = float(np.linalg.norm(rel_cand))
                # If we have already entered policy in this attempt and the cup is upright & lifted (>8 cm) with
                # the ball seated inside (<5.2 cm), it is physically carried by the cup -> skip the table-z guard
                # (still requires 2-frame confirm; before any grasp attempt, P2 upright glare stays rejected).
                carried_cup_cand = (
                    self._had_policy
                    and rel_norm < WRIST_CARRIED_SEAT_M
                    and cup_pos[2] > 0.08
                    and cup_tilt <= WRIST_CARRIED_TILT_DEG
                )
                if not carried_cup_cand:
                    dz = raw_world[2] - BALL_RADIUS
                    if dz > WRIST_APPROACH_Z_MAX_OFFSET or dz < WRIST_APPROACH_Z_MIN_OFFSET:
                        wrist_valid = False
                    elif (self.source != "wrist" and self.c920_ball_world is not None
                          and float(np.linalg.norm(raw_world[:2] - self.c920_ball_world[:2])) > WRIST_C920_AGREE_M):
                        wrist_valid = False

        use_wrist = False
        if wrist_valid:
            if in_policy or self.source == "wrist":
                use_wrist = True
                self._wrist_streak = WRIST_CONFIRM_FRAMES
            else:
                if (self._wrist_prev_raw is not None
                        and float(np.linalg.norm(raw_world - self._wrist_prev_raw)) <= WRIST_CONFIRM_TOL_M):
                    self._wrist_streak += 1
                else:
                    self._wrist_streak = 1
                use_wrist = self._wrist_streak >= WRIST_CONFIRM_FRAMES
            self._wrist_prev_raw = raw_world.copy()
        else:
            self._wrist_streak = 0
            self._wrist_prev_raw = None

        if use_wrist:
            self._policy_miss_streak = 0
            if in_policy:
                # Reject/clamp 1-frame mid-lift wrist spikes (e.g. +58 mm depth jump during curl) unless sustained.
                if (self.source in ("wrist", "wrist_hold") and self.rel_cup is not None
                        and float(np.linalg.norm(rel_cand - self.rel_cup)) > WRIST_POLICY_MAX_JUMP_M):
                    if (self._policy_jump_prev is not None
                            and float(np.linalg.norm(rel_cand - self._policy_jump_prev)) <= WRIST_CONFIRM_TOL_M):
                        self._policy_jump_streak += 1
                    else:
                        self._policy_jump_streak = 1
                    self._policy_jump_prev = rel_cand.copy()
                    if self._policy_jump_streak < WRIST_POLICY_JUMP_CONFIRM:
                        # Clamp single-frame spike cleanly to prev cup-frame pose
                        rel_cup = self.rel_cup.copy()
                        raw_world = cup_pos + cr @ (self.const["rest"] + rel_cup)
                    else:
                        rel_cup = rel_cand
                        self._policy_jump_streak = 0
                        self._policy_jump_prev = None
                else:
                    rel_cup = rel_cand
                    self._policy_jump_streak = 0
                    self._policy_jump_prev = None
                self._smooth_raw_world = raw_world.copy()
            elif self._smooth_raw_world is None or self.source != "wrist":
                self._policy_jump_streak = 0
                self._policy_jump_prev = None
                self._smooth_raw_world = raw_world.copy()
                rel_cup = rel_cand
            else:
                self._policy_jump_streak = 0
                self._policy_jump_prev = None
                # Approach smoothing in world frame (zero arm-motion lag) + outlier jump clamp;
                # projecting back through cr.T @ (smooth - seat) preserves exact sag-free cup-frame geometry.
                delta = raw_world - self._smooth_raw_world
                dxy = float(np.linalg.norm(delta[:2]))
                if dxy > WRIST_APPROACH_MAX_STEP_M:
                    delta = delta * (WRIST_APPROACH_MAX_STEP_M / dxy)
                alpha = WRIST_CLOSE_POS_ALPHA if float(np.linalg.norm(rel_cand)) < WRIST_CLOSE_DIST_M else WRIST_APPROACH_POS_ALPHA
                self._smooth_raw_world = self._smooth_raw_world + alpha * delta
                rel_cup = cr.T @ (self._smooth_raw_world - seat)

            # Online table-z sag bias calibration while ball is on the table (skip when carried in upright lifted cup).
            if not in_policy and not carried_cup_cand and cup_pos[2] < 0.16:
                sample_bias = float(np.clip(self._smooth_raw_world[2] - BALL_RADIUS, -0.015, 0.030))
                if self.z_bias is None:
                    self.z_bias = sample_bias
                else:
                    self.z_bias = self.z_bias_alpha * sample_bias + (1.0 - self.z_bias_alpha) * self.z_bias
            bias = 0.0 if self.z_bias is None else self.z_bias
            ball_world = np.array([
                self._smooth_raw_world[0],
                self._smooth_raw_world[1],
                max(BALL_RADIUS, self._smooth_raw_world[2] - bias),
            ])
            source = "wrist"
        elif (in_policy and self.source in ("wrist", "wrist_hold") and self.rel_cup is not None
              and float(np.linalg.norm(self.rel_cup)) < 0.065 and self._policy_miss_streak < WRIST_POLICY_HOLD_MAX):
            # Brief mid-curl blur/shadow dropout: hold cup-frame rel_cup with the moving cup instead of
            # teleporting back to stale table-height C920 (z = 2.0 cm).
            self._policy_miss_streak += 1
            rel_cup = self.rel_cup.copy()
            raw_hold = cup_pos + cr @ (self.const["rest"] + rel_cup)
            self._smooth_raw_world = raw_hold.copy()
            bias = 0.0 if self.z_bias is None else self.z_bias
            ball_world = np.array([raw_hold[0], raw_hold[1], max(BALL_RADIUS, raw_hold[2] - bias)])
            source = "wrist_hold"
        elif self.c920_ball_world is not None:
            self._smooth_raw_world = None
            self._policy_miss_streak = 0
            ball_world = self.c920_ball_world.copy()
            rel_cup = cr.T @ (ball_world - seat)
            source = "c920"
        elif self.ball_world is not None:
            self._smooth_raw_world = None
            self._policy_miss_streak = 0
            ball_world = self.ball_world.copy()
            rel_cup = cr.T @ (ball_world - seat)
            source = "hold"
        else:
            self._smooth_raw_world = None
            self._policy_miss_streak = 0
            ball_world = np.r_[cm_to_world(18.0, 0.0), BALL_RADIUS]
            rel_cup = cr.T @ (ball_world - seat)
            source = "fallback"

        same_wrist = (self.source in ("wrist", "wrist_hold")) and (source in ("wrist", "wrist_hold"))
        if self.source != source and not same_wrist:
            self.ball_vel = np.zeros(3)
            self._pos_hist = [(self._step_idx, ball_world.copy())]
        elif source in ("wrist", "wrist_hold"):
            self._pos_hist.append((self._step_idx, ball_world.copy()))
            win = VEL_WINDOW_POLICY if in_policy else VEL_WINDOW_APPROACH
            if len(self._pos_hist) > win + 1:
                self._pos_hist = self._pos_hist[-(win + 1):]
            if len(self._pos_hist) >= (2 if in_policy else 3):
                old_step, old_pos = self._pos_hist[0]
                dt_win = max(self._step_idx - old_step, 1) * self.dt
                raw_v = (ball_world - old_pos) / dt_win
                self.ball_vel = self.vel_alpha * raw_v + (1.0 - self.vel_alpha) * self.ball_vel
        elif source == "c920":
            # Only update velocity on fresh async C920 arrivals using actual elapsed time; hold between updates.
            if fresh_c920 and self._prev_c920_ball is not None:
                raw_v = (ball_world - self._prev_c920_ball) / (max(c920_dt_steps, 1) * self.dt)
                self.ball_vel = self.vel_alpha * raw_v + (1.0 - self.vel_alpha) * self.ball_vel
        else:
            self.ball_vel = np.zeros(3)

        self.ball_world, self.rel_cup, self.source = ball_world, rel_cup, source
        return ball_world, self.ball_vel, rel_cup, source

    def ball_in_cup(self):
        """(in_cup, near, tilt_deg, height_m) using perceived rel_cup, encoder cup tilt, and sag-corrected ball_z.

        Uses a vision-appropriate seated envelope (32 mm radial, -20..+35 mm z, tilt < 30 deg, height > 5 cm,
        wrist source only) matching monocular wrist.pt seated tolerance while leaving privileged PickupCPU unchanged.
        """
        import math
        from sim.pickup_env_mjx import NEAR_MIN_HEIGHT_M, NEAR_SEAT_M
        from sim.throw_model import BALL_RADIUS
        rel = self.rel_cup
        tilt = math.degrees(math.acos(float(np.clip(self.cr_enc[2, 2], -1.0, 1.0))))
        height = float(self.ball_world[2] - BALL_RADIUS)
        in_cup = (
            self.source in ("wrist", "wrist_hold")
            and height > VISION_IN_CUP_MIN_HEIGHT_M
            and math.hypot(rel[0], rel[1]) < VISION_IN_CUP_RADIAL_M
            and -VISION_IN_CUP_BELOW_M < rel[2] < VISION_IN_CUP_ABOVE_M
            and tilt < VISION_IN_CUP_MAX_TILT_DEG
        )
        near = float(np.linalg.norm(rel)) < NEAR_SEAT_M and height > NEAR_MIN_HEIGHT_M
        return in_cup, near, tilt, height

    def policy_obs(self, enc, qvel, goal, prev_action, clock=0.0):
        """Build the exact 47-dim observation expected by policies/gpu_pickup/run8_final.pkl (sim/pickup_cpu.py:120)."""
        from sim.throw_model import counts_to_angles
        c = self.const
        rot, axis = c["rot"], c["axis"]
        bw, bv, rel = self.ball_world, self.ball_vel, self.rel_cup
        cr, seat, tip = self.cr_enc, self.seat_enc, self.tip_enc
        to_ruler = (bw[:2] - axis) @ rot.T
        seen = np.r_[to_ruler, bw[2]]
        v_seen = np.r_[bv[:2] @ rot.T, bv[2]]
        # rel is already sag-free cr.T @ (ball - seat); seat - tip in cup frame depends only on jaw motor 6 (sag-free).
        ball_to_tip = rel + cr.T @ (seat - tip)
        q_goal = counts_to_angles({m + 1: float(v) for m, v in enumerate(goal)}, calibrated=True)
        return np.r_[
            enc, qvel * 0.1, (goal - 2048.0) / 1000.0, seen, v_seen * 0.5, prev_action, 1.0, clock,
            rel * 10.0, ball_to_tip * 10.0, cr[:, 2], q_goal - enc,
        ]
