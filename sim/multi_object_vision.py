"""Step 7 class-agnostic wrist and overhead perception, plus the real-arm actor inputs."""

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.pickup_rl import ActorInputs
from sim.pickup_vision import (
    BALL_X0,
    BALL_XS,
    BALL_YS,
    C920_KEYPOINTS,
    WRIST_H,
    WRIST_KEYPOINTS,
    WRIST_SCALE_M,
    WRIST_W,
    C920PickupHead,
    WristBallNet,
    load_dino_backbone,
)
from sim.vision_model import GRID_H, GRID_W, HEIGHT, WIDTH, normalize_images

EXTENT_SCALE_M = 0.05
OBS_DIM = 45


class WristObjectNet(WristBallNet):
    """Wrist RGB (B, 3, 120, 160) in [0, 1] -> (B, 7).

    Output order is cup-seat COM divided by 0.10 m, full object-frame extents divided
    by 0.05 m, and the visibility logit. Full lengths are invariant to axis reversal.
    """

    def __init__(self, height=WRIST_H, width=WRIST_W, keypoints=WRIST_KEYPOINTS):
        super().__init__(height, width, keypoints)
        self.head[-1] = nn.Linear(self.head[-1].in_features, 7)

    def load_wrist_ball_init(self, ckpt_path):
        """Read the Step 5 wrist checkpoint and copy its shared convolution and normalization layers."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        conv = {
            name.removeprefix("conv."): value
            for name, value in ckpt["model"].items()
            if name.startswith("conv.")
        }
        self.conv.load_state_dict(conv)

    def forward(self, x):
        out = super().forward(x)
        return torch.cat((out[:, :3], F.softplus(out[:, 3:6]), out[:, 6:7]), dim=1)


def wrist_object_to_m(out):
    """Decode a batch to cup-seat COM in metres, full extents in metres, and visibility probabilities."""
    return out[:, :3] * WRIST_SCALE_M, out[:, 3:6] * EXTENT_SCALE_M, torch.sigmoid(out[:, 6])


def _rgb_frame(frame_uint8, order):
    if order == "rgb":
        return frame_uint8
    if order == "bgr":
        return cv2.cvtColor(frame_uint8, cv2.COLOR_BGR2RGB)
    raise ValueError("order must be 'rgb' or 'bgr'")


class WristObjectEstimator:
    """One undistorted RGB or BGR frame -> (rel_m (3,), extents_m (3,), p_vis)."""

    def __init__(self, ckpt_path, device="cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.net = WristObjectNet(
            height=ckpt.get("height", WRIST_H),
            width=ckpt.get("width", WRIST_W),
            keypoints=ckpt.get("keypoints", WRIST_KEYPOINTS),
        ).to(device=self.device, memory_format=torch.channels_last)
        self.net.load_state_dict(ckpt["model"])
        self.net.eval()

    @torch.inference_mode()
    def __call__(self, frame_uint8, order="rgb"):
        rgb = _rgb_frame(frame_uint8, order)
        small = cv2.resize(rgb, (self.net.width, self.net.height), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small).to(self.device)[None].permute(0, 3, 1, 2).float().div_(255.0)
        rel_m, extents_m, p = wrist_object_to_m(self.net(x))
        return rel_m[0].cpu().numpy(), extents_m[0].cpu().numpy(), float(p[0])


class C920ObjectHead(C920PickupHead):
    """DINOv2 patch tokens -> object (xy_cm, vis logit, diameter_cm), bowl (xy_cm, vis logit).

    Accepts a batch of flattened token sequences or grids in (B, GRID_H, GRID_W, C) order.
    Coordinates use the ruler frame, with x measured from the base edge.
    """

    def __init__(self, channels=384, hidden=128, keypoints=C920_KEYPOINTS):
        super().__init__(channels, hidden, keypoints)
        self.mlp[-1] = nn.Linear(self.mlp[-1].in_features, 7)

    def forward(self, tokens):
        if tokens.ndim == 4:
            if tokens.shape[1:3] != (GRID_H, GRID_W):
                raise ValueError(f"Expected a {GRID_H} by {GRID_W} DINOv2 patch grid")
            tokens = tokens.flatten(1, 2)
        out = super().forward(tokens)
        return torch.cat((out[:, :3], F.softplus(out[:, 3:4]), out[:, 4:]), dim=1)


class C920ObjectEstimator:
    """One C920 RGB or BGR frame -> obj_cm, obj_vis, obj_diam_cm, bowl_cm and bowl_vis."""

    def __init__(self, ckpt_path, device=None):
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.head = C920ObjectHead(
            hidden=ckpt.get("hidden", 128),
            keypoints=ckpt.get("keypoints", C920_KEYPOINTS),
        ).to(self.device)
        self.head.load_state_dict(ckpt["head"])
        self.head.eval()
        self.backbone = load_dino_backbone(self.device)
        if tail := ckpt.get("backbone_tail"):
            unexpected = set(tail) - set(self.backbone.state_dict())
            if unexpected:
                raise ValueError(f"Checkpoint backbone keys not in DINOv2: {sorted(unexpected)[:3]}")
            self.backbone.load_state_dict(tail, strict=False)

    @torch.inference_mode()
    def __call__(self, frame_uint8, order="rgb"):
        rgb = _rgb_frame(frame_uint8, order)
        image = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        x = normalize_images(torch.from_numpy(image)[None].to(self.device))
        tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        ox, oy, obj_logit, diam, bx, by, bowl_logit = self.head(tokens)[0]
        return {
            "obj_cm": (float(ox), float(oy)),
            "obj_vis": float(obj_logit.sigmoid()),
            "obj_diam_cm": float(diam),
            "bowl_cm": (float(bx), float(by)),
            "bowl_vis": float(bowl_logit.sigmoid()),
        }


def c920_object_input(out, age):
    """Convert the latest C920ObjectEstimator result to the Step 6 five-value camera input."""
    from sim.pickup_e2e import c920_input

    step6 = None if out is None else {"ball_cm": out["obj_cm"], "ball_vis": out["obj_vis"]}
    return c920_input(step6, age)


class MultiObjectActorInputs(ActorInputs):
    """Build a 45-value observation using the cameras, encoders, joint speeds and goal counts."""

    def __call__(self, wrist_rel, wrist_extents, wrist_p, c920_in, enc, qvel, goal):
        pickup = super().__call__(wrist_rel, wrist_p, c920_in, enc, qvel, goal)
        extents = np.asarray(wrist_extents, dtype=np.float32) / EXTENT_SCALE_M
        return np.concatenate((pickup[:3], extents, pickup[3:]))


def actor_obs_jax(wrist_rel, wrist_extents, wrist_p, c920_in, enc, qvel, goal, seat_world, cup_rotation, q_goal):
    """JIT-compatible equivalent of MultiObjectActorInputs.

    Compute seat_world and cup_rotation with encoder FK, and q_goal with the calibrated
    count mapping without plant lift offset. Pass the normalized five-value C920 input.
    """
    import jax.numpy as jnp

    import config
    from sim.throw_frame import ruler_heading

    axis, heading = ruler_heading()
    c, s = math.cos(-heading), math.sin(-heading)
    # Capture immutable scalars in the trace. The cached calibration array is
    # also used by double-precision MuJoCo/MJX callers in the same process.
    axis_x, axis_y = map(float, axis)
    x, y = seat_world[0] - axis_x, seat_world[1] - axis_y
    seat_x_cm = (c * x - s * y + axis_x - config.THROW_F3_EDGE_X) * 100
    seat_y_cm = (s * x + c * y + axis_y) * 100
    seat = jnp.stack(((seat_x_cm - BALL_X0) / BALL_XS, seat_y_cm / BALL_YS, seat_world[2] * 10))
    return jnp.concatenate((
        wrist_rel / WRIST_SCALE_M,
        wrist_extents / EXTENT_SCALE_M,
        jnp.reshape(wrist_p, (1,)),
        c920_in,
        enc,
        qvel * 0.1,
        (goal - 2048.0) / 1000.0,
        seat,
        cup_rotation[:, 0],
        cup_rotation[:, 2],
        q_goal - enc,
    )).astype(jnp.float32)
