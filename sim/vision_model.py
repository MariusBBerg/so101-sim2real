"""Step 4b: one C920 frame -> bowl (X, Y) cm and "bowl visible" (plans/throw.md). Trained on renders only
(experiments/throw/vision_train.py); used by the real gate and throw scripts.

Backbone: DINOv2-small (frozen, torch.hub 'facebookresearch/dinov2'), input 448 x 252 (32 x 18 patches of 14 px).
Head (trained): the patch tokens as a 384-channel map -> two convs -> (a) a spatial softmax: K keypoints, each the
expected (u, v) of its attention map (keeps WHERE things are, which global average pooling throws away; Neon), and
(b) a pooled feature vector -> an MLP -> (X, Y) normalized and a visibility logit.
Labels: x_cm from the base edge, y_cm (+ = robot's left). Normalized as (x - X0) / XS, y / YS.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

WIDTH, HEIGHT = 448, 252
GRID_W, GRID_H = WIDTH // 14, HEIGHT // 14
X0, XS, YS = 32.0, 12.0, 20.0
KEYPOINTS = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_backbone(device):
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    backbone.eval().requires_grad_(False)
    return backbone.to(device)


class Head(nn.Module):
    def __init__(self, channels=384, hidden=128, keypoints=KEYPOINTS):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.attention = nn.Conv2d(hidden, keypoints, 1)
        v, u = torch.meshgrid(torch.linspace(-1, 1, GRID_H), torch.linspace(-1, 1, GRID_W), indexing="ij")
        self.register_buffer("u", u.reshape(1, 1, -1))
        self.register_buffer("v", v.reshape(1, 1, -1))
        self.mlp = nn.Sequential(nn.Linear(keypoints * 3 + hidden, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, 3))

    def forward(self, tokens):
        """tokens: (B, GRID_H * GRID_W, 384) DINOv2 patch tokens -> (B, 3): x, y (normalized), visibility logit."""
        b = tokens.shape[0]
        fmap = tokens.transpose(1, 2).reshape(b, -1, GRID_H, GRID_W)
        h = self.conv(fmap)
        logits = self.attention(h).flatten(2)                              # (B, K, H*W)
        weights = F.softmax(logits, dim=-1)
        ku, kv = (weights * self.u).sum(-1), (weights * self.v).sum(-1)    # expected keypoint positions
        peak = logits.max(-1).values - logits.logsumexp(-1)                # how sharp each keypoint is
        pooled = h.mean((2, 3))
        return self.mlp(torch.cat([ku, kv, peak, pooled], dim=1))


def normalize_images(images_uint8):
    """(B, H, W, 3) uint8 RGB tensor -> (B, 3, H, W) float, ImageNet-normalized."""
    x = images_uint8.permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def to_cm(out):
    """Head output -> (x_cm, y_cm) tensor (B, 2) and visibility probability (B,)."""
    return torch.stack([out[:, 0] * XS + X0, out[:, 1] * YS], dim=1), torch.sigmoid(out[:, 2])


class Estimator:
    """Frame -> (x_cm, y_cm, p_visible). For the real scripts: a frame of any size (resized to 448 x 252). The
    colour order must be stated: order="bgr" for cv2.imread() / VideoCapture.read() frames, "rgb" otherwise (a
    swapped order turns the red bowl blue; review 2026-11-20)."""

    def __init__(self, head_path, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.backbone = load_backbone(self.device)
        self.head = Head().to(self.device)
        checkpoint = torch.load(head_path, map_location=self.device)
        self.head.load_state_dict(checkpoint["head"])
        tail = checkpoint.get("backbone_tail", {})          # v3 on: the fine-tuned last blocks of DINOv2
        if tail:
            missing = set(tail) - set(self.backbone.state_dict())
            if missing:
                raise ValueError(f"Checkpoint backbone keys not in DINOv2: {sorted(missing)[:3]}")
            self.backbone.load_state_dict(tail, strict=False)
        self.head.eval()

    @torch.no_grad()
    def __call__(self, frame_uint8, order):
        import cv2
        if order not in ("rgb", "bgr"):
            raise ValueError("order must be 'rgb' or 'bgr'")
        if order == "bgr":
            frame_uint8 = cv2.cvtColor(frame_uint8, cv2.COLOR_BGR2RGB)
        image = cv2.resize(frame_uint8, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        x = normalize_images(torch.from_numpy(image)[None].to(self.device))
        tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        xy, p = to_cm(self.head(tokens))
        return float(xy[0, 0]), float(xy[0, 1]), float(p[0])
