"""Step 4b, step 3: train the frame -> bowl (X, Y) head on rendered frames only (sim/vision_model.py).

Data: outputs/vision_data/{train,val} (experiments/throw/vision_data.py). Validation scenes have unseen textures.
Augmentation (on the GPU, per batch): exposure / contrast / gamma, per-channel white balance, blown highlights,
blur, sensor noise. The renders stay pinhole; the C920's mild distortion is not modelled (noted, plans/throw.md).
Loss: smooth L1 on (X, Y) (normalized) for frames with a visible bowl + BCE on "visible".
v3 (2026-11-21): the last FINETUNE_BLOCKS DINOv2 blocks + its final norm are trained too (LR_BACKBONE), and random
patches / wire-like lines are drawn over the robot's area (the real arm has wires, tape, a different camera mount).
Output: policies/vision_4b/head.pt (head weights + metrics), and the validation errors in cm.
Run: .venv/bin/python -m experiments.throw.vision_train
"""

import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from sim.vision_model import X0, XS, YS, Head, load_backbone, normalize_images, to_cm

DATA = config.ROOT / "outputs" / "vision_data"
OUT = config.POLICY_DIR / "vision_4b"
EPOCHS = 20
BATCH = 64
LR = 1e-3
LR_BACKBONE = 2e-5
FINETUNE_BLOCKS = 4       # 0 = frozen backbone (runs v1, v2)
PATCH_P = 0.7             # share of training frames with patches / lines over the robot's area
SEED = 0


def load_split(split):
    """All frames of a split: list of JPEG byte arrays, xy (N, 2) cm (NaN = none), visible share."""
    jpegs, xy, vis = [], [], []
    for path in sorted((DATA / split).glob("shard_*.npz")):
        with np.load(path) as d:
            # Read each array ONCE: d["jpeg"] re-reads the whole array from disk on every access, and the first
            # version did that per frame, keeping 400 full copies per shard alive (killed by the OS, 2026-11-20).
            data, o = d["jpeg"], d["offsets"]
            xy.append(d["xy_cm"])
            vis.append(d["visible_share"])
        jpegs += [data[o[i]:o[i + 1]] for i in range(len(o) - 1)]      # views into the one shard array
    return jpegs, np.concatenate(xy), np.concatenate(vis)


class Frames(torch.utils.data.Dataset):
    """JPEG frames -> (uint8 RGB tensor H x W x 3, xy cm). Decoded in DataLoader workers (Neon: keep the GPU fed)."""

    def __init__(self, jpegs, xy):
        self.jpegs, self.xy = jpegs, xy

    def __len__(self):
        return len(self.jpegs)

    def __getitem__(self, i):
        image = cv2.cvtColor(cv2.imdecode(self.jpegs[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(image), torch.from_numpy(self.xy[i])


def augment(x, gen):
    """x: (B, 3, H, W) in [0, 1] on the device."""
    b = x.shape[0]
    r = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(b, *shape, device=x.device, generator=gen)  # noqa: E731
    x = x * r(0.6, 1.6, 1, 1, 1)                                     # exposure (also clips highlights below)
    x = (x - 0.5) * r(0.7, 1.3, 1, 1, 1) + 0.5                       # contrast
    x = x * r(0.85, 1.15, 3, 1, 1)                                   # white balance
    x = x.clamp(0, 1) ** r(0.7, 1.4, 1, 1, 1)                        # gamma
    blur = torch.rand(b, device=x.device, generator=gen) < 0.4
    if blur.any():
        k = torch.tensor([1, 4, 6, 4, 1], device=x.device, dtype=x.dtype)
        k = (k[:, None] * k[None, :] / 256).expand(3, 1, 5, 5).contiguous()
        x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="replicate"), k, groups=3)
    x = x + torch.randn(x.shape, device=x.device, generator=gen) * r(0.0, 0.04, 1, 1, 1)
    return robot_patches(x.clamp(0, 1), gen)


def robot_patches(x, gen):
    """v3: random small rectangles and thin lines in the upper-middle of the frame (where the robot stands, given the
    photo rule): the head must anchor on the rigid base / cup shape, not on clean CAD pixels."""
    b, _, h, w = x.shape
    u = lambda: float(torch.rand(1, generator=gen, device=x.device))   # noqa: E731
    for i in range(b):
        if u() > PATCH_P:
            continue
        for _ in range(1 + int(u() * 4)):
            colour = torch.rand(3, 1, 1, generator=gen, device=x.device)
            cx, cy = int(w * (0.3 + 0.4 * u())), int(h * 0.45 * u())
            if u() < 0.5:                                            # a patch (tape, a sticker, a shadow)
                pw, ph = int(4 + 26 * u()), int(4 + 26 * u())
                x[i, :, max(cy - ph // 2, 0):cy + ph // 2, max(cx - pw // 2, 0):cx + pw // 2] = colour
            else:                                                    # a wire: a thin line
                length, angle, thick = 20 + 80 * u(), 3.1416 * u(), 1 + int(2 * u())
                for t in range(int(length)):
                    px = int(cx + (t - length / 2) * np.cos(angle))
                    py = int(cy + (t - length / 2) * np.sin(angle))
                    if 0 <= px < w - thick and 0 <= py < h - thick:
                        x[i, :, py:py + thick, px:px + thick] = colour
    return x


def forward(head, backbone, images, device, gen=None):
    """images: (B, H, W, 3) uint8 -> head output (B, 3). The frozen backbone runs in bfloat16 on CUDA (Neon)."""
    x = images.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if gen is not None:
        x = augment(x, gen)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    train_backbone = gen is not None and FINETUNE_BLOCKS > 0
    with torch.set_grad_enabled(train_backbone), torch.autocast("cuda", dtype=torch.bfloat16,
                                                                  enabled=(device == "cuda")):
        tokens = backbone.forward_features((x - mean) / std)["x_norm_patchtokens"]
    return head(tokens.float())


def tail_names(backbone):
    """Names of the fine-tuned backbone parameters: the last FINETUNE_BLOCKS blocks and the final norm."""
    n = len(backbone.blocks)
    keep = tuple(f"blocks.{i}." for i in range(n - FINETUNE_BLOCKS, n)) + ("norm.",)
    return [k for k, _ in backbone.named_parameters() if FINETUNE_BLOCKS > 0 and k.startswith(keep)]


def loss_fn(out, target, visible):
    loss = F.binary_cross_entropy_with_logits(out[:, 2], visible.float())
    if visible.any():
        t = torch.stack([(target[visible, 0] - X0) / XS, target[visible, 1] / YS], dim=1)
        loss = loss + 4 * F.smooth_l1_loss(out[visible, :2], t, beta=0.05)
    return loss


@torch.no_grad()
def evaluate(head, backbone, loader, device):
    head.eval()
    errors, vis_ok, inband = [], [], []
    for images, target in loader:
        out = forward(head, backbone, images, device)
        target = target.to(device)
        visible = ~torch.isnan(target[:, 0])
        pred, p = to_cm(out)
        vis_ok += ((p > 0.5) == visible).cpu().tolist()
        if visible.any():
            e = torch.linalg.norm(pred[visible] - target[visible], dim=1).cpu().numpy()
            t = target[visible].cpu().numpy()
            line = np.hypot(t[:, 0] + 2.616, t[:, 1]) - 2.616
            errors += e.tolist()
            inband += ((line >= 30) & (line <= 37)).tolist()
    head.train()
    e, inband = np.array(errors), np.array(inband, bool)
    band = e[inband]
    return {"median_cm": float(np.median(e)), "p90_cm": float(np.percentile(e, 90)), "max_cm": float(e.max()),
            "band_median_cm": float(np.median(band)), "band_p90_cm": float(np.percentile(band, 90)),
            "band_max_cm": float(band.max()), "band_n": int(inband.sum()), "visible_accuracy": float(np.mean(vis_ok))}


def main(data_dir=DATA, out_dir=OUT, workers=0, on_epoch=None):
    global DATA
    DATA = data_dir
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(SEED)
    gen = torch.Generator(device=device).manual_seed(SEED)
    train, val = load_split("train"), load_split("val")
    print(f"train {len(train[0])} frames, val {len(val[0])} frames, device {device}, workers {workers}", flush=True)
    loader_args = dict(batch_size=BATCH, num_workers=workers, pin_memory=(device == "cuda"),
                       persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(Frames(*train[:2]), shuffle=True, drop_last=True,
                                               generator=torch.Generator().manual_seed(SEED), **loader_args)
    val_loader = torch.utils.data.DataLoader(Frames(*val[:2]), shuffle=False, **loader_args)
    backbone = load_backbone(device)
    tail = tail_names(backbone)
    tail_params = [p for k, p in backbone.named_parameters() if k in tail]
    for p_ in tail_params:
        p_.requires_grad_(True)
    head = Head().to(device)
    groups = [{"params": head.parameters(), "lr": LR}]
    if tail_params:
        groups.append({"params": tail_params, "lr": LR_BACKBONE})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=EPOCHS * len(train_loader), pct_start=0.05)
    print(f"fine-tuned backbone tensors: {len(tail)}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.time()
    for epoch in range(EPOCHS):
        losses = []
        for images, target in train_loader:
            target = target.to(device, non_blocking=True)
            out = forward(head, backbone, images, device, gen)
            loss = loss_fn(out, target, ~torch.isnan(target[:, 0]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        metrics = evaluate(head, backbone, val_loader, device)
        metrics.update(epoch=epoch, train_loss=float(np.mean(losses)), minutes=(time.time() - t0) / 60)
        history.append(metrics)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()}), flush=True)
        state = backbone.state_dict()
        torch.save({"head": head.state_dict(), "backbone_tail": {k: state[k] for k in tail}, "history": history,
                    "epochs": EPOCHS, "finetune_blocks": FINETUNE_BLOCKS}, out_dir / "head.pt")
        if on_epoch is not None:
            on_epoch()
    print("saved", out_dir / "head.pt", flush=True)


if __name__ == "__main__":
    main()
