"""Step 5c-A: train the C920 overhead perception model (sim/pickup_vision.C920PickupHead + DINOv2-S/14).

Input:  outputs/pickup_perception_v1/{train,val}/shard_*.npz (c920_jpeg, ball_cm, ball_c920_vis, bowl_cm, bowl_c920_vis).
Fine-tunes the last FINETUNE_BLOCKS DINOv2 blocks + final norm, mirroring Step 4b (experiments/throw/vision_train.py).
Output: policies/pickup_vision/c920.pt.

Run locally or via Modal A10G (experiments/pickup/modal_pickup_vision.py):
  .venv/bin/python -m experiments.pickup.train_c920_vision
"""

import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from sim.pickup_vision import (
    BALL_X0, BALL_XS, BALL_YS, BOWL_X0, BOWL_XS, BOWL_YS, C920_KEYPOINTS,
    C920PickupHead, c920_to_cm, load_dino_backbone,
)

DATA = config.ROOT / "outputs" / "pickup_perception_v1"
OUT = config.POLICY_DIR / "pickup_vision"
BALL_MIN_VIS = 0.25
BOWL_MIN_VIS = 0.15        # matches sim/vision_scene.MIN_VISIBLE
EPOCHS = 20
BATCH = 64
LR = 1e-3
LR_BACKBONE = 2e-5
FINETUNE_BLOCKS = 4
PATCH_P = 0.7
SEED = 0


def load_c920_split(data_dir, split):
    jpegs, ball_cm, ball_vis, bowl_cm, bowl_vis = [], [], [], [], []
    for path in sorted((data_dir / split).glob("shard_*.npz")):
        with np.load(path) as d:
            data, o = d["c920_jpeg"], d["c920_offsets"]
            ball_cm.append(d["ball_cm"])
            ball_vis.append(d["ball_c920_vis"])
            bowl_cm.append(d["bowl_cm"])
            bowl_vis.append(d["bowl_c920_vis"])
        jpegs += [data[o[i]:o[i + 1]] for i in range(len(o) - 1)]
    return (jpegs, np.concatenate(ball_cm), np.concatenate(ball_vis),
            np.concatenate(bowl_cm), np.concatenate(bowl_vis))


class C920Dataset(torch.utils.data.Dataset):
    def __init__(self, jpegs, ball_cm, ball_vis, bowl_cm, bowl_vis):
        self.jpegs = jpegs
        self.ball_cm, self.ball_vis = ball_cm, ball_vis
        self.bowl_cm, self.bowl_vis = bowl_cm, bowl_vis

    def __len__(self):
        return len(self.jpegs)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imdecode(self.jpegs[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        bv = float(self.ball_vis[i] >= BALL_MIN_VIS and np.isfinite(self.ball_cm[i, 0]))
        rv = float(self.bowl_vis[i] >= BOWL_MIN_VIS and np.isfinite(self.bowl_cm[i, 0]))
        bcm = np.nan_to_num(self.ball_cm[i], nan=0.0).astype(np.float32)
        rcm = np.nan_to_num(self.bowl_cm[i], nan=0.0).astype(np.float32)
        return (torch.from_numpy(img), torch.from_numpy(bcm), torch.tensor(bv, dtype=torch.float32),
                torch.from_numpy(rcm), torch.tensor(rv, dtype=torch.float32))


def robot_patches(x, gen):
    """Random patches & wire-like lines over the robot region (from Step 4b v3)."""
    b, _, h, w = x.shape
    u = lambda: float(torch.rand(1, generator=gen, device=x.device))  # noqa: E731
    for i in range(b):
        if u() > PATCH_P:
            continue
        for _ in range(1 + int(u() * 4)):
            colour = torch.rand(3, 1, 1, generator=gen, device=x.device)
            cx, cy = int(w * (0.3 + 0.4 * u())), int(h * 0.30 * u())
            if u() < 0.5:
                pw, ph = int(4 + 26 * u()), int(4 + 26 * u())
                x[i, :, max(cy - ph // 2, 0):cy + ph // 2, max(cx - pw // 2, 0):cx + pw // 2] = colour
            else:
                length, angle, thick = 20 + 80 * u(), 3.1416 * u(), 1 + int(2 * u())
                for t in range(int(length)):
                    px = int(cx + (t - length / 2) * np.cos(angle))
                    py = int(cy + (t - length / 2) * np.sin(angle))
                    if 0 <= px < w - thick and 0 <= py < h - thick:
                        x[i, :, py:py + thick, px:px + thick] = colour
    return x


def augment_gpu(x, gen):
    """Vectorized GPU photometric, blur, noise, glare, and robot-patch augmentation."""
    b = x.shape[0]
    r = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(b, *shape, device=x.device, generator=gen)  # noqa: E731
    x = x * r(0.55, 1.55, 1, 1, 1)
    x = (x - 0.5) * r(0.70, 1.35, 1, 1, 1) + 0.5
    x = x * r(0.85, 1.15, 3, 1, 1)
    x = x.clamp(0, 1) ** r(0.70, 1.45, 1, 1, 1)
    blur = torch.rand(b, device=x.device, generator=gen) < 0.4
    if blur.any():
        k = torch.tensor([1, 4, 6, 4, 1], device=x.device, dtype=x.dtype)
        k = (k[:, None] * k[None, :] / 256).expand(3, 1, 5, 5).contiguous()
        x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="replicate"), k, groups=3)
    x = x + torch.randn(x.shape, device=x.device, generator=gen) * r(0.0, 0.04, 1, 1, 1)
    return robot_patches(x.clamp(0, 1), gen)


def forward_batch(head, backbone, images, device, gen=None):
    x = images.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if gen is not None:
        x = augment_gpu(x, gen)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    train_bb = gen is not None and FINETUNE_BLOCKS > 0
    with torch.set_grad_enabled(train_bb), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        tokens = backbone.forward_features((x - mean) / std)["x_norm_patchtokens"]
    return head(tokens.float())


def tail_names(backbone):
    n = len(backbone.blocks)
    keep = tuple(f"blocks.{i}." for i in range(n - FINETUNE_BLOCKS, n)) + ("norm.",)
    return [k for k, _ in backbone.named_parameters() if FINETUNE_BLOCKS > 0 and k.startswith(keep)]


def loss_fn(out, ball_cm, ball_vis, bowl_cm, bowl_vis):
    loss = (F.binary_cross_entropy_with_logits(out[:, 2], ball_vis)
            + F.binary_cross_entropy_with_logits(out[:, 5], bowl_vis))
    bm = ball_vis > 0.5
    if bm.any():
        tb = torch.stack([(ball_cm[bm, 0] - BALL_X0) / BALL_XS, ball_cm[bm, 1] / BALL_YS], dim=1)
        loss = loss + 4.0 * F.smooth_l1_loss(out[bm, :2], tb, beta=0.05)
    rm = bowl_vis > 0.5
    if rm.any():
        tr = torch.stack([(bowl_cm[rm, 0] - BOWL_X0) / BOWL_XS, bowl_cm[rm, 1] / BOWL_YS], dim=1)
        loss = loss + 4.0 * F.smooth_l1_loss(out[rm, 3:5], tr, beta=0.05)
    return loss


@torch.no_grad()
def evaluate(head, backbone, loader, device):
    head.eval()
    b_err, b_zone_err, b_vis_ok = [], [], []
    r_err, r_band_err, r_vis_ok = [], [], []
    for images, ball_cm, ball_vis, bowl_cm, bowl_vis in loader:
        out = forward_batch(head, backbone, images, device)
        ball_cm, ball_vis = ball_cm.to(device), ball_vis.to(device)
        bowl_cm, bowl_vis = bowl_cm.to(device), bowl_vis.to(device)
        pb_cm, pb_p, pr_cm, pr_p = c920_to_cm(out)
        b_vis_ok += ((pb_p > 0.5) == (ball_vis > 0.5)).cpu().tolist()
        r_vis_ok += ((pr_p > 0.5) == (bowl_vis > 0.5)).cpu().tolist()
        bm = ball_vis > 0.5
        if bm.any():
            e = torch.linalg.norm(pb_cm[bm] - ball_cm[bm], dim=1).cpu().numpy()
            t = ball_cm[bm].cpu().numpy()
            in_zone = (t[:, 0] >= 10.0) & (t[:, 0] <= 25.0)
            b_err += e.tolist()
            b_zone_err += e[in_zone].tolist()
        rm = bowl_vis > 0.5
        if rm.any():
            e = torch.linalg.norm(pr_cm[rm] - bowl_cm[rm], dim=1).cpu().numpy()
            t = bowl_cm[rm].cpu().numpy()
            line = np.hypot(t[:, 0] + 2.616, t[:, 1]) - 2.616
            r_err += e.tolist()
            r_band_err += e[(line >= 30.0) & (line <= 37.0)].tolist()
    head.train()
    be, bze, re, rbe = map(np.array, (b_err, b_zone_err, r_err, r_band_err))
    return {
        "ball_med_cm": float(np.median(be)) if len(be) else np.nan,
        "ball_p90_cm": float(np.percentile(be, 90)) if len(be) else np.nan,
        "ball_zone_med_cm": float(np.median(bze)) if len(bze) else np.nan,
        "ball_vis_acc": float(np.mean(b_vis_ok)),
        "bowl_med_cm": float(np.median(re)) if len(re) else np.nan,
        "bowl_band_med_cm": float(np.median(rbe)) if len(rbe) else np.nan,
        "bowl_vis_acc": float(np.mean(r_vis_ok)),
    }


def main(data_dir=DATA, out_dir=OUT, workers=4, on_epoch=None):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(SEED)
    gen = torch.Generator(device=device).manual_seed(SEED)
    train = load_c920_split(data_dir, "train")
    val = load_c920_split(data_dir, "val")
    print(f"C920 train {len(train[0])} frames (ball vis {(train[2] >= BALL_MIN_VIS).mean():.0%}, "
          f"bowl vis {(train[4] >= BOWL_MIN_VIS).mean():.0%}), val {len(val[0])}, device {device}", flush=True)

    loader_kw = dict(batch_size=BATCH, num_workers=workers, pin_memory=(device == "cuda"),
                     persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(
        C920Dataset(*train), shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(SEED), **loader_kw)
    val_loader = torch.utils.data.DataLoader(C920Dataset(*val), shuffle=False, **loader_kw)

    backbone = load_dino_backbone(device)
    tail = tail_names(backbone)
    tail_params = [p for k, p in backbone.named_parameters() if k in tail]
    for p_ in tail_params:
        p_.requires_grad_(True)
    head = C920PickupHead(keypoints=C920_KEYPOINTS).to(device)
    groups = [{"params": head.parameters(), "lr": LR}]
    if tail_params:
        groups.append({"params": tail_params, "lr": LR_BACKBONE})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=EPOCHS * len(train_loader), pct_start=0.05)

    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = float("inf")
    t0 = time.time()
    for epoch in range(EPOCHS):
        losses = []
        for images, ball_cm, ball_vis, bowl_cm, bowl_vis in train_loader:
            ball_cm, ball_vis = ball_cm.to(device, non_blocking=True), ball_vis.to(device, non_blocking=True)
            bowl_cm, bowl_vis = bowl_cm.to(device, non_blocking=True), bowl_vis.to(device, non_blocking=True)
            out = forward_batch(head, backbone, images, device, gen)
            loss = loss_fn(out, ball_cm, ball_vis, bowl_cm, bowl_vis)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        metrics = evaluate(head, backbone, val_loader, device)
        metrics.update(epoch=epoch, train_loss=float(np.mean(losses)), minutes=(time.time() - t0) / 60.0)
        history.append(metrics)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()}), flush=True)
        state = backbone.state_dict()
        payload = {
            "head": head.state_dict(),
            "backbone_tail": {k: state[k] for k in tail},
            "keypoints": C920_KEYPOINTS,
            "finetune_blocks": FINETUNE_BLOCKS,
            "history": history,
        }
        torch.save(payload, out_dir / "c920_last.pt")
        score = metrics["ball_zone_med_cm"] + 0.5 * metrics["bowl_band_med_cm"]
        if score < best_score:
            best_score = score
            torch.save(payload, out_dir / "c920.pt")
        if on_epoch is not None:
            on_epoch()
    print(f"saved {out_dir / 'c920.pt'} (best score = {best_score:.3f})", flush=True)


if __name__ == "__main__":
    main()
