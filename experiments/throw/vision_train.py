"""Step 4b, step 3: train the frame -> bowl (X, Y) head on rendered frames only (sim/vision_model.py).

Data: outputs/vision_data/{train,val} (experiments/throw/vision_data.py). Validation scenes have unseen textures.
Augmentation (on the GPU, per batch): exposure / contrast / gamma, per-channel white balance, blown highlights,
blur, sensor noise. The renders stay pinhole; the C920's mild distortion is not modelled (noted, plans/throw.md).
Loss: smooth L1 on (X, Y) (normalized) for frames with a visible bowl + BCE on "visible".
Output: policies/vision_4b/head.pt (head weights + metrics), and the validation errors in cm.
Run: .venv/bin/python -m experiments.throw.vision_train
"""

import json
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from sim.vision_model import X0, XS, YS, Head, load_backbone, normalize_images, to_cm

DATA = config.ROOT / "outputs" / "vision_data"
OUT = config.POLICY_DIR / "vision_4b"
EPOCHS = 6
BATCH = 64
LR = 1e-3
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


def decode(jpegs, idx):
    return np.stack([cv2.cvtColor(cv2.imdecode(jpegs[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for i in idx])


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
        k = (k[:, None] * k[None, :] / 256).expand(3, 1, 5, 5)
        x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="replicate"), k, groups=3)
    x = x + torch.randn(x.shape, device=x.device, generator=gen) * r(0.0, 0.04, 1, 1, 1)
    return x.clamp(0, 1)


def batches(n, gen_np, shuffle=True):
    idx = gen_np.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, BATCH):
        yield idx[i:i + BATCH]


def run(head, backbone, jpegs, xy, idx, device, gen=None):
    images = torch.from_numpy(decode(jpegs, idx)).to(device)
    x = images.permute(0, 3, 1, 2).float() / 255.0
    if gen is not None:
        x = augment(x, gen)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        tokens = backbone.forward_features((x - mean) / std)["x_norm_patchtokens"]
    out = head(tokens)
    target = torch.from_numpy(xy[idx]).to(device)
    visible = ~torch.isnan(target[:, 0])
    return out, target, visible


def loss_fn(out, target, visible):
    loss = F.binary_cross_entropy_with_logits(out[:, 2], visible.float())
    if visible.any():
        t = torch.stack([(target[visible, 0] - X0) / XS, target[visible, 1] / YS], dim=1)
        loss = loss + 4 * F.smooth_l1_loss(out[visible, :2], t, beta=0.05)
    return loss


@torch.no_grad()
def evaluate(head, backbone, jpegs, xy, device):
    head.eval()
    errors, vis_ok, inband = [], [], []
    rng = np.random.default_rng(0)
    for idx in batches(len(jpegs), rng, shuffle=False):
        out, target, visible = run(head, backbone, jpegs, xy, idx, device)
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


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    gen = torch.Generator(device=device).manual_seed(SEED)
    gen_np = np.random.default_rng(SEED)
    train, val = load_split("train"), load_split("val")
    print(f"train {len(train[0])} frames, val {len(val[0])} frames, device {device}", flush=True)
    backbone = load_backbone(device)
    head = Head().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * math.ceil(len(train[0]) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    OUT.mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.time()
    for epoch in range(EPOCHS):
        losses = []
        for idx in batches(len(train[0]), gen_np):
            out, target, visible = run(head, backbone, *train[:2], idx, device, gen)
            loss = loss_fn(out, target, visible)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss))
        metrics = evaluate(head, backbone, *val[:2], device)
        metrics.update(epoch=epoch, train_loss=float(np.mean(losses)), minutes=(time.time() - t0) / 60)
        history.append(metrics)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()}), flush=True)
        torch.save({"head": head.state_dict(), "history": history, "epochs": EPOCHS}, OUT / "head.pt")
    print("saved", OUT / "head.pt")


if __name__ == "__main__":
    main()
