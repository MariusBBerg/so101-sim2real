"""Step 5c-A: train the 30 Hz wrist-camera CNN (sim/pickup_vision.WristBallNet) locally on MPS (or CUDA).

Input:  outputs/pickup_perception_v1/{train,val}/shard_*.npz (wrist_jpeg, ball_cup_m, ball_wrist_vis).
Augmentations: sim/image_augment.augment_wrist (zip-tie heads, glare, dark exposure, vignette, blur, noise, JPEG)
applied on-the-fly in DataLoader workers before resizing to 160x120.
Output: policies/pickup_vision/wrist.pt (best val grasp_med_mm checkpoint + history).

Run from repo root:  .venv/bin/python -m experiments.pickup.train_wrist_vision
"""

import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from sim.image_augment import augment_wrist
from sim.pickup_vision import WRIST_H, WRIST_KEYPOINTS, WRIST_SCALE_M, WRIST_W, WristBallNet, wrist_to_m

DATA = config.ROOT / "outputs" / "pickup_perception_v1"
OUT = config.POLICY_DIR / "pickup_vision"
VIS_THRESH = 0.20          # ball_wrist_vis >= this counts as visible
EPOCHS = 30
BATCH = 128
LR = 2e-3
SEED = 0


def load_wrist_split(data_dir, split):
    jpegs, rel_m, vis = [], [], []
    for path in sorted((data_dir / split).glob("shard_*.npz")):
        with np.load(path) as d:
            data, o = d["wrist_jpeg"], d["wrist_offsets"]
            rel_m.append(d["ball_cup_m"])
            vis.append(d["ball_wrist_vis"])
        jpegs += [data[o[i]:o[i + 1]] for i in range(len(o) - 1)]
    return jpegs, np.concatenate(rel_m), np.concatenate(vis)


class WristDataset(torch.utils.data.Dataset):
    def __init__(self, jpegs, rel_m, vis, augment=False, seed=0):
        self.jpegs, self.rel_m, self.vis = jpegs, rel_m, vis
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.jpegs)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imdecode(self.jpegs[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        small = cv2.resize(img, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        if self.augment:
            rng = np.random.default_rng(self.seed + i) if self.seed is not None else np.random.default_rng()
            small = augment_wrist(small, rng)
        x = torch.from_numpy(small).permute(2, 0, 1).float().div_(255.0)
        v = float(self.vis[i] >= VIS_THRESH and np.isfinite(self.rel_m[i, 0]))
        rel = np.nan_to_num(self.rel_m[i], nan=0.0).astype(np.float32)
        return x, torch.from_numpy(rel), torch.tensor(v, dtype=torch.float32)


def loss_fn(out, rel_m, vis):
    loss = F.binary_cross_entropy_with_logits(out[:, 3], vis)
    mask = vis > 0.5
    if mask.any():
        target = rel_m[mask] / WRIST_SCALE_M
        dist_m = torch.linalg.norm(rel_m[mask], dim=1)
        # Upweight the pinch/grasp zone (< 8 cm from seat) 2x for sub-2 mm accuracy where it matters most.
        w = torch.where(dist_m < 0.08, 2.0, 1.0).unsqueeze(1)
        reg = (F.smooth_l1_loss(out[mask, :3], target, beta=0.05, reduction="none") * w).mean()
        loss = loss + 6.0 * reg
    return loss


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    errs_all, errs_grasp, errs_seated, vis_ok = [], [], [], []
    for x, rel_m, vis in loader:
        x, rel_m, vis = x.to(device), rel_m.to(device), vis.to(device)
        pred_m, p = wrist_to_m(net(x))
        vis_ok += ((p > 0.5) == (vis > 0.5)).cpu().tolist()
        mask = vis > 0.5
        if mask.any():
            e_mm = (torch.linalg.norm(pred_m[mask] - rel_m[mask], dim=1) * 1000.0).cpu().numpy()
            d_m = torch.linalg.norm(rel_m[mask], dim=1).cpu().numpy()
            errs_all += e_mm.tolist()
            errs_grasp += e_mm[d_m < 0.08].tolist()
            errs_seated += e_mm[d_m < 0.03].tolist()
    net.train()
    ea, eg, es = np.array(errs_all), np.array(errs_grasp), np.array(errs_seated)
    return {
        "vis_acc": float(np.mean(vis_ok)),
        "all_med_mm": float(np.median(ea)) if len(ea) else np.nan,
        "all_p90_mm": float(np.percentile(ea, 90)) if len(ea) else np.nan,
        "grasp_med_mm": float(np.median(eg)) if len(eg) else np.nan,
        "grasp_p90_mm": float(np.percentile(eg, 90)) if len(eg) else np.nan,
        "seated_med_mm": float(np.median(es)) if len(es) else np.nan,
        "grasp_n": int(len(eg)),
    }


def _load_splits(data_dirs, split):
    parts = [load_wrist_split(d, split) for d in data_dirs]
    return ([j for p in parts for j in p[0]], np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]))


def main(data_dir=DATA, out_dir=OUT, workers=4, on_epoch=None, extra_data_dirs=(), init=None, epochs=EPOCHS, lr=LR,
         out_name="wrist.pt"):
    """The defaults reproduce v2's training. Step 6 wrist v3 (experiments/rl_pickup/train_wrist_v3.py): extra data
    dirs, init = a checkpoint to fine-tune from, fewer epochs, a lower LR and out_name = "wrist_v3.pt" (never over
    the frozen wrist.pt)."""
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(SEED)
    dirs = [data_dir, *extra_data_dirs]
    train_data = _load_splits(dirs, "train")
    val_data = _load_splits(dirs, "val")
    print(f"Wrist train {len(train_data[0])} frames (vis {(train_data[2] >= VIS_THRESH).mean():.0%}), "
          f"val {len(val_data[0])} frames, device {device}, workers {workers}", flush=True)

    loader_kw = dict(batch_size=BATCH, num_workers=workers, pin_memory=(device == "cuda"),
                     persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(
        WristDataset(*train_data, augment=True, seed=None), shuffle=True, drop_last=True, **loader_kw)
    val_loader = torch.utils.data.DataLoader(
        WristDataset(*val_data, augment=False), shuffle=False, **loader_kw)
    val_aug_loader = torch.utils.data.DataLoader(
        WristDataset(*val_data, augment=True, seed=77_000), shuffle=False, **loader_kw)

    net = WristBallNet(WRIST_H, WRIST_W, WRIST_KEYPOINTS).to(device)
    if init is not None:
        net.load_state_dict(torch.load(init, map_location=device, weights_only=False)["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.05)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        losses = []
        for x, rel_m, vis in train_loader:
            x, rel_m, vis = x.to(device, non_blocking=True), rel_m.to(device, non_blocking=True), vis.to(device, non_blocking=True)
            loss = loss_fn(net(x), rel_m, vis)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        metrics = evaluate(net, val_loader, device)
        aug_m = evaluate(net, val_aug_loader, device)
        metrics.update(
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            aug_vis_acc=aug_m["vis_acc"],
            aug_grasp_med_mm=aug_m["grasp_med_mm"],
            aug_seated_med_mm=aug_m["seated_med_mm"],
            minutes=(time.time() - t0) / 60.0,
        )
        history.append(metrics)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()}), flush=True)
        payload = {
            "model": net.state_dict(),
            "height": WRIST_H,
            "width": WRIST_W,
            "keypoints": WRIST_KEYPOINTS,
            "scale_m": WRIST_SCALE_M,
            "vis_thresh": VIS_THRESH,
            "history": history,
        }
        torch.save(payload, out_dir / out_name.replace(".pt", "_last.pt"))
        score = 0.5 * (metrics["grasp_med_mm"] + aug_m["grasp_med_mm"])
        if score < best_score:
            best_score = score
            torch.save(payload, out_dir / out_name)
        if on_epoch is not None:
            on_epoch()
    print(f"saved {out_dir / out_name} (best clean+aug grasp_med_mm = {best_score:.2f} mm)", flush=True)


if __name__ == "__main__":
    main()
