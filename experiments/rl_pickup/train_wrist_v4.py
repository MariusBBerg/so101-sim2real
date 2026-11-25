"""Step 7 wrist.pt v4: fine-tune frozen wrist.pt (v2) with HDR auto-exposure augmentation on v1 + v3 shards.

Outputs ONLY policies/pickup_vision/wrist_v4.pt (+ wrist_v4_last.pt); frozen wrist.pt is never overwritten.

Run from repo root:  .venv/bin/python -m experiments.rl_pickup.train_wrist_v4
"""

import json
import os
import resource
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

import config
from experiments.pickup.train_wrist_vision import VIS_THRESH, _load_splits, evaluate, loss_fn
from sim.auto_exposure import augment_wrist_general
from sim.image_augment import augment_wrist
from sim.pickup_vision import WRIST_H, WRIST_KEYPOINTS, WRIST_SCALE_M, WRIST_W, WristBallNet

V2 = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
DATA_V1 = config.ROOT / "outputs" / "pickup_perception_v1"
DATA_V3 = config.ROOT / "outputs" / "pickup_perception_v3"
OUT = config.POLICY_DIR / "pickup_vision"
OUT_NAME = "wrist_v4.pt"

HDR_P = 0.70
EPOCHS = 12
BATCH = 128
LR = 5e-4
WORKERS = 4
SEED = 0
VAL_HDR_SEED = 77_000


class _WristV4Dataset(torch.utils.data.Dataset):
    """Wrist-camera dataset mixing HDR auto-exposure and classic LDR augmentations."""

    def __init__(self, jpegs, rel_m, vis, augment=False, hdr_p=HDR_P, seed=0):
        self.jpegs = jpegs
        self.rel_m = rel_m
        self.vis = vis
        self.augment = augment
        self.hdr_p = hdr_p
        self.seed = seed

    def __len__(self):
        return len(self.jpegs)

    def __getitem__(self, i):
        bgr = cv2.imdecode(self.jpegs[i], cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Invalid wrist JPEG at index {i}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(img, (WRIST_W, WRIST_H), interpolation=cv2.INTER_AREA)
        if self.augment:
            rng = np.random.default_rng(self.seed + i) if self.seed is not None else np.random.default_rng()
            if self.hdr_p >= 1.0 or rng.random() < self.hdr_p:
                small = augment_wrist_general(small, rng, bright_backdrop=True)
            else:
                small = augment_wrist(small, rng)
        x = torch.from_numpy(small).permute(2, 0, 1).float().div_(255.0)
        v = float(self.vis[i] >= VIS_THRESH and np.isfinite(self.rel_m[i, 0]))
        rel = np.nan_to_num(self.rel_m[i], nan=0.0).astype(np.float32)
        return x, torch.from_numpy(rel), torch.tensor(v, dtype=torch.float32)


def _save_checkpoint(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _raise_nofile_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(4096, hard) if hard != resource.RLIM_INFINITY else 4096
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


def check_real():
    """Run read-only real-frame Check 1 comparing v2, v3, and wrist_v4.pt."""
    from experiments.rl_pickup import wrist_v3_check as C

    return C.main((("v2", C.V2), ("v3", C.V3), ("v4", C.V2.with_name(OUT_NAME))))


def main(
    data_dirs=(DATA_V1, DATA_V3),
    out_dir=OUT,
    init=V2,
    epochs=EPOCHS,
    lr=LR,
    batch=BATCH,
    workers=WORKERS,
    device=None,
    out_name=OUT_NAME,
):
    """Fine-tune WristBallNet with HDR auto-exposure augmentation and save best clean+HDR val checkpoint."""
    out_dir = Path(out_dir)
    out_path = out_dir / out_name
    last_name = out_name.replace(".pt", "_last.pt") if out_name.endswith(".pt") else f"{out_name}_last.pt"
    last_path = out_dir / last_name
    if out_path.resolve() == V2.resolve() or last_path.resolve() == V2.resolve():
        raise ValueError(f"Refusing to overwrite frozen baseline checkpoint {V2}")

    if workers > 0:
        _raise_nofile_limit()

    device = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(SEED)
    dirs = [Path(d) for d in data_dirs]
    train_data = _load_splits(dirs, "train")
    val_data = _load_splits(dirs, "val")
    print(
        f"Wrist v4 train {len(train_data[0])} frames (vis {(train_data[2] >= VIS_THRESH).mean():.0%}), "
        f"val {len(val_data[0])} frames, device {device}, workers {workers}",
        flush=True,
    )

    loader_kw = dict(
        batch_size=batch,
        num_workers=workers,
        pin_memory=(device == "cuda"),
        persistent_workers=workers > 0,
    )
    train_loader = torch.utils.data.DataLoader(
        _WristV4Dataset(*train_data, augment=True, hdr_p=HDR_P, seed=None),
        shuffle=True,
        drop_last=len(train_data[0]) >= batch,
        **loader_kw,
    )
    val_loader = torch.utils.data.DataLoader(
        _WristV4Dataset(*val_data, augment=False),
        shuffle=False,
        **loader_kw,
    )
    val_hdr_loader = torch.utils.data.DataLoader(
        _WristV4Dataset(*val_data, augment=True, hdr_p=1.0, seed=VAL_HDR_SEED),
        shuffle=False,
        **loader_kw,
    )

    net = WristBallNet(WRIST_H, WRIST_W, WRIST_KEYPOINTS).to(device)
    if init is not None:
        net.load_state_dict(torch.load(init, map_location=device, weights_only=False)["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.08
    )

    best_score = float("inf")
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        losses = []
        for x, rel_m, vis in train_loader:
            x = x.to(device, non_blocking=True)
            rel_m = rel_m.to(device, non_blocking=True)
            vis = vis.to(device, non_blocking=True)
            loss = loss_fn(net(x), rel_m, vis)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())

        metrics = evaluate(net, val_loader, device)
        hdr_m = evaluate(net, val_hdr_loader, device)
        metrics.update(
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            hdr_vis_acc=hdr_m["vis_acc"],
            hdr_grasp_med_mm=hdr_m["grasp_med_mm"],
            hdr_seated_med_mm=hdr_m["seated_med_mm"],
            minutes=(time.time() - t0) / 60.0,
        )
        history.append(metrics)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()}), flush=True)

        payload = {
            "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "height": WRIST_H,
            "width": WRIST_W,
            "keypoints": WRIST_KEYPOINTS,
            "scale_m": WRIST_SCALE_M,
            "vis_thresh": VIS_THRESH,
            "history": history,
        }
        _save_checkpoint(payload, last_path)
        score = 0.5 * (metrics["grasp_med_mm"] + hdr_m["grasp_med_mm"])
        if score < best_score:
            best_score = score
            _save_checkpoint(payload, out_path)

    print(f"saved {out_path} (best clean+hdr grasp_med_mm = {best_score:.2f} mm)", flush=True)
    return history


if __name__ == "__main__":
    main()
    print("\n=== Real-frame Check 1: v2 vs v3 vs v4 ===", flush=True)
    check_real()
