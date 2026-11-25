"""Train Step 7 C920 overhead perception with the paired renderer's packed NPZ shards.

Run with ``.venv/bin/python -m experiments.multi_obj.train_c920_obj``.
The exported checkpoint loads in ``sim.multi_object_vision.C920ObjectEstimator``.
"""

import os
import resource
from bisect import bisect_right
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

import config
from sim.image_augment import augment_c920
from sim.multi_object_vision import (
    C920_KEYPOINTS,
    HEIGHT,
    WIDTH,
    C920ObjectHead,
    load_dino_backbone,
    normalize_images,
)

DATA_DIR = config.ROOT / "outputs" / "multi_obj_perception"
CHECKPOINT = config.POLICY_DIR / "multi_object_vision" / "c920_obj.pt"
EPOCHS = 15
BATCH_SIZE = 64
WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
LEARNING_RATE = 1.5e-3
LR_BACKBONE = 1.5e-5
FINETUNE_BLOCKS = 2
PATCH_P = 0.70
SEED = 7
OBJ_VIS_THRESH = 0.25
BOWL_VIS_THRESH = 0.15
PRED_VIS_THRESH = 0.50
EMPTY_NEG_WEIGHT = 1.5
OBJ_XY_SCALE_CM = 10.0
DIAM_SCALE_CM = 4.0
BOWL_XY_SCALE_CM = 20.0
OBJ_XY_LOSS_WEIGHT = 4.0
DIAM_LOSS_WEIGHT = 2.0
BOWL_XY_LOSS_WEIGHT = 4.0
HEAD_HIDDEN = 128

_FIELDS = (
    "c920_jpeg",
    "c920_offsets",
    "present",
    "lifted",
    "obj_cm",
    "obj_diam_cm",
    "obj_c920_vis",
    "bowl_cm",
    "bowl_c920_vis",
    "augmentation_seed",
)


def _robot_patches(rgb, rng):
    """Random patches and wire-like lines over the robot region (from Step 4b/5c-A C920 training)."""
    if rng.random() > PATCH_P:
        return rgb
    out = rgb.copy()
    h, w = out.shape[:2]
    for _ in range(int(rng.integers(1, 5))):
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        cx = int(w * rng.uniform(0.30, 0.70))
        cy = int(h * rng.uniform(0.0, 0.30))
        if rng.random() < 0.5:
            pw, ph = int(rng.uniform(4, 30)), int(rng.uniform(4, 30))
            cv2.rectangle(out, (max(cx - pw // 2, 0), max(cy - ph // 2, 0)),
                          (min(cx + pw // 2, w - 1), min(cy + ph // 2, h - 1)), colour, -1)
        else:
            length = rng.uniform(20, 100)
            angle = rng.uniform(0, np.pi)
            dx, dy = 0.5 * length * np.cos(angle), 0.5 * length * np.sin(angle)
            p1 = (int(np.clip(cx - dx, 0, w - 1)), int(np.clip(cy - dy, 0, h - 1)))
            p2 = (int(np.clip(cx + dx, 0, w - 1)), int(np.clip(cy + dy, 0, h - 1)))
            cv2.line(out, p1, p2, colour, int(rng.integers(1, 3)))
    return out


class _C920Dataset(Dataset):
    """Keep one compressed-JPEG shard and its labels resident per worker."""

    def __init__(self, directory, augment=False):
        self.paths = sorted(Path(directory).glob("shard_*.npz"))
        self.augment = augment
        self.offsets = [0]
        for path in self.paths:
            with np.load(path, allow_pickle=False) as shard:
                self.offsets.append(self.offsets[-1] + len(shard["present"]))
        if not self.offsets[-1]:
            raise ValueError(f"No C920 frames found in {directory}")
        self.epoch = 0
        self._cached_index = None
        self._shard = None

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        shard_index = bisect_right(self.offsets, index) - 1
        if shard_index != self._cached_index:
            with np.load(self.paths[shard_index], allow_pickle=False) as shard:
                self._shard = {field: shard[field] for field in _FIELDS}
            self._cached_index = shard_index
        shard = self._shard
        row = index - self.offsets[shard_index]
        start, end = shard["c920_offsets"][row:row + 2]
        bgr = cv2.imdecode(shard["c920_jpeg"][start:end], cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Invalid C920 JPEG at row {row} in {self.paths[shard_index]}")
        if (bgr.shape[1], bgr.shape[0]) != (WIDTH, HEIGHT):
            bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.augment:
            rng = np.random.default_rng([int(shard["augmentation_seed"][row]), self.epoch])
            rgb = augment_c920(rgb, rng)
            rgb = _robot_patches(rgb, rng)

        present = bool(shard["present"][row])
        obj_visible = present and float(shard["obj_c920_vis"][row]) >= OBJ_VIS_THRESH
        bowl_visible = float(shard["bowl_c920_vis"][row]) >= BOWL_VIS_THRESH

        obj_cm = np.zeros(2, dtype=np.float32)
        obj_diam_cm = np.float32(0.0)
        if obj_visible:
            obj_cm[:] = shard["obj_cm"][row]
            obj_diam_cm = np.float32(shard["obj_diam_cm"][row])
            if not (np.isfinite(obj_cm).all() and np.isfinite(obj_diam_cm) and obj_diam_cm > 0):
                raise ValueError(f"Invalid object target at row {row} in {self.paths[shard_index]}")

        bowl_cm = np.zeros(2, dtype=np.float32)
        if bowl_visible:
            bowl_cm[:] = shard["bowl_cm"][row]
            if not np.isfinite(bowl_cm).all():
                raise ValueError(f"Invalid bowl target at row {row} in {self.paths[shard_index]}")

        return (
            rgb,
            present,
            np.float32(obj_visible),
            obj_cm,
            obj_diam_cm,
            np.float32(bowl_visible),
            bowl_cm,
        )


class _ShardShuffle(Sampler):
    """Shuffle shards and rows while retaining sequential access to shard archives."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        offsets = self.dataset.offsets
        rng = np.random.default_rng([SEED, self.dataset.epoch])
        for shard in rng.permutation(len(offsets) - 1):
            yield from (rng.permutation(offsets[shard + 1] - offsets[shard]) + offsets[shard]).tolist()


def _tail_names(backbone):
    if FINETUNE_BLOCKS <= 0 or not hasattr(backbone, "blocks"):
        return []
    n = len(backbone.blocks)
    keep = tuple(f"blocks.{i}." for i in range(max(0, n - FINETUNE_BLOCKS), n)) + ("norm.",)
    return [name for name, _ in backbone.named_parameters() if name.startswith(keep)]


def _forward(head, backbone, batch, device, train_backbone=False):
    rgb, present, obj_vis, obj_cm, obj_diam_cm, bowl_vis, bowl_cm = batch
    x = normalize_images(rgb.to(device))
    present = present.to(device=device, dtype=torch.bool)
    obj_vis = obj_vis.to(device)
    obj_cm = obj_cm.to(device)
    obj_diam_cm = obj_diam_cm.to(device)
    bowl_vis = bowl_vis.to(device)
    bowl_cm = bowl_cm.to(device)

    with torch.set_grad_enabled(train_backbone), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        tokens = backbone.forward_features(x)["x_norm_patchtokens"]
    pred = head(tokens.float())

    obj_bce_w = torch.where(present, 1.0, EMPTY_NEG_WEIGHT)
    obj_bce = F.binary_cross_entropy_with_logits(pred[:, 2], obj_vis, reduction="none") * obj_bce_w
    bowl_bce = F.binary_cross_entropy_with_logits(pred[:, 6], bowl_vis, reduction="none")

    obj_xy_loss = F.smooth_l1_loss(
        pred[:, :2] / OBJ_XY_SCALE_CM, obj_cm / OBJ_XY_SCALE_CM, beta=0.05, reduction="none"
    ).mean(dim=1)
    diam_loss = F.smooth_l1_loss(
        pred[:, 3] / DIAM_SCALE_CM, obj_diam_cm / DIAM_SCALE_CM, beta=0.05, reduction="none"
    )
    bowl_xy_loss = F.smooth_l1_loss(
        pred[:, 4:6] / BOWL_XY_SCALE_CM, bowl_cm / BOWL_XY_SCALE_CM, beta=0.05, reduction="none"
    ).mean(dim=1)

    loss = (
        obj_bce
        + bowl_bce
        + obj_vis * (OBJ_XY_LOSS_WEIGHT * obj_xy_loss + DIAM_LOSS_WEIGHT * diam_loss)
        + bowl_vis * (BOWL_XY_LOSS_WEIGHT * bowl_xy_loss)
    )
    return pred, loss


def _rate(mask):
    return float(mask.mean()) if mask.size else None


def _median(errors):
    return float(np.median(errors)) if errors.size else None


def _mean(errors):
    return float(errors.mean()) if errors.size else None


@torch.inference_mode()
def _validate(head, backbone, loader, device):
    head.eval()
    backbone.eval()
    loss_sum = 0.0
    chunks = []
    for batch in loader:
        _, present, obj_vis, obj_cm, obj_diam_cm, bowl_vis, bowl_cm = batch
        pred, loss = _forward(head, backbone, batch, device, train_backbone=False)
        loss_sum += float(loss.sum())
        pred_cpu = pred.cpu()
        obj_pred_vis = torch.sigmoid(pred_cpu[:, 2]) >= PRED_VIS_THRESH
        bowl_pred_vis = torch.sigmoid(pred_cpu[:, 6]) >= PRED_VIS_THRESH
        obj_err_cm = (pred_cpu[:, :2] - obj_cm).norm(dim=1)
        diam_err_mm = (pred_cpu[:, 3] - obj_diam_cm).abs() * 10.0
        bowl_err_cm = (pred_cpu[:, 4:6] - bowl_cm).norm(dim=1)
        chunks.append(
            torch.stack((
                present.to(torch.float32),
                obj_vis,
                obj_pred_vis.to(torch.float32),
                obj_err_cm,
                diam_err_mm,
                bowl_vis,
                bowl_pred_vis.to(torch.float32),
                bowl_err_cm,
            )).numpy()
        )

    present_a, obj_vis_a, obj_pred_a, obj_err_cm, diam_err_mm, bowl_vis_a, bowl_pred_a, bowl_err_cm = np.concatenate(
        chunks, axis=1
    )
    present_b = present_a.astype(bool)
    obj_vis_b = obj_vis_a.astype(bool)
    obj_pred_b = obj_pred_a.astype(bool)
    bowl_vis_b = bowl_vis_a.astype(bool)
    bowl_pred_b = bowl_pred_a.astype(bool)
    return {
        "val_loss": loss_sum / len(loader.dataset),
        "obj_vis_acc": float((obj_pred_b == obj_vis_b).mean()),
        "obj_med_cm": _median(obj_err_cm[obj_vis_b]),
        "diam_mae_mm": _mean(diam_err_mm[obj_vis_b]),
        "bowl_vis_acc": float((bowl_pred_b == bowl_vis_b).mean()),
        "bowl_med_cm": _median(bowl_err_cm[bowl_vis_b]),
        "empty_fp": _rate(obj_pred_b[~present_b]),
    }


def _export(head, backbone, tail_keys, checkpoint):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=checkpoint.parent, prefix=f".{checkpoint.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        state = backbone.state_dict() if tail_keys else {}
        payload = {
            "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
            "backbone_tail": {k: state[k].detach().cpu() for k in tail_keys},
            "hidden": HEAD_HIDDEN,
            "keypoints": C920_KEYPOINTS,
            "finetune_blocks": int(FINETUNE_BLOCKS),
            "obj_vis_thresh": float(OBJ_VIS_THRESH),
            "bowl_vis_thresh": float(BOWL_VIS_THRESH),
            "pred_vis_thresh": float(PRED_VIS_THRESH),
        }
        torch.save(payload, temporary)
        os.replace(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


def train(
    data_dir=DATA_DIR,
    checkpoint=CHECKPOINT,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    device=DEVICE,
    workers=WORKERS,
    backbone=None,
    on_epoch=None,
):
    """Fit C920ObjectHead on paired C920 shards, monitor val, and export lowest-val-loss checkpoint."""
    if epochs < 1 or batch_size < 1 or workers < 0:
        raise ValueError("Epochs and batch size must be positive and workers nonnegative")
    data_dir, checkpoint, device = Path(data_dir), Path(checkpoint), torch.device(device)
    if workers > 0:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(4096, hard) if hard != resource.RLIM_INFINITY else 4096
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))

    torch.manual_seed(SEED)
    training = _C920Dataset(data_dir / "train", augment=True)
    validation = _C920Dataset(data_dir / "val", augment=False)
    train_loader = DataLoader(
        training, batch_size=batch_size, num_workers=workers, sampler=_ShardShuffle(training)
    )
    val_loader = DataLoader(
        validation, batch_size=batch_size, num_workers=workers, persistent_workers=workers > 0
    )

    if backbone is None:
        backbone = load_dino_backbone(device)
    else:
        backbone = backbone.to(device)
        backbone.eval()
        backbone.requires_grad_(False)

    tail_keys = _tail_names(backbone)
    tail_key_set = set(tail_keys)
    tail_params = [param for name, param in backbone.named_parameters() if name in tail_key_set]
    for param in tail_params:
        param.requires_grad_(True)

    head = C920ObjectHead(hidden=HEAD_HIDDEN, keypoints=C920_KEYPOINTS).to(device)
    groups = [{"params": list(head.parameters()), "lr": LEARNING_RATE}]
    if tail_params:
        groups.append({"params": tail_params, "lr": LR_BACKBONE})
    all_params = [param for group in groups for param in group["params"]]

    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    total_steps = epochs * len(train_loader)
    scheduler = (
        torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[group["lr"] for group in groups],
            total_steps=total_steps,
            pct_start=0.08,
        )
        if total_steps >= 2
        else None
    )

    best_loss = float("inf")
    history = []
    fmt = lambda v, s: "n/a" if v is None else format(v, s)  # noqa: E731
    for epoch in range(1, epochs + 1):
        training.epoch = epoch
        head.train()
        backbone.train(bool(tail_params))
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            _, loss = _forward(head, backbone, batch, device, train_backbone=bool(tail_params))
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            train_loss += float(loss.detach().sum())

        metrics = _validate(head, backbone, val_loader, device)
        if not np.isfinite(metrics["val_loss"]):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        metrics.update(epoch=epoch, train_loss=train_loss / len(training))
        history.append(metrics)
        if metrics["val_loss"] < best_loss:
            _export(head, backbone, tail_keys, checkpoint)
            best_loss = metrics["val_loss"]

        print(
            f"epoch {epoch:2d}/{epochs} | train {metrics['train_loss']:.4f} val {metrics['val_loss']:.4f} "
            f"| obj_vis {fmt(metrics['obj_vis_acc'], '.3f')} obj_med {fmt(metrics['obj_med_cm'], '.2f')}cm "
            f"diam_mae {fmt(metrics['diam_mae_mm'], '.1f')}mm | bowl_med {fmt(metrics['bowl_med_cm'], '.2f')}cm "
            f"| empty_fp {fmt(metrics['empty_fp'], '.3f')}",
            flush=True,
        )
        if on_epoch is not None:
            on_epoch()
    return history


if __name__ == "__main__":
    train()
