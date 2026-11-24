"""Train Step 7 wrist perception with the paired renderer's packed NPZ shards.

Run with ``python -m experiments.multi_obj.train_wrist_obj`` after setting the
training defaults below. The exported checkpoint loads in WristObjectEstimator.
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
from sim.auto_exposure import augment_wrist_general
from sim.multi_object_model import SHAPES
from sim.multi_object_vision import EXTENT_SCALE_M, WristObjectNet, wrist_object_to_m
from sim.pickup_vision import WRIST_H, WRIST_SCALE_M, WRIST_W

DATA_DIR = config.ROOT / "outputs" / "multi_obj_perception"
CHECKPOINT = config.POLICY_DIR / "multi_object_vision" / "wrist_obj.pt"
WARM_START = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
EPOCHS = 30
BATCH_SIZE = 64
WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
LEARNING_RATE = 1.5e-3
COM_LOSS_WEIGHT = 6.0
EXTENT_LOSS_WEIGHT = 2.0
SEED = 7
VIS_THRESH = 0.20
PRED_VIS_THRESH = 0.50
BRIGHT_PANEL_FRACTION = 0.05
GROUPS = (*SHAPES, "empty_cup", "empty_table")

_FIELDS = (
    "wrist_jpeg", "wrist_offsets", "wrist_backdrop_bits", "panel_fraction",
    "lifted", "present", "augmentation_seed", "shape_id", "extents_m",
    "obj_cup_m", "obj_wrist_vis",
)


class _WristDataset(Dataset):
    """Keep one compressed-JPEG shard and its labels resident per worker."""

    def __init__(self, directory):
        self.paths = sorted(directory.glob("shard_*.npz"))
        self.offsets = [0]
        for path in self.paths:
            with np.load(path, allow_pickle=False) as shard:
                self.offsets.append(self.offsets[-1] + len(shard["present"]))
        if not self.offsets[-1]:
            raise ValueError(f"No wrist frames found in {directory}")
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
        start, end = shard["wrist_offsets"][row:row + 2]
        bgr = cv2.imdecode(shard["wrist_jpeg"][start:end], cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (WRIST_H, WRIST_W, 3):
            raise ValueError(f"Invalid wrist JPEG at row {row} in {self.paths[shard_index]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        panel = np.unpackbits(shard["wrist_backdrop_bits"][row], axis=-1, count=WRIST_W)
        rng = np.random.default_rng([int(shard["augmentation_seed"][row]), self.epoch])
        rgb = augment_wrist_general(rgb, rng, backdrop_mask=panel)

        present = bool(shard["present"][row])
        lifted = bool(shard["lifted"][row])
        group = int(shard["shape_id"][row]) if present else len(SHAPES) + int(not lifted)
        if present and not 0 <= group < len(SHAPES):
            raise ValueError(f"Unknown shape {group} at row {row} in {self.paths[shard_index]}")
        visible = present and float(shard["obj_wrist_vis"][row]) >= VIS_THRESH
        label = np.zeros(6, dtype=np.float32)
        if visible:
            label[:3] = shard["obj_cup_m"][row] / WRIST_SCALE_M
            label[3:] = shard["extents_m"][row] / EXTENT_SCALE_M
            if not np.isfinite(label).all():
                raise ValueError(f"Invalid wrist target at row {row} in {self.paths[shard_index]}")
        bright_empty = not present and lifted and shard["panel_fraction"][row] >= BRIGHT_PANEL_FRACTION
        return rgb, label, np.float32(visible), group, bool(bright_empty)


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


def _forward(net, batch, device):
    rgb, label, visible, group, _ = batch
    rgb = rgb.to(device).permute(0, 3, 1, 2).float().div_(255)
    label, visible, group = label.to(device), visible.to(device), group.to(device)
    prediction = net(rgb)
    dist_m = torch.linalg.norm(label[:, :3] * WRIST_SCALE_M, dim=1)
    com_w = torch.where(dist_m < 0.08, 2.0, 1.0)
    com_loss = F.smooth_l1_loss(prediction[:, :3], label[:, :3], beta=0.05, reduction="none").mean(dim=1) * com_w
    ext_loss = F.smooth_l1_loss(prediction[:, 3:6], label[:, 3:6], beta=0.05, reduction="none").mean(dim=1)
    empty_cup_w = torch.where(group == len(SHAPES), 2.0, 1.0)
    visibility = F.binary_cross_entropy_with_logits(prediction[:, 6], visible, reduction="none") * empty_cup_w
    return prediction, visibility + visible * (COM_LOSS_WEIGHT * com_loss + EXTENT_LOSS_WEIGHT * ext_loss)


def _rate(mask):
    return float(mask.mean()) if mask.size else None


def _median(errors):
    return float(np.median(errors)) if errors.size else None


@torch.inference_mode()
def _validate(net, loader, device):
    net.eval()
    loss_sum = 0.0
    metrics = []
    for batch in loader:
        _, label, visible, group, bright_empty = batch
        prediction, loss = _forward(net, batch, device)
        loss_sum += float(loss.sum())
        com_m, extent_m, p = wrist_object_to_m(prediction.cpu())
        com_error = (com_m - label[:, :3] * WRIST_SCALE_M).norm(dim=1) * 1000
        extent_error = (extent_m - label[:, 3:] * EXTENT_SCALE_M).abs().mean(dim=1) * 1000
        metrics.append(torch.stack((group, visible, p >= PRED_VIS_THRESH, bright_empty, com_error, extent_error)).numpy())

    group, visible, prediction, bright_empty, com_mm, extents_mm = np.concatenate(metrics, axis=1)
    visible, prediction, bright_empty = (values.astype(bool) for values in (visible, prediction, bright_empty))
    per_group = {}
    for group_id, name in enumerate(GROUPS):
        frames = group == group_id
        regression_frames = frames & visible
        per_group[name] = {
            "count": int(frames.sum()),
            "visible_count": int(regression_frames.sum()),
            "visibility_accuracy": _rate(prediction[frames] == visible[frames]),
            "median_com_error_mm": _median(com_mm[regression_frames]),
            "median_extent_mae_mm": _median(extents_mm[regression_frames]),
        }
    return {
        "val_loss": loss_sum / len(loader.dataset),
        "empty_bright_cup_count": int(bright_empty.sum()),
        "empty_bright_cup_fp_rate": _rate(prediction[bright_empty]),
        "per_group": per_group,
    }


def _export(net, checkpoint):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=checkpoint.parent, prefix=f".{checkpoint.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save({
            "model": {key: value.detach().cpu() for key, value in net.state_dict().items()},
            "height": net.height,
            "width": net.width,
            "keypoints": net.keypoints,
            "vis_thresh": VIS_THRESH,
            "pred_vis_thresh": PRED_VIS_THRESH,
        }, temporary)
        os.replace(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


def train(data_dir, checkpoint, epochs=1, batch_size=4, device="cpu", workers=0):
    """Fit on train, monitor val, and export the model with the lowest validation loss.

    Regression metrics cover visible objects. COM error is Euclidean distance.
    Extent error averages absolute full-axis errors per object before taking the
    median. Unavailable metrics are returned as None.
    """
    if epochs < 1 or batch_size < 1 or workers < 0:
        raise ValueError("Epochs and batch size must be positive and workers nonnegative")
    data_dir, checkpoint, device = Path(data_dir), Path(checkpoint), torch.device(device)
    if checkpoint.resolve() == WARM_START.resolve():
        raise ValueError("Checkpoint output must differ from the wrist ball warm-start checkpoint")
    if workers > 0:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(4096, hard) if hard != resource.RLIM_INFINITY else 4096
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    torch.manual_seed(SEED)
    training = _WristDataset(data_dir / "train")
    validation = _WristDataset(data_dir / "val")
    train_loader = DataLoader(
        training, batch_size=batch_size, num_workers=workers, sampler=_ShardShuffle(training)
    )
    val_loader = DataLoader(
        validation, batch_size=batch_size, num_workers=workers, persistent_workers=workers > 0,
    )
    net = WristObjectNet()
    if WARM_START.is_file():
        net.load_wrist_ball_init(WARM_START)
    net = net.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = (
        torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=LEARNING_RATE, total_steps=epochs * len(train_loader), pct_start=0.08,
        )
        if epochs >= 2
        else None
    )
    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        training.epoch = epoch
        net.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            _, loss = _forward(net, batch, device)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            train_loss += float(loss.detach().sum())
        metrics = _validate(net, val_loader, device)
        if not np.isfinite(metrics["val_loss"]):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        metrics.update(epoch=epoch, train_loss=train_loss / len(training))
        history.append(metrics)
        if metrics["val_loss"] < best_loss:
            _export(net, checkpoint)
            best_loss = metrics["val_loss"]
        sp = metrics["per_group"]["sphere"]
        fmt = lambda v, s: "n/a" if v is None else format(v, s)  # noqa: E731
        print(
            f"epoch {epoch:2d}/{epochs} | train {metrics['train_loss']:.4f} val {metrics['val_loss']:.4f} "
            f"| sphere vis {fmt(sp['visibility_accuracy'], '.3f')} com {fmt(sp['median_com_error_mm'], '.1f')}mm "
            f"ext {fmt(sp['median_extent_mae_mm'], '.1f')}mm | bright_empty_fp {fmt(metrics['empty_bright_cup_fp_rate'], '.3f')}",
            flush=True,
        )
    return history


if __name__ == "__main__":
    for result in train(DATA_DIR, CHECKPOINT, epochs=EPOCHS, batch_size=BATCH_SIZE, device=DEVICE, workers=WORKERS):
        print(result)
