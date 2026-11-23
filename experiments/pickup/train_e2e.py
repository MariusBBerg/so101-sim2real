"""Step 5c-B: train the end-to-end GRU student (sim/pickup_e2e.E2EStudent) on aggregated episodes (BC, then DAgger).

Data: outputs/pickup_e2e/round<r>/shard_*.npz from experiments/pickup/e2e_data.py (rounds 0..ROUNDS aggregated).
Each training item is one WHOLE episode from its first step (the GRU starts from a zero state, as on the arm).

Augmentation (per episode, in DataLoader workers): AUG_P of the episodes get sim/image_augment.augment_wrist_e2e on
every frame (augment_wrist's zip ties / glare / exposure / noise + scene motion blur + ceiling-bulb lens flare,
likelier when the camera looks up) and, with BURST_P, 1-3 flare / white-out / black-out / blur bursts of 2-6
consecutive frames, 70 % of them started on lifted policy steps (where the real flares hit). Labels are unchanged
through a burst: the GRU must carry the pinch / lift through it.

Losses: action MSE (all 6 goal deltas) + DONE_W * done BCE + aux: the per-frame WristBallNet head (ball in the cup
frame + visibility, the wrist.pt loss) and the GRU's ball_cup / visibility / ball_cm heads.
Wrist branch warm-started from policies/pickup_vision/wrist.pt (round 0) at WRIST_LR_SCALE x the learning rate.

Run locally (MPS / CPU):  .venv/bin/python -m experiments.pickup.train_e2e
On Modal A10G:           see experiments/pickup/modal_pickup_e2e.py
"""

import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from sim.image_augment import augment_wrist_e2e, burst_schedule
from sim.pickup_e2e import AUX_SCALE_M, PHASES, PREV_ACTION_INPUT, PREV_ACTION_SLICE, E2EStudent
from sim.pickup_vision import BALL_X0, BALL_XS, BALL_YS

DATA = config.ROOT / "outputs" / "pickup_e2e"
WRIST_INIT = config.POLICY_DIR / "pickup_vision" / "wrist.pt"
BATCH = 12                      # whole episodes per batch
LR = 1e-3
WRIST_LR_SCALE = 0.2
WEIGHT_DECAY = 1e-4
AUG_P = 0.75
BURST_P = 0.6
VIS_THRESH = 0.20               # wrist visibility >= this counts as visible (as wrist.pt)
DONE_W, FRAME_AUX_W, GRU_AUX_W, CM_W = 0.3, 0.5, 0.5, 0.3
VAL_EVERY_SHARD = 20            # shards with k % 20 == 0 of round 0 are validation
SEED = 0


def load_episodes(data_dir, rounds):
    """-> (train, val) lists of episode dicts (arrays per step + the list of wrist JPEG byte arrays)."""
    train, val = [], []
    for r in rounds:
        for path in sorted((data_dir / f"round{r}").glob("shard_*.npz")):
            if ".tmp" in path.name:
                continue
            k = int(path.stem.split("_")[1])
            with np.load(path) as d:
                arrays = {key: d[key] for key in d.files}
            data, off = arrays["wrist_jpeg"], arrays["wrist_offsets"]
            start = 0
            for n in arrays["ep_lengths"]:
                ep = {key: arrays[key][start:start + n] for key in ("c920", "prop", "action", "done", "ball_cup",
                                                                     "wrist_vis", "ball_cm", "cam_up", "cup_z",
                                                                     "phase", "student")}
                ep["jpegs"] = [data[off[i]:off[i + 1]] for i in range(start, start + n)]
                ep["round"] = r
                (val if r == 0 and k % VAL_EVERY_SHARD == 0 else train).append(ep)
                start += n
    return train, val


class EpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, episodes, augment, seed=None):
        self.episodes, self.augment, self.seed = episodes, augment, seed

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        ep = self.episodes[i]
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        n = len(ep["prop"])
        frames = [cv2.cvtColor(cv2.imdecode(j, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for j in ep["jpegs"]]
        if self.augment and rng.random() < AUG_P:
            focus = (ep["cup_z"] > 0.08) & (ep["phase"] == PHASES.index("policy"))
            bursts = burst_schedule(n, rng, p_episode=BURST_P, focus=focus)
            frames = [augment_wrist_e2e(f, rng, cam_up=float(ep["cam_up"][t]), burst=bursts[t]) for t, f in enumerate(frames)]
        wrist = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()        # (T, 3, H, W) uint8
        ball_cm = np.stack([(ep["ball_cm"][:, 0] - BALL_X0) / BALL_XS, ep["ball_cm"][:, 1] / BALL_YS], 1)
        f32 = lambda a: torch.from_numpy(np.asarray(a, np.float32))
        prop = np.array(ep["prop"], np.float32)
        if not PREV_ACTION_INPUT:              # the stored data has it; the network does not get it (copycat)
            prop[:, PREV_ACTION_SLICE] = 0.0
        return {"wrist": wrist, "c920": f32(ep["c920"]), "prop": f32(prop), "action": f32(ep["action"]),
                "done": f32(ep["done"]), "ball_cup": f32(ep["ball_cup"]), "vis": f32(ep["wrist_vis"] >= VIS_THRESH),
                "ball_cm": f32(ball_cm), "phase": torch.from_numpy(ep["phase"].astype(np.int64))}


def collate(items):
    t_max = max(len(it["prop"]) for it in items)
    out = {}
    for key in items[0]:
        x0 = items[0][key]
        batch = torch.zeros((len(items), t_max, *x0.shape[1:]), dtype=x0.dtype)
        for b, it in enumerate(items):
            batch[b, :len(it[key])] = it[key]
        out[key] = batch
    mask = torch.zeros(len(items), t_max)
    for b, it in enumerate(items):
        mask[b, :len(it["prop"])] = 1
    out["mask"] = mask
    return out


def losses(out, batch):
    m = batch["mask"]
    msum = m.sum().clamp(min=1)
    mean = lambda x: (x * m).sum() / msum
    l_act = mean(((out["action"] - batch["action"]) ** 2).mean(-1))
    l_done = mean(F.binary_cross_entropy_with_logits(out["done_logit"], batch["done"], reduction="none"))
    vis = batch["vis"]
    target = batch["ball_cup"] / AUX_SCALE_M
    fa = out["frame_aux"]
    l_frame = mean(F.binary_cross_entropy_with_logits(fa[..., 3], vis, reduction="none"))
    mv = m * vis
    l_frame = l_frame + 6.0 * (F.smooth_l1_loss(fa[..., :3], target, beta=0.05, reduction="none").mean(-1) * mv).sum() / mv.sum().clamp(min=1)
    l_gru = mean(F.smooth_l1_loss(out["ball_cup"], target, beta=0.05, reduction="none").mean(-1)) \
        + 0.2 * mean(F.binary_cross_entropy_with_logits(out["vis_logit"], vis, reduction="none"))
    l_cm = mean(F.smooth_l1_loss(out["ball_cm"], batch["ball_cm"], beta=0.05, reduction="none").mean(-1))
    total = l_act + DONE_W * l_done + FRAME_AUX_W * l_frame + GRU_AUX_W * l_gru + CM_W * l_cm
    return total, {"act": l_act.item(), "done": l_done.item(), "frame": l_frame.item(), "gru": l_gru.item(), "cm": l_cm.item()}


def to_device(batch, device):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    b["wrist"] = b["wrist"].float().div_(255.0)
    return b


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    sums, n = {}, 0
    phase_err = np.zeros(len(PHASES))
    phase_n = np.zeros(len(PHASES))
    done_tp = done_fp = done_fn = 0
    cup_err = []
    for batch in loader:
        b = to_device(batch, device)
        out, _ = net(b["wrist"], b["c920"], b["prop"])
        _, parts = losses(out, b)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
        m = b["mask"] > 0
        err = ((out["action"] - b["action"]) ** 2).mean(-1)
        for p in range(len(PHASES)):
            sel = m & (b["phase"] == p)
            phase_err[p] += float(err[sel].sum())
            phase_n[p] += int(sel.sum())
        pred = (torch.sigmoid(out["done_logit"]) > 0.5) & m
        true = (b["done"] > 0.5) & m
        done_tp += int((pred & true).sum())
        done_fp += int((pred & ~true).sum())
        done_fn += int((~pred & true).sum())
        cup_err += (torch.linalg.norm(out["ball_cup"] * AUX_SCALE_M - b["ball_cup"], dim=-1)[m] * 1000).cpu().tolist()
    net.train()
    res = {f"val_{k}": v / max(n, 1) for k, v in sums.items()}
    res.update({f"val_act_{p}": phase_err[i] / max(phase_n[i], 1) for i, p in enumerate(PHASES)})
    res["val_done_precision"] = done_tp / max(done_tp + done_fp, 1)
    res["val_done_recall"] = done_tp / max(done_tp + done_fn, 1)
    res["val_gru_ball_cup_med_mm"] = float(np.median(cup_err)) if cup_err else float("nan")
    return res


def main(data_dir=DATA, rounds=(0,), out_path=None, init=None, epochs=40, workers=8, on_epoch=None, device=None,
         seed=None):
    seed = SEED if seed is None else seed
    device = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(seed)
    train, val = load_episodes(data_dir, rounds)
    print(f"episodes: train {len(train)} ({sum(len(e['prop']) for e in train)} steps), val {len(val)}; "
          f"rounds {rounds}; device {device}; init {init}", flush=True)
    kw = dict(batch_size=BATCH, num_workers=workers, collate_fn=collate, pin_memory=device == "cuda",
              persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(EpisodeDataset(train, augment=True), shuffle=True, drop_last=True, **kw)
    val_loader = torch.utils.data.DataLoader(EpisodeDataset(val, augment=False), shuffle=False, **kw)
    val_aug_loader = torch.utils.data.DataLoader(EpisodeDataset(val, augment=True, seed=55_000), shuffle=False, **kw)

    net = E2EStudent()
    if init is not None:
        net.load_state_dict(torch.load(init, map_location="cpu", weights_only=False)["model"])
    else:
        net.load_wrist(WRIST_INIT)
    net.to(device)
    opt = torch.optim.AdamW([{"params": net.wrist_params(), "lr": LR * WRIST_LR_SCALE},
                             {"params": net.other_params(), "lr": LR}], weight_decay=WEIGHT_DECAY)
    total_steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR * WRIST_LR_SCALE, LR], total_steps=total_steps,
                                                pct_start=0.05)
    history, best = [], float("inf")
    t0 = time.time()
    for epoch in range(epochs):
        parts_sum, n = {}, 0
        for batch in train_loader:
            b = to_device(batch, device)
            out, _ = net(b["wrist"], b["c920"], b["prop"])
            loss, parts = losses(out, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v
            n += 1
        metrics = {"epoch": epoch, **{f"train_{k}": v / max(n, 1) for k, v in parts_sum.items()}}
        metrics.update(evaluate(net, val_loader, device))
        aug = evaluate(net, val_aug_loader, device)
        metrics.update({"aug_act": aug["val_act"], "aug_gru_ball_cup_med_mm": aug["val_gru_ball_cup_med_mm"],
                        "minutes": (time.time() - t0) / 60})
        history.append(metrics)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}), flush=True)
        payload = {"model": net.state_dict(), "arch": {}, "rounds": list(rounds), "history": history}
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, out_path.with_name(out_path.stem + "_last.pt"))
            score = 0.5 * (metrics["val_act"] + aug["val_act"])
            if score < best:
                best = score
                torch.save(payload, out_path)
        if on_epoch is not None:
            on_epoch()
    print(f"done: best 0.5*(clean+aug) val action MSE {best:.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(out_path=config.POLICY_DIR / "pickup_e2e" / "student_r0.pt")
