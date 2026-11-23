"""Step 6 Stage 1: train the GRU actor (sim/pickup_rl.torch_actor) on outputs/rl_pickup/sft (sft_data.py). CPU, torch.

Whole episodes (BPTT over the full sequence, the GRU starts from zeros as at test time). Pre-registered loss rules:
- every episode has the same total weight (each step weighs 1 / its episode's length), so long stalls don't dominate;
- timeout episodes are cut at TIMEOUT_CAP steps (the stalled tail).
Loss = action MSE (linear head, labels in [-1, 1]) + DONE_WEIGHT * BCE(done, pos_weight DONE_POS_WEIGHT).
Fixed recipe, final epoch kept: no checkpoint selection on any closed-loop seed (keeps 3900 clean for Gate 1).
VAL_SHARE of the episodes is held out for an offline loss print only.
Output: policies/rl_pickup/sft.npz (sim/pickup_rl.export_torch) + sft.pt.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.sft_train
"""

import glob
import hashlib
import time

import numpy as np
import torch

import config
from sim.pickup_rl import N_ACT, export_torch, torch_actor

DATA = config.ROOT / "outputs" / "rl_pickup" / "sft"
OUT = config.POLICY_DIR / "rl_pickup"
TIMEOUT_CAP = 150
VAL_SHARE = 0.05
EPOCHS = 60
BATCH = 64
LR = 2e-3
WEIGHT_DECAY = 1e-4
DONE_WEIGHT = 0.2
DONE_POS_WEIGHT = 5.0
STD_FLOOR = 1e-2
SEED = 0


def load():
    eps = []
    for f in sorted(glob.glob(str(DATA / "shard_*.npz"))):
        d = np.load(f)
        starts = np.r_[0, np.cumsum(d["ep_lengths"])]
        for e, ok in enumerate(d["ep_success"]):
            s = slice(starts[e], starts[e + 1])
            n = d["ep_lengths"][e] if ok else min(d["ep_lengths"][e], TIMEOUT_CAP)
            eps.append({"obs": d["obs"][s][:n], "action": d["action"][s][:n], "done": d["done"][s][:n].astype(np.float32),
                        "success": bool(ok)})
    return eps


def batch(eps):
    T = max(len(e["obs"]) for e in eps)
    B = len(eps)
    obs = np.zeros((B, T, eps[0]["obs"].shape[1]), np.float32)
    act = np.zeros((B, T, N_ACT), np.float32)
    done = np.zeros((B, T), np.float32)
    w = np.zeros((B, T), np.float32)
    for i, e in enumerate(eps):
        n = len(e["obs"])
        obs[i, :n], act[i, :n], done[i, :n], w[i, :n] = e["obs"], e["action"], e["done"], 1.0 / n
    return [torch.from_numpy(x) for x in (obs, act, done, w)]


def loss_fn(net, obs, act, done, w):
    a, d_logit, _ = net(obs)
    mse = ((a - act) ** 2).mean(-1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        d_logit, done, pos_weight=torch.tensor(DONE_POS_WEIGHT), reduction="none")
    per_ep = (w * (mse + DONE_WEIGHT * bce)).sum(1)
    return per_ep.mean(), (w * mse).sum(1).mean()


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    eps = load()
    idx = rng.permutation(len(eps))
    n_val = int(len(eps) * VAL_SHARE)
    val, train = [eps[i] for i in idx[:n_val]], [eps[i] for i in idx[n_val:]]
    steps = np.concatenate([e["obs"] for e in train])
    print(f"SFT: {len(train)} train / {len(val)} val episodes, {len(steps)} train steps "
          f"(successes {sum(e['success'] for e in train)}, done-positive steps "
          f"{int(sum(e['done'].sum() for e in train))})", flush=True)
    net = torch_actor()
    with torch.no_grad():
        net.obs_mean.copy_(torch.from_numpy(steps.mean(0)))
        net.obs_std.copy_(torch.from_numpy(np.maximum(steps.std(0), STD_FLOOR)))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n_batches = int(np.ceil(len(train) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * n_batches)
    val_b = batch(val)
    for epoch in range(EPOCHS):
        net.train()
        order = rng.permutation(len(train))
        tot = 0.0
        for b in range(n_batches):
            loss, _ = loss_fn(net, *batch([train[i] for i in order[b * BATCH:(b + 1) * BATCH]]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        if epoch % 5 == 4 or epoch == EPOCHS - 1:
            net.eval()
            with torch.no_grad():
                vl, vmse = loss_fn(net, *val_b)
            print(f"  epoch {epoch + 1:3d}: train loss {tot / n_batches:.4f}, val loss {vl.item():.4f} "
                  f"(action mse {vmse.item():.4f})  [{time.time() - t0:.0f} s]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "sft.npz", **export_torch(net))
    torch.save({"model": net.state_dict()}, OUT / "sft.pt")
    print(f"wrote {OUT / 'sft.npz'} sha256 {hashlib.sha256((OUT / 'sft.npz').read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
