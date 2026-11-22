"""Step 5c.4: latency of the candidate visuomotor student on the Mac (MPS and CPU). Random weights: timing only.

Candidate (plans/step5_pickup.md, step 4): per 30 Hz step, wrist frame (640x480 RGB, undistorted) -> resize ->
small CNN; proprioception (encoder angles 6, goals 6, last action 6) -> MLP; the C920 feature (DINOv2-S/14 CLS at
224x224, computed ASYNCHRONOUSLY at a low rate and held) -> linear; all -> GRU(256) -> heads: 6 goal deltas + aux ball
xy + bowl xy. Timed: the per-step path from a numpy frame to the action back on the CPU; DINOv2 alone (the async
path's cost per update); and DINOv2 inside every step (the alternative the plan avoids by default).
Budget: the 33 ms step minus v7a's 17 ms mean loop (37 ms max) leaves ~15 ms.

Run from the repo root:  .venv/bin/python -m experiments.pickup.student_latency
"""

import os
import time

import cv2
import numpy as np
import torch
from torch import nn

WRIST_SIZES = ((128, 96), (160, 120))
STEPS, WARMUP = 300, 30
DINO_HUB = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")   # local copy: no network


class WristCNN(nn.Module):
    def __init__(self, out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.wrist = WristCNN(128)
        self.proprio = nn.Sequential(nn.Linear(18, 64), nn.ReLU())
        self.c920 = nn.Linear(384, 128)
        self.gru = nn.GRUCell(128 + 64 + 128, 256)
        self.action = nn.Linear(256, 6)
        self.aux = nn.Linear(256, 4)               # ball xy, bowl xy

    def forward(self, wrist, proprio, c920_feature, h):
        z = torch.cat([self.wrist(wrist), self.proprio(proprio), self.c920(c920_feature)], dim=1)
        h = self.gru(z, h)
        return torch.tanh(self.action(h)), self.aux(h), h


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def to_tensor(frame, size, device):
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(small).to(device).permute(2, 0, 1).unsqueeze(0).float().div_(255)


def stats(ms):
    ms = np.asarray(ms)
    return f"median {np.median(ms):5.2f} ms, 95th {np.percentile(ms, 95):5.2f}, max {ms.max():5.2f}"


def time_loop(fn, device):
    out = []
    for k in range(WARMUP + STEPS):
        t0 = time.perf_counter()
        fn()
        sync(device)
        if k >= WARMUP:
            out.append((time.perf_counter() - t0) * 1000)
    return out


@torch.no_grad()
def main():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    c920_frame = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    dino = torch.hub.load(DINO_HUB, "dinov2_vits14", source="local", verbose=False).eval()
    devices = [torch.device("cpu")] + ([torch.device("mps")] if torch.backends.mps.is_available() else [])
    student_params = sum(p.numel() for p in Student().parameters())
    print(f"student (without DINOv2): {student_params / 1e6:.2f} M parameters; torch {torch.__version__}")
    for device in devices:
        student = Student().to(device).eval()
        dino_d = dino.to(device)
        proprio = torch.zeros(1, 18, device=device)
        feature = torch.zeros(1, 384, device=device)
        state = {"h": torch.zeros(1, 256, device=device)}
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        def dino_feature():
            x = (to_tensor(c920_frame, (224, 224), device) - mean) / std
            return dino_d(x)

        print(f"\n{device.type.upper()}:")
        print(f"  DINOv2-S/14, C920 224x224 (one async update): {stats(time_loop(lambda: dino_feature(), device))}")
        for size in WRIST_SIZES:
            def step():
                action, aux, state["h"] = student(to_tensor(frame, size, device), proprio, feature, state["h"])
                action.cpu().numpy()
            print(f"  per step, wrist {size[0]}x{size[1]} CNN + GRU + heads: {stats(time_loop(step, device))}")
        size = WRIST_SIZES[0]

        def step_with_dino():
            f = dino_feature()
            action, aux, state["h"] = student(to_tensor(frame, size, device), proprio, f, state["h"])
            action.cpu().numpy()
        print(f"  per step WITH DINOv2 every step (wrist {size[0]}x{size[1]}): {stats(time_loop(step_with_dino, device))}")


if __name__ == "__main__":
    main()
