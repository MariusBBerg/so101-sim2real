"""Step 5c-B: the end-to-end student (sim/pickup_e2e.py) and its new augmentations (sim/image_augment.py)."""

import time

import numpy as np
import torch

import config
import sim.image_augment as A
from sim.pickup_e2e import (C920_DIM, PROPRIO_DIM, V7_START, E2EPolicy, E2EStudent, Proprio, c920_input, done_label,
                            v7_episodes)
from sim.pickup_vision import WRIST_H, WRIST_W, WristBallNet

WRIST_PT = config.POLICY_DIR / "pickup_vision" / "wrist.pt"


def _student_ckpt(tmp_path):
    torch.manual_seed(0)
    net = E2EStudent()
    net.load_wrist(WRIST_PT)
    path = tmp_path / "student.pt"
    torch.save({"model": net.state_dict(), "arch": {}}, path)
    return net, path


def test_forward_shapes_and_action_range():
    net = E2EStudent()
    b, t = 2, 5
    out, h = net(torch.rand(b, t, 3, WRIST_H, WRIST_W), torch.randn(b, t, C920_DIM), torch.randn(b, t, PROPRIO_DIM))
    assert out["action"].shape == (b, t, 6) and out["action"].abs().max() <= 1
    assert out["done_logit"].shape == (b, t) and out["ball_cup"].shape == (b, t, 3)
    assert out["frame_aux"].shape == (b, t, 4) and out["ball_cm"].shape == (b, t, 2)
    assert h.shape == (1, b, 256)


def test_wrist_branch_warm_start_equals_wrist_pt():
    net = E2EStudent()
    net.load_wrist(WRIST_PT)
    ref = WristBallNet()
    ref.load_state_dict(torch.load(WRIST_PT, map_location="cpu", weights_only=False)["model"])
    x = torch.rand(3, 3, WRIST_H, WRIST_W)
    with torch.no_grad():
        assert torch.allclose(net.wrist(x), ref(x), atol=1e-6)
    ids = {id(p) for p in net.wrist_params()}
    assert all(id(p) not in ids for p in net.other_params())
    assert len(net.wrist_params()) + len(net.other_params()) == len(list(net.parameters()))


def test_step_inference_matches_sequence_forward(tmp_path):
    net, path = _student_ckpt(tmp_path)
    net.eval()
    policy = E2EPolicy(path)
    rng = np.random.default_rng(1)
    frames = rng.integers(0, 255, (6, WRIST_H, WRIST_W, 3), dtype=np.uint8)
    c920 = rng.normal(size=(6, C920_DIM)).astype(np.float32)
    prop = rng.normal(size=(6, PROPRIO_DIM)).astype(np.float32)
    stepped = [policy.step(frames[t], c920[t], prop[t])[0] for t in range(6)]
    with torch.no_grad():
        w = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)[None]
        out, _ = net(w, torch.from_numpy(c920)[None], torch.from_numpy(prop)[None])
    assert np.allclose(np.array(stepped), out["action"][0].numpy(), atol=1e-5)
    policy.reset()
    assert np.allclose(policy.step(frames[0], c920[0], prop[0])[0], stepped[0], atol=1e-6)


def test_proprio_layout():
    from sim.pickup_model import build_pickup_model
    from sim.throw_model import counts_to_angles
    proprio = Proprio(build_pickup_model())
    goal = V7_START.copy()
    enc = counts_to_angles({m + 1: float(v) for m, v in enumerate(goal)}, calibrated=True)
    p = proprio(enc, np.ones(6), goal, np.full(6, 0.5))
    assert p.shape == (PROPRIO_DIM,) and p.dtype == np.float32
    assert np.allclose(p[:6], enc, atol=1e-6) and np.allclose(p[6:12], 0.1)
    assert np.allclose(p[12:18], (goal - 2048) / 1000) and np.allclose(p[18:24], 0.0)   # prev_action not given
    assert abs(np.linalg.norm(p[24:27]) - 1) < 1e-5            # the cup's z axis
    assert np.allclose(p[27:33], 0, atol=1e-6)                 # goal == encoders


def test_c920_input_and_done_label():
    assert np.allclose(c920_input(None, 0), [0, 0, 0, 0, 1])
    x = c920_input({"ball_cm": (18.0, 10.0), "ball_vis": 0.9}, 0)
    assert np.allclose(x, [0, 0.5, 0.9, 1, 0])
    assert np.allclose(c920_input({"ball_cm": (30.0, 0.0), "ball_vis": 1.0}, 90)[3:], [0, 1])
    assert done_label(True, 0.07, 10.0, 3000)
    assert not done_label(True, 0.05, 10.0, 3000)
    assert not done_label(True, 0.07, 25.0, 3000)
    assert not done_label(True, 0.07, 10.0, 2800)
    assert not done_label(False, 0.07, 10.0, 3000)


def test_v7_episodes_move_only_the_start():
    from sim.pickup_env_mjx import START_JITTER
    draws = [{"start": np.zeros(6), "ball_xy": np.array([0.1 * i, 0.2])} for i in range(4)]
    a, b = v7_episodes(draws, 2900), v7_episodes(draws, 2900)
    for d, e, f in zip(draws, a, b):
        assert np.array_equal(e["start"], f["start"])
        assert np.all(np.abs(e["start"] - V7_START) <= np.asarray(START_JITTER) + 1e-9)
        assert np.array_equal(e["ball_xy"], d["ball_xy"]) and np.array_equal(d["start"], np.zeros(6))


def test_flare_augment_shape_determinism_and_bursts():
    img = np.random.default_rng(0).integers(0, 255, (WRIST_H, WRIST_W, 3), dtype=np.uint8)
    a = A.augment_wrist_e2e(img, np.random.default_rng(5), cam_up=0.5)
    b = A.augment_wrist_e2e(img, np.random.default_rng(5), cam_up=0.5)
    assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    grey = np.full((WRIST_H, WRIST_W, 3), 100, np.uint8)
    black = A.augment_wrist_e2e(grey, np.random.default_rng(3), burst={"kind": "black", "cx": 0.5, "cy": 0.5})
    white = A.augment_wrist_e2e(grey, np.random.default_rng(3), burst={"kind": "white", "cx": 0.5, "cy": 0.5})
    assert black.mean() < 40 and white.mean() > 150
    flare = A._lens_flare(np.full((120, 160, 3), 0.2, np.float32), np.random.default_rng(0), centre=(80, 40))
    assert flare[40, 80].min() > 0.95 and flare[115, 5].mean() < flare[40, 80].mean()   # clipped core, fading


def test_burst_schedule_runs_of_2_to_6():
    focus = np.zeros(200, bool)
    focus[150:180] = True
    lengths, in_focus, total = [], 0, 0
    for seed in range(200):
        sched = A.burst_schedule(200, np.random.default_rng(seed), p_episode=1.0, focus=focus, max_bursts=1)
        on = np.array([s is not None for s in sched])
        idx = np.flatnonzero(on)
        assert len(idx) > 0
        lengths.append(len(idx))
        assert np.all(np.diff(idx) == 1)
        in_focus += focus[idx[0]]
        total += 1
    assert min(lengths) >= 1 and max(lengths) <= 6        # >= 2 unless cut by the episode end
    assert in_focus / total > 0.6
    assert all(s is None for s in A.burst_schedule(50, np.random.default_rng(0), p_episode=0.0))


def test_student_step_latency_cpu(tmp_path):
    from sim.pickup_model import build_pickup_model
    _, path = _student_ckpt(tmp_path)
    policy, proprio = E2EPolicy(path), Proprio(build_pickup_model())
    img = np.zeros((WRIST_H, WRIST_W, 3), np.uint8)
    times = []
    for k in range(60):
        t0 = time.perf_counter()
        policy.step(img, np.zeros(C920_DIM, np.float32), proprio(np.zeros(6), np.zeros(6), V7_START, np.zeros(6)))
        times.append(time.perf_counter() - t0)
    assert np.median(times[10:]) < 0.015
