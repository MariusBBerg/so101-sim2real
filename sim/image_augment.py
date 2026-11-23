"""Image-space augmentations for the Step 5c student's rendered frames (sim/pickup_scene.py). RGB uint8 in, out.

What the renderer cannot or should not do, seen in the real session-1 wrist frames (LAB_NOTES 2026-11-22):
- zip-tie heads: rigid to the wrist camera, so always in the same image region. Measured on the undistorted real
  frames (640x480): an upper head at ~(165, 275), ~50 x 60 px, and a lower one at ~(144, 393), ~25 x 30 px, white,
  with a strap running down-left. Drawn procedurally (no real pixels), placed with jitter, sometimes left out.
- glare: a strong specular patch on the table (below the ball in mark_14_0): additive soft blobs.
- darker frames with harder light than the sim draws: exposure, gamma, contrast, per-channel gain, vignetting.
- the real sensor: blur (also softens the sim's jagged shadow-map edges), noise, JPEG artefacts.
Coordinates scale with the image size (nominal 640x480 for the wrist camera).
"""

import cv2
import numpy as np

ZIP_HEADS = (((165, 275), (50, 60)), ((144, 393), (25, 30)))   # (centre x, y), (width, height) px at 640x480
ZIP_JITTER_PX = 15
ZIP_P = 0.85                     # share of wrist frames with the zip ties drawn
GLARE_P = 0.80                   # specular table glare pools, highlight blowout, tape distractors, bright background


def _photometric(img, rng, dark_bias):
    """Exposure (gain, gamma), contrast, per-channel gain; dark_bias > 0 shifts towards darker frames."""
    x = img.astype(np.float32) / 255
    gain = rng.uniform(0.45, 1.25) * (1 - dark_bias * rng.uniform(0, 0.4))
    gamma = rng.uniform(0.75, 1.5)
    x = np.clip(x * gain, 0, 1) ** gamma
    contrast = rng.uniform(0.75, 1.35)
    x = (x - x.mean()) * contrast + x.mean()
    x *= 1 + rng.uniform(-0.12, 0.12, 3)                     # colour cast
    return np.clip(x, 0, 1)


def _vignette(x, rng):
    h, w = x.shape[:2]
    yy = (np.arange(h, dtype=np.float32) - h / 2.0) / (h / 2.0)
    xx = (np.arange(w, dtype=np.float32) - w / 2.0) / (w / 2.0)
    r = np.hypot(xx[None, :], yy[:, None])
    return x * (1.0 - float(rng.uniform(0, 0.35)) * np.clip(r - 0.4, 0.0, None) ** 2)[..., None]


def _glare(x, rng):
    """Specular table glare pools (both soft haze and harsh clipped pure-white lamp reflections merging with the ball)."""
    h, w = x.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    for _ in range(rng.integers(1, 4)):
        cx, cy = float(rng.uniform(0.10, 0.92) * w), float(rng.uniform(0.18, 1.05) * h)
        sx, sy = float(rng.uniform(0.05, 0.34) * w), float(rng.uniform(0.04, 0.28) * h)
        theta = float(rng.uniform(0.0, np.pi))
        ct, st = np.float32(np.cos(theta)), np.float32(np.sin(theta))
        dx, dy = xx - cx, yy - cy
        u = (ct * dx + st * dy) / np.float32(sx)
        v = (-st * dx + ct * dy) / np.float32(sy)
        blob = np.exp(-np.float32(0.5) * (u * u + v * v))
        # 55% harsh clipped specular pool (amp 1.2..2.8 clips core to pure white 1.0 like real lamp reflection)
        amp = np.float32(rng.uniform(1.2, 2.8) if rng.random() < 0.55 else rng.uniform(0.3, 1.0))
        tint = np.array([1.0, rng.uniform(0.96, 1.02), rng.uniform(0.90, 1.05)], np.float32)
        x = x + (amp * blob)[..., None] * tint
    return np.clip(x, 0.0, 1.0)


def _highlight_bloom(x, rng):
    """Localized overexposure highlight clipping + soft camera bloom halo (models blown-out lit ball hemisphere)."""
    thresh = rng.uniform(0.52, 0.82)
    boost = rng.uniform(1.0, 3.0)
    hi = np.clip(x - thresh, 0.0, 1.0)
    x = np.clip(x + boost * hi, 0.0, 1.0)
    if rng.random() < 0.7:
        bright = np.clip(x - 0.82, 0.0, 1.0)
        sigma = float(rng.uniform(2.5, 9.0)) * (x.shape[1] / 640.0)
        bloom = cv2.GaussianBlur(bright, (0, 0), max(sigma, 0.8))
        x = np.clip(x + rng.uniform(0.4, 1.4) * bloom, 0.0, 1.0)
    return x


def _bright_distractors(x, rng):
    """Bright white masking-tape squares / glare patches (drawn on both positive & empty-table negative frames)."""
    h, w = x.shape[:2]
    s = w / 640.0
    layer = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(1, 4)):
        cx = float(rng.uniform(0.10, 0.95) * w)
        cy = float(rng.uniform(0.15, 0.95) * h)
        bw = float(rng.uniform(18, 65) * s)
        bh = float(rng.uniform(14, 50) * s)
        ang = float(rng.uniform(-45, 45))
        box = cv2.boxPoints(((cx, cy), (bw, bh), ang))
        cv2.fillConvexPoly(layer, box.astype(np.int32), 1.0)
    layer = cv2.GaussianBlur(layer, (0, 0), max(0.6, float(rng.uniform(0.8, 2.5) * s)))[..., None]
    shade = rng.uniform(0.82, 1.25) * np.array([1.0, rng.uniform(0.96, 1.02), rng.uniform(0.92, 1.04)], np.float32)
    return np.clip(x + layer * shade, 0.0, 1.0)


def _bright_background(x, rng):
    """Harsh blown-out bright monitor / window edge band (seen behind the cup during lift/handoff)."""
    h, w = x.shape[:2]
    mask = np.zeros((h, w), np.float32)
    side = int(rng.integers(0, 3))
    if side == 0:      # top window / monitor band
        y_end = int(rng.uniform(0.15, 0.42) * h)
        mask[:y_end, :] = 1.0
    elif side == 1:    # right-side bright window / monitor
        x_start = int(rng.uniform(0.60, 0.85) * w)
        mask[:, x_start:] = 1.0
    else:              # top-right or top-left bright corner rectangle
        x0 = int(rng.uniform(0.0, 0.55) * w)
        y0 = int(rng.uniform(0.0, 0.25) * h)
        x1 = min(w, x0 + int(rng.uniform(0.25, 0.50) * w))
        y1 = min(h, y0 + int(rng.uniform(0.20, 0.45) * h))
        mask[y0:y1, x0:x1] = 1.0
    sigma = max(1.0, float(rng.uniform(4.0, 14.0) * (w / 640.0)))
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)[..., None]
    amp = rng.uniform(0.65, 1.40)
    return np.clip(x + amp * mask, 0.0, 1.0)


def _zip_ties(x, rng):
    h, w = x.shape[:2]
    s = np.array([w / 640, h / 480])
    layer = np.zeros((h, w), np.float32)
    for (cx, cy), (bw, bh) in ZIP_HEADS:
        if rng.random() < 0.1:
            continue
        centre = (np.array([cx, cy]) + rng.uniform(-ZIP_JITTER_PX, ZIP_JITTER_PX, 2)) * s
        size = np.array([bw, bh]) * rng.uniform(0.8, 1.2, 2) * s
        box = cv2.boxPoints(((float(centre[0]), float(centre[1])), (float(size[0]), float(size[1])), float(rng.uniform(-30, 30))))
        cv2.fillConvexPoly(layer, box.astype(np.int32), 1.0)
        end = centre + np.array([-rng.uniform(60, 140), rng.uniform(20, 90)]) * s          # the strap, down-left
        cv2.line(layer, tuple(int(v) for v in centre), tuple(int(v) for v in end), 1.0, max(1, int(rng.uniform(5, 10) * s[0])))
    layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.8, 2.0))[..., None]
    shade = rng.uniform(0.55, 1.0) * np.r_[1, 1, rng.uniform(0.95, 1.05)]       # lit or in shadow, near-white
    return x * (1 - layer) + layer * shade


def _sensor(x, rng):
    img = (x * 255).astype(np.uint8)
    sigma = rng.uniform(0, 1.6)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(45, 95))])   # BGR
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def augment_wrist(rgb, rng):
    x = _photometric(rgb, rng, dark_bias=1.0)
    x = _vignette(x, rng)
    if rng.random() < GLARE_P:
        x = _glare(x, rng)
        if rng.random() < 0.55:
            x = _highlight_bloom(x, rng)
        if rng.random() < 0.45:
            x = _bright_distractors(x, rng)
        if rng.random() < 0.35:
            x = _bright_background(x, rng)
    if rng.random() < ZIP_P:
        x = _zip_ties(x, rng)
    return _sensor(x, rng)


def augment_c920(rgb, rng):
    x = _photometric(rgb, rng, dark_bias=0.3)
    x = _vignette(x, rng)
    if rng.random() < 0.15:
        x = _glare(x, rng)
    return _sensor(x, rng)


# ---------------------------------------------------------------------------------------------------------------
# Step 5c-B: ceiling-spotlight lens flare and flare / blackout bursts for the end-to-end GRU student.
# Seen in the only two real 5c-A failures (data/pickup_5ca_real/20261122_232456/trial05_a2_wrist_pol_k105.jpg,
# trial01_a1_wrist_pol_k140.jpg): curling the cup upright points the wrist camera at bare ceiling bulbs. The frames
# show a clipped white bulb core with a wide radial bloom, small secondary bulbs, a veiling haze that lowers
# contrast, a blown-out bright background, and strong motion blur of the scene (the zip ties stay sharp: they move
# with the camera). augment_wrist() above is unchanged (5c-A's wrist.pt and its harsh gate use it).

FLARE_P = 0.30                   # base share of frames with a bulb flare (more when the camera looks up: cam_up)
MOTION_BLUR_P = 0.30
BURST_KINDS = ("flare", "white", "black", "blur")


def _lens_flare(x, rng, strength=1.0, centre=None):
    """1-3 bright bulbs: clipped core + radial bloom + faint starburst + ghosts towards the image centre + veil."""
    h, w = x.shape[:2]
    s = w / 640.0
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    add = np.zeros((h, w), np.float32)
    n_bulbs = 1 if centre is not None else int(rng.integers(1, 4))
    for b in range(n_bulbs):
        if b == 0 and centre is not None:
            cx, cy = centre
        else:
            cx, cy = float(rng.uniform(-0.1, 1.1) * w), float(rng.uniform(-0.15, 0.85) * h)
        main = b == 0
        r0 = float(rng.uniform(14, 60) if main else rng.uniform(5, 22)) * s * strength
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        core = np.clip((r0 - dist) / max(0.3 * r0, 1.0) + 1.0, 0.0, 1.0) * 1.6
        halo = float(rng.uniform(0.25, 0.8)) * np.exp(-(dist / (r0 * float(rng.uniform(1.5, 3.5)))) ** float(rng.uniform(0.9, 1.4)))
        add += (core + halo * strength).astype(np.float32)
        if main and rng.random() < 0.6:          # starburst rays
            theta = np.arctan2(yy - cy, xx - cx)
            n_rays = int(rng.integers(3, 8))
            rays = np.abs(np.cos(n_rays * (theta + float(rng.uniform(0, np.pi))))) ** float(rng.uniform(8, 30))
            add += (float(rng.uniform(0.15, 0.5)) * rays * np.exp(-dist / (r0 * float(rng.uniform(4, 10))))).astype(np.float32)
        if main:                                 # ghosts on the line from the bulb through the image centre
            for _ in range(int(rng.integers(0, 4))):
                t = float(rng.uniform(0.6, 1.8))
                gx, gy = cx + t * (w / 2 - cx), cy + t * (h / 2 - cy)
                gr = float(rng.uniform(5, 30)) * s
                gd = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
                add += (float(rng.uniform(0.05, 0.25)) * np.clip((gr - gd) / max(0.4 * gr, 1.0) + 1.0, 0.0, 1.0)).astype(np.float32)
    tint = np.array([1.0, rng.uniform(0.92, 1.0), rng.uniform(0.75, 1.0)], np.float32)     # warm bulbs
    x = x + add[..., None] * tint
    veil = min(0.6, float(rng.uniform(0.02, 0.20)) * strength)
    x = x * (1.0 - veil) + veil * 0.9 * tint
    return np.clip(x, 0.0, 1.0)


def _motion_blur(x, rng, length=None):
    """Directional blur of the scene (fast wrist curl)."""
    s = x.shape[1] / 640.0
    n = int(max(3, round((length if length is not None else rng.uniform(6, 40)) * s)))
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    k = cv2.warpAffine(k, rot, (n, n))
    k /= max(float(k.sum()), 1e-6)
    return np.clip(cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT), 0.0, 1.0)


def _burst(x, rng, burst):
    """One frame of a 2-6 frame burst; burst = {"kind", "cx", "cy"} kept for the whole burst (centre jittered)."""
    kind = burst["kind"]
    h, w = x.shape[:2]
    if kind == "flare":                          # a bulb straight in view: huge core + heavy veil
        centre = (burst["cx"] * w + rng.normal(0, 0.03 * w), burst["cy"] * h + rng.normal(0, 0.03 * h))
        x = _lens_flare(x, rng, strength=float(rng.uniform(1.6, 2.6)), centre=centre)
        veil = float(rng.uniform(0.3, 0.6))
        return np.clip(x * (1 - veil) + veil, 0.0, 1.0)
    if kind == "white":                          # auto-exposure blown out
        a = float(rng.uniform(0.7, 0.95))
        return np.clip(x * (1 - a) + a, 0.0, 1.0)
    if kind == "black":                          # exposure collapse / dropped frame
        return x * float(rng.uniform(0.0, 0.12))
    return _motion_blur(x, rng, length=rng.uniform(40, 90))


def augment_wrist_e2e(rgb, rng, cam_up=0.0, burst=None):
    """augment_wrist + scene motion blur + ceiling-bulb lens flare (likelier when the camera looks up: cam_up = the
    optical axis' upward component, -1..1) + an optional burst frame. RGB uint8 in, out."""
    x = _photometric(rgb, rng, dark_bias=1.0)
    x = _vignette(x, rng)
    if rng.random() < GLARE_P:
        x = _glare(x, rng)
        if rng.random() < 0.55:
            x = _highlight_bloom(x, rng)
        if rng.random() < 0.45:
            x = _bright_distractors(x, rng)
        if rng.random() < 0.35:
            x = _bright_background(x, rng)
    if rng.random() < MOTION_BLUR_P:
        x = _motion_blur(x, rng)
    if rng.random() < ZIP_P:
        x = _zip_ties(x, rng)
    if rng.random() < FLARE_P + 0.5 * float(np.clip(cam_up + 0.2, 0.0, 1.0)):
        x = _lens_flare(x, rng)
        if rng.random() < 0.25:
            x = _bright_background(x, rng)
    if burst is not None:
        x = _burst(x, rng, burst)
    return _sensor(x, rng)


def burst_schedule(n_steps, rng, p_episode=0.5, focus=None, max_bursts=3):
    """Per-step burst dicts (None = no burst) for one sequence: with probability p_episode, 1..max_bursts bursts of
    2-6 consecutive frames. focus: optional bool array (n_steps,): bursts start there 70 % of the time (e.g. lifted,
    curled steps, where the real flares hit)."""
    out = [None] * n_steps
    if n_steps < 2 or rng.random() >= p_episode:
        return out
    focus_idx = np.flatnonzero(focus) if focus is not None else np.array([], int)
    for _ in range(int(rng.integers(1, max_bursts + 1))):
        length = int(rng.integers(2, 7))
        if len(focus_idx) and rng.random() < 0.7:
            start = int(rng.choice(focus_idx))
        else:
            start = int(rng.integers(0, n_steps))
        burst = {"kind": BURST_KINDS[int(rng.choice(4, p=[0.45, 0.2, 0.2, 0.15]))],
                 "cx": float(rng.uniform(0.15, 0.85)), "cy": float(rng.uniform(0.05, 0.7))}
        for t in range(start, min(start + length, n_steps)):
            out[t] = burst
    return out
