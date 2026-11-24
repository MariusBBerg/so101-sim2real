"""Single-frame webcam exposure and wrist-camera sensor augmentation.

The inputs are rendered sRGB pixels. An optional visible backdrop mask restores
scene radiance above display white before metering, since the renderer's RGB
buffer cannot represent the brightness of an emissive monitor. The mask is a
property of the scene and camera and applies identically to empty views.
"""

from pathlib import Path

import cv2
import numpy as np

from sim.image_augment import (
    FLARE_P, MOTION_BLUR_P, ZIP_P, _bright_background, _bright_distractors, _glare, _highlight_bloom, _lens_flare,
    _motion_blur, _vignette, _zip_ties,
)

_SRGB_CODES = np.arange(256, dtype=np.float32) / 255
_LINEAR_CODES = np.where(
    _SRGB_CODES <= 0.04045, _SRGB_CODES / 12.92, ((_SRGB_CODES + 0.055) / 1.055) ** 2.4
)
_LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
_METER_LIMIT = 2.5
_GAIN_LIMITS = (2.0 ** -4, 2.0 ** 2)
_GLARE_P = 0.75
_BULB_FLARE_P = 0.50
_REAL_WRIST_DIR = Path(__file__).resolve().parents[1] / "data" / "pickup_step6_real"


def _luma(rgb):
    red, green, blue = _LUMA_WEIGHTS
    return red * rgb[..., 0] + green * rgb[..., 1] + blue * rgb[..., 2]


def _bright_edge_regions(linear):
    """Estimate the visible bright wall or screen from RGB when a mask is unavailable."""
    bright = (_luma(linear) >= 0.56).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    height, width = bright.shape
    components = np.arange(1, count)
    edge = np.unique(np.concatenate((labels[0], labels[:, 0], labels[:, -1])))
    valid = (
        np.isin(components, edge)
        & (stats[1:, cv2.CC_STAT_TOP] < 0.5 * height)
        & (stats[1:, cv2.CC_STAT_AREA] >= 0.04 * height * width)
    )
    return np.r_[False, valid][labels]


def _scene_radiance(rgb, rng, bright_backdrop, backdrop_mask):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Expected a non-empty H×W×3 uint8 sRGB image")
    linear = _LINEAR_CODES[rgb]
    emission = np.float32(rng.uniform(8.0, 14.0))
    if bright_backdrop or backdrop_mask is not None:
        if backdrop_mask is None:
            backdrop_mask = _bright_edge_regions(linear)
        else:
            backdrop_mask = np.asarray(backdrop_mask, dtype=np.float32)
            if backdrop_mask.shape != rgb.shape[:2]:
                raise ValueError("Backdrop mask must match the image height and width")
            if not np.isfinite(backdrop_mask).all() or backdrop_mask.min() < 0 or backdrop_mask.max() > 1:
                raise ValueError("Backdrop mask values must be finite and in [0, 1]")
        # Scaling preserves the beige/white tint and omits occluding pixels.
        linear *= (1 + (emission - 1) * backdrop_mask)[..., None]
    return linear


def _meter_gain(linear, rng, target_luma):
    height, width = linear.shape[:2]
    y = (np.arange(height, dtype=np.float32) + 0.5) / height
    x = (np.arange(width, dtype=np.float32) + 0.5) / width
    cx, cy = rng.uniform(0.40, 0.60, 2)
    radius2 = (x[None, :] - cx) ** 2 + (y[:, None] - cy) ** 2
    weights = 1 + np.float32(rng.uniform(0, 2.0)) * np.exp(-radius2 / np.float32(0.18))
    # The low-dynamic-range preview used by AE saturates before the scene radiance does.
    metered_luma = np.average(np.minimum(_luma(linear), _METER_LIMIT), weights=weights)
    target = rng.uniform(0.19, 0.28) if target_luma is None else float(target_luma)
    if not 0 < target <= 1:
        raise ValueError("Target luminance must be in (0, 1]")
    return np.float32(np.clip(target / (metered_luma + 1e-6), *_GAIN_LIMITS))


def _to_sensor_rgb(linear, rng, *, noise):
    white_balance = rng.uniform(0.90, 1.10, 3).astype(np.float32)
    signal = linear * white_balance
    if noise:
        shot_scale = np.float32(rng.uniform(0.00008, 0.00045))
        read_variance = np.float32(rng.uniform(0.001, 0.005) ** 2)
        sigma = np.sqrt(shot_scale * np.minimum(signal, 1.18) + read_variance)
        signal += sigma * rng.standard_normal(signal.shape, dtype=np.float32)
    # A quadratic highlight shoulder gradually goes from unit slope to saturation.
    shoulder = np.clip(signal - 0.82, 0.0, 0.36)
    encoded_linear = np.clip(np.minimum(signal, 0.82) + shoulder - shoulder**2 / 0.72, 0.0, 1.0)
    srgb = np.where(
        encoded_linear <= 0.0031308,
        12.92 * encoded_linear,
        1.055 * encoded_linear ** (1 / 2.4) - 0.055,
    )
    return np.rint(255 * srgb).astype(np.uint8)


def simulate_auto_exposure(rgb, rng, *, bright_backdrop=False, backdrop_mask=None, target_luma=None):
    """Apply linear-light exposure, white balance and tone mapping; return uint8 RGB.

    Pass a visible backdrop mask for both occupied and empty frames when one is
    available. With only ``bright_backdrop=True``, estimate the mask from RGB.
    ``target_luma`` optionally fixes the linear-light metering target.
    """
    linear = _scene_radiance(rgb, rng, bright_backdrop, backdrop_mask)
    linear *= _meter_gain(linear, rng, target_luma)
    return _to_sensor_rgb(linear, rng, noise=False)


def augment_wrist_general(rgb, rng, *, bright_backdrop=False, backdrop_mask=None):
    """Add a single-frame wrist camera's optical and electronic effects to RGB."""
    linear = _scene_radiance(rgb, rng, bright_backdrop, backdrop_mask)
    if rng.random() < _GLARE_P:
        # Scale specular/emissive patches into HDR radiance so bright-wall AE dimming does not turn them dim gray.
        linear += _glare(np.zeros_like(linear), rng) * np.float32(rng.uniform(0.8, 3.8))
        if rng.random() < 0.50:
            linear = _highlight_bloom(np.clip(linear, 0.0, 1.0), rng).astype(np.float32) + np.maximum(linear - 1.0, 0.0)
        if rng.random() < 0.45:
            linear += _bright_distractors(np.zeros_like(linear), rng).astype(np.float32) * np.float32(rng.uniform(1.2, 4.5))
        if rng.random() < 0.35:
            linear += _bright_background(np.zeros_like(linear), rng).astype(np.float32) * np.float32(rng.uniform(1.5, 6.0))
    if rng.random() < MOTION_BLUR_P:
        # Filter HDR radiance before the sensor clips. Camera-fixed zip ties stay sharp.
        linear = _motion_blur(linear / 16.0, rng) * 16.0
    if rng.random() < ZIP_P:
        linear = _zip_ties(linear, rng).astype(np.float32)
    if rng.random() < max(FLARE_P, _BULB_FLARE_P):
        # Ceiling bulbs are true HDR emitters (3-10x scene white), so they still clip to 255 white under bright-wall AE.
        flare_hdr = _lens_flare(np.zeros_like(linear), rng, strength=float(rng.uniform(0.6, 1.8)))
        linear += flare_hdr.astype(np.float32) * np.float32(rng.uniform(2.5, 10.0))
    linear = _vignette(linear / 16.0, rng).astype(np.float32) * 16.0
    linear *= _meter_gain(linear, rng, None)
    img = _to_sensor_rgb(linear, rng, noise=True)
    # Match real USB wrist webcam softness and MJPG compression artefacts.
    sigma = float(rng.uniform(0.0, 1.2))
    if sigma > 0.35:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    if rng.random() < 0.85:
        ok, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(45, 95))])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    return img


def _frame_stats(frames):
    luma_percentiles, contrast, clipping = [], [], []
    for rgb in frames:
        luma = _luma(rgb.astype(np.float32) / 255)
        p05, p50, p95 = np.percentile(luma, (5, 50, 95))
        luma_percentiles.append((p05, p50, p95))
        contrast.append(float(p95 - p05))
        clipping.append(float((luma >= 0.995).mean()))
    return {
        "frames": len(contrast),
        "srgb_luma_p05_p50_p95": np.asarray(luma_percentiles).reshape(-1, 3),
        "srgb_contrast_p95_minus_p05": np.asarray(contrast),
        "white_clip_fraction": np.asarray(clipping),
    }


def diagnose_auto_exposure(simulated_frames, real_dir=_REAL_WRIST_DIR, *, max_real_frames=32):
    """Return comparable per-frame distributions from simulations and saved wrist images.

    Saved frames are read in sorted order with evenly spaced subsampling. A
    missing folder or unreadable images simply reduces the real sample count.
    """
    if max_real_frames < 0:
        raise ValueError("max_real_frames must be nonnegative")
    paths = sorted(
        path for path in Path(real_dir).rglob("*")
        if "wrist" in path.stem.lower() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    indices = np.linspace(0, len(paths) - 1, min(len(paths), max_real_frames), dtype=int)

    def real_frames():
        for index in indices:
            image = cv2.imread(str(paths[index]), cv2.IMREAD_COLOR)
            if image is not None:
                yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return {"simulated": _frame_stats(simulated_frames), "real": _frame_stats(real_frames())}
