"""Find any new object on the table in one overhead C920 frame by EMPTY-DESK BACKGROUND DIFFERENCE (Step 7).

No learned model, so no sim-to-real gap for the object's colour or shape. Pipeline, per frame:
  1. reference = per-pixel median of a few frames of the empty pickup zone (arm parked at the start pose);
  2. global gain match: the C920's auto-exposure shifts the whole image when something enters it, so the frame's
     lightness is scaled to the reference's, measured OUTSIDE the pickup zone (a robust median ratio);
  3. foreground = a pixel whose colour (Lab a/b) or lightness changed by more than a threshold, minus SHADOW pixels
     (darker by 8-55 % with nearly unchanged colour: an object's cast shadow would otherwise drag the centre);
  4. inside the pickup-zone mask only; small specks removed (morphological open, then close);
  5. the largest blob -> its pixel centroid -> table cm through a homography (pixel -> cm on the table plane), then
     a PARALLAX correction: the centroid of a solid object's image is a point above the table, which a table
     homography pushes away from the camera. With the camera at C (cm) and that point at height h:
         seen = C + (true - C) * C_z / (C_z - h)   =>   true = C + (seen - C) * (C_z - h) / C_z
     h = centroid_height_frac * blob diameter (an assumption: chunky objects are about as tall as wide).

Coordinates: the ruler frame used everywhere else (x cm from the base's front edge, y cm, + = robot's left).
Weakness, by design: the moving arm is foreground too. Use it at the start pose, or gate fixes during the pickup
(`consistent`).
"""

import json
import math

import cv2
import numpy as np

# Defaults (see the module docstring). Thresholds are in OpenCV 8-bit Lab units (L 0-255; a, b offset by 128).
L_THRESH = 28.0               # |lightness change| that counts as foreground
CHROMA_THRESH = 14.0          # colour change (a/b distance) that counts as foreground
NOISE_K = 4.0                 # ... or this many reference-noise standard deviations, whichever is larger
SHADOW_RATIO = (0.45, 0.92)   # a shadow pixel keeps this share of the reference lightness ...
SHADOW_CHROMA = 10.0          # ... and changes its colour by less than this
MIN_AREA_PX = 40              # smaller blobs are noise (a 15 mm object is ~10 px across at 640x360)
CENTROID_HEIGHT_FRAC = 0.5    # parallax: the image centroid's height above the table, as a share of the diameter


def fit_homography(pixels, table_cm):
    """Least-squares homography pixel -> table cm from >= 4 point pairs. Returns (H 3x3, residuals cm per point)."""
    px = np.asarray(pixels, np.float64).reshape(-1, 2)
    cm = np.asarray(table_cm, np.float64).reshape(-1, 2)
    if len(px) < 4 or len(px) != len(cm):
        raise ValueError("need >= 4 matching point pairs")
    H, _ = cv2.findHomography(px, cm, 0)
    if H is None:
        raise ValueError("degenerate point set (collinear?)")
    return H, np.linalg.norm(apply_homography(H, px) - cm, axis=1)


def apply_homography(H, points):
    p = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def outline_centroid_cm(H, outline_px):
    """Area centroid (cm) of a blob outline mapped through H; the mapped pixel centroid if the polygon degenerates."""
    poly = apply_homography(H, outline_px).astype(np.float32)
    m = cv2.moments(poly)
    if abs(m["m00"]) < 1e-9:
        return poly.mean(axis=0).astype(np.float64)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def save_homography(path, H, size, residuals_cm, points_px, points_cm):
    with open(path, "x") as f:                   # never overwrite a calibration
        json.dump({"H": np.asarray(H).tolist(), "size": list(size), "residuals_cm": np.asarray(residuals_cm).tolist(),
                   "points_px": np.asarray(points_px).tolist(), "points_cm": np.asarray(points_cm).tolist()}, f,
                  indent=1)


def load_homography(path):
    c = json.load(open(path))
    return np.asarray(c["H"], np.float64), tuple(c["size"])


def zone_mask_cm(x_cm, y_cm, axis_behind_cm, radius_cm, angle_deg):
    """Boolean mask: inside the pickup zone, polar about the pan axis (which sits axis_behind_cm behind the base
    edge). radius_cm = (near, far) measured from the base edge along each line, angle_deg = +- half width."""
    dx = x_cm + axis_behind_cm
    r = np.hypot(dx, y_cm) - axis_behind_cm
    a = np.degrees(np.arctan2(y_cm, dx))
    return (r >= radius_cm[0]) & (r <= radius_cm[1]) & (np.abs(a) <= angle_deg)


def parallax_correct(seen_cm, camera_cm, height_cm):
    """Table-plane point `seen_cm` of a point `height_cm` above the table -> that point's own (x, y) cm."""
    cx, cy, cz = camera_cm
    if not 0 <= height_cm < cz:
        raise ValueError("height must be in [0, camera height)")
    s = (cz - height_cm) / cz
    return np.array([cx + (seen_cm[0] - cx) * s, cy + (seen_cm[1] - cy) * s])


def table_plane_point(xy_cm, camera_cm, height_cm):
    """Inverse of parallax_correct: where the camera ray through a point height_cm above (x, y) meets the table.
    Used to calibrate the homography from a ball (its image centre is its centre, height_cm = its radius)."""
    cx, cy, cz = camera_cm
    if not 0 <= height_cm < cz:
        raise ValueError("height must be in [0, camera height)")
    s = cz / (cz - height_cm)
    return np.array([cx + (xy_cm[0] - cx) * s, cy + (xy_cm[1] - cy) * s])


def sphere_footprint_diameter_cm(xy_cm, camera_cm, radius_cm, step_cm=0.02):
    """Equal-area diameter (cm) of a resting sphere's silhouette on the table plane, as locate() measures it: a table
    point is covered when the camera's ray to it passes within radius_cm of the sphere's centre. Oblique views give
    an ellipse larger than the sphere (the ruler-free scale check compares this with the locator's diam_cm)."""
    c = np.asarray(camera_cm, np.float64)
    s = np.array([xy_cm[0], xy_cm[1], radius_cm], np.float64)
    reach = 4.0 * radius_cm
    g = np.arange(-reach, reach, step_cm)
    gx, gy = np.meshgrid(s[0] + g, s[1] + g)
    p = np.stack([gx, gy, np.zeros_like(gx)], -1)
    d = p - c
    t = np.clip(np.einsum("...i,i->...", d, s - c) / np.einsum("...i,...i->...", d, d), 0.0, 1.0)
    dist = np.linalg.norm(c + t[..., None] * d - s, axis=-1)
    area = np.count_nonzero(dist <= radius_cm) * step_cm ** 2
    return 2.0 * math.sqrt(area / math.pi)


def leave_one_out_cm(pixels, table_cm):
    """Per point: the error (cm) of a homography fitted WITHOUT that point, at that point. Unlike the fit residuals,
    this is not shrunk by the fit's 8 free parameters (with few points they mostly absorb the targets' noise)."""
    px = np.asarray(pixels, np.float64).reshape(-1, 2)
    cm = np.asarray(table_cm, np.float64).reshape(-1, 2)
    if len(px) < 5:
        raise ValueError("need >= 5 points (4 to fit, 1 to test)")
    out = []
    for i in range(len(px)):
        keep = np.arange(len(px)) != i
        H, _ = fit_homography(px[keep], cm[keep])
        out.append(float(np.linalg.norm(apply_homography(H, px[i:i + 1])[0] - cm[i])))
    return np.array(out)


def _lab(frame_bgr):
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


class TableLocator:
    """locate(frame) -> dict; set_reference(frames) first. All thresholds can be overridden per instance."""

    def __init__(self, H, size, camera_cm, zone_radius_cm, zone_angle_deg, axis_behind_cm, *,
                 l_thresh=L_THRESH, chroma_thresh=CHROMA_THRESH, noise_k=NOISE_K, shadow_ratio=SHADOW_RATIO,
                 shadow_chroma=SHADOW_CHROMA, min_area_px=MIN_AREA_PX, centroid_height_frac=CENTROID_HEIGHT_FRAC):
        self.H = np.asarray(H, np.float64)
        self.size = tuple(size)                  # (width, height) the homography was fitted at
        self.camera_cm = tuple(float(v) for v in camera_cm)
        self.l_thresh, self.chroma_thresh, self.noise_k = l_thresh, chroma_thresh, noise_k
        self.shadow_ratio, self.shadow_chroma = shadow_ratio, shadow_chroma
        self.min_area_px, self.centroid_height_frac = min_area_px, centroid_height_frac
        w, h = self.size
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        cm = apply_homography(self.H, np.c_[u.ravel(), v.ravel()]).reshape(h, w, 2)
        self.zone = zone_mask_cm(cm[..., 0], cm[..., 1], axis_behind_cm, zone_radius_cm, zone_angle_deg)
        if self.zone.sum() < 100:
            raise ValueError("the pickup zone covers almost no pixels: wrong homography or zone")
        self.outside = ~cv2.dilate(self.zone.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        self.ref = None

    @classmethod
    def for_calibration(cls, size, border_px=12):
        """No homography yet: identity H (so "cm" = pixels), the whole frame minus a border is the zone, the border is
        the gain reference. locate() then gives a flat marker's pixel centroid (parallax off)."""
        loc = cls.__new__(cls)
        loc.H, loc.size, loc.camera_cm = np.eye(3), tuple(size), (0.0, 0.0, 1e9)
        loc.l_thresh, loc.chroma_thresh, loc.noise_k = L_THRESH, CHROMA_THRESH, NOISE_K
        loc.shadow_ratio, loc.shadow_chroma = SHADOW_RATIO, SHADOW_CHROMA
        loc.min_area_px, loc.centroid_height_frac = MIN_AREA_PX, 0.0
        w, h = loc.size
        loc.zone = np.zeros((h, w), bool)
        loc.zone[border_px:h - border_px, border_px:w - border_px] = True
        loc.outside = ~loc.zone
        loc.ref = None
        return loc

    def _check_size(self, frame):
        if (frame.shape[1], frame.shape[0]) != self.size:
            raise ValueError(f"frame {frame.shape[1]}x{frame.shape[0]} != calibrated {self.size[0]}x{self.size[1]}")

    def set_reference(self, frames_bgr):
        """Median of >= 1 empty-zone frames; with >= 3 frames the per-pixel noise raises the thresholds."""
        for f in frames_bgr:
            self._check_size(f)
        labs = np.stack([_lab(f) for f in frames_bgr])
        self.ref = np.median(labs, axis=0)
        self.ref_noise = labs.std(axis=0) if len(labs) >= 3 else np.zeros_like(self.ref)
        self.ref_l_out = float(np.median(self.ref[..., 0][self.outside]))

    def foreground(self, frame_bgr):
        """(mask uint8 0/255 inside the zone, gain applied)."""
        if self.ref is None:
            raise RuntimeError("set_reference first")
        self._check_size(frame_bgr)
        lab = _lab(frame_bgr)
        gain = self.ref_l_out / max(float(np.median(lab[..., 0][self.outside])), 1.0)
        lab[..., 0] *= gain
        d_l = lab[..., 0] - self.ref[..., 0]
        d_c = np.hypot(lab[..., 1] - self.ref[..., 1], lab[..., 2] - self.ref[..., 2])
        l_thr = np.maximum(self.l_thresh, self.noise_k * self.ref_noise[..., 0])
        c_thr = np.maximum(self.chroma_thresh, self.noise_k * np.hypot(self.ref_noise[..., 1], self.ref_noise[..., 2]))
        ratio = lab[..., 0] / np.maximum(self.ref[..., 0], 1.0)
        shadow = (ratio >= self.shadow_ratio[0]) & (ratio <= self.shadow_ratio[1]) & (d_c < self.shadow_chroma)
        fg = ((np.abs(d_l) > l_thr) | (d_c > c_thr)) & ~shadow & self.zone
        mask = fg.astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return mask & (self.zone.astype(np.uint8) * 255), gain

    def locate(self, frame_bgr):
        """{"found", "x_cm", "y_cm", "diam_cm", "raw_cm" (before parallax), "area_px", "n_blobs", "gain",
        "touches_zone_edge", "centroid_px"}; found = False when no blob >= min_area_px is in the zone."""
        mask, gain = self.foreground(frame_bgr)
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= self.min_area_px]
        out = {"found": False, "n_blobs": len(blobs), "gain": gain}
        if not blobs:
            return out
        best = max(blobs, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        blob = (labels == best).astype(np.uint8)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline_px = contours[0].reshape(-1, 2)
        outline_cm = apply_homography(self.H, outline_px).astype(np.float32)
        diam_cm = 2.0 * math.sqrt(max(cv2.contourArea(outline_cm), 0.0) / math.pi)
        # The area centre on the table (not the mapped pixel centroid; under perspective they differ, ~0.1 mm here).
        raw = outline_centroid_cm(self.H, outline_px)
        xy = parallax_correct(raw, self.camera_cm, min(self.centroid_height_frac * diam_cm, self.camera_cm[2] * 0.5))
        edge = cv2.erode(self.zone.astype(np.uint8), np.ones((5, 5), np.uint8))
        out.update(found=True, x_cm=float(xy[0]), y_cm=float(xy[1]), diam_cm=float(diam_cm),
                   raw_cm=[float(raw[0]), float(raw[1])], area_px=int(stats[best, cv2.CC_STAT_AREA]),
                   touches_zone_edge=bool(np.any(blob & (1 - edge) & self.zone.astype(np.uint8))),
                   centroid_px=[float(centroids[best][0]), float(centroids[best][1])],
                   outline_px=outline_px.tolist())
        return out


def consistent(fix, last_xy_cm, start_area_px, max_jump_cm=4.0, area_ratio=(0.5, 1.8)):
    """During the pickup: is this fix the object alone (not merged with the arm, not half hidden)? The blob must be
    near the last good fix, of about the start size, and not run off the zone's edge (the arm enters from there)."""
    if not fix.get("found"):
        return False
    jump = math.hypot(fix["x_cm"] - last_xy_cm[0], fix["y_cm"] - last_xy_cm[1])
    ratio = fix["area_px"] / max(start_area_px, 1)
    return jump <= max_jump_cm and area_ratio[0] <= ratio <= area_ratio[1] and not fix["touches_zone_edge"]
