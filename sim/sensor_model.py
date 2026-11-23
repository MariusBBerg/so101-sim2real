"""Step 6: simulated wrist.pt and c920.pt outputs from the sim state (plans/step6_rl_pickup.md). Sim only.

Replaces rendering + the frozen perception nets during SFT data collection and PPO, so training runs at physics
speed. Structure pre-registered in LAB_NOTES (2026-11-23, Step 6); constants fitted by
experiments/rl_pickup/fit_sensor.py on outputs/rl_pickup/sensor_calib (rendered frames through the frozen nets) and
widened for the moderate / harsh severities to the real 5c-A traces.
"""

import numpy as np

from sim.wrist_camera import WRIST_CAMERA


def quat_to_mat(q):
    """MuJoCo quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


CAM_POS = np.asarray(WRIST_CAMERA["pos"], float)          # in the camera_mount body frame
CAM_ROT = quat_to_mat(WRIST_CAMERA["quat"])
FOVY_DEG = WRIST_CAMERA["fovy"]
ASPECT = 4.0 / 3.0                                         # the 160x120 wrist frame (rendered 320x240)


def wrist_cam_frame(mount_pos, mount_mat, point):
    """A world point in the nominal wrist camera's frame (MuJoCo convention: the camera looks along -z, y up)."""
    cam_pos = mount_pos + mount_mat @ CAM_POS
    return (mount_mat @ CAM_ROT).T @ (np.asarray(point, float) - cam_pos)


# ---------------------------------------------------------------------------------------------------------------
# The model. Written once over an array module `xp` (numpy or jax.numpy): every random number comes in as an
# explicit array (U uniforms in [0, 1), N standard normals), so the numpy and JAX versions are the same code and a
# parity test can feed both the same draws. Branches are xp.where, never Python if, so it vmaps / jits.
#
# Frozen constants (fitted by experiments/rl_pickup/fit_sensor.py): policies/rl_pickup/sensor_model.npz.

import config  # noqa: E402

PARAMS_PATH = config.POLICY_DIR / "rl_pickup" / "sensor_model.npz"
SEVERITIES = ("clean", "moderate", "harsh")
SEVERITY_P = (0.3, 0.4, 0.3)                  # per-episode mixture (user, 2026-11-23)
BALL_R = 0.020
LIFTED_Z = 0.08                               # cup body height above which a step counts as "lifted" (as eval harsh)
SEAT_NEAR_M = 0.03                            # the seated-bias zone (ball within this of the seat point)
SPIKE_MM = (38.0, 80.0)
PHANTOM_M = (0.04, 0.09)
PHANTOM_JITTER_M = 0.003
HOLD_STEPS = (1, 5)                           # an invisible-bank output is held this many steps
BURST_STEPS = (2, 8)
C920_PERIOD = (3, 8)
C920_AGE_MAX = 30
WRIST_U, WRIST_N = 15, 18                     # random numbers per wrist step
WRIST_EP_U = 6                                # per-episode uniforms (seated bias x y z, blind on / length / phantom share)
WRIST_EP_N = 3                                # per-episode normals (bias x y z)
C920_U, C920_N = 7, 8
C920_CARRIED_M = 0.05                         # ball this far above the table: the "carried" C920 mode (run 3)
C920_EP_U, C920_EP_N = 1, 2


def load_params(path=PARAMS_PATH):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def _quantile(xp, q, u):
    """Sample from an empirical distribution given by K evenly spaced quantiles q (K,), u in [0, 1)."""
    k = q.shape[-1]
    return xp.interp(u * (k - 1), xp.arange(k, dtype=q.dtype), q)


def wrist_visible(xp, P, ball_cam):
    """The geometric visibility rule: ball centre in front, inside the frustum widened by the ball's angular radius
    times P['vis_margin'], not farther than P['vis_dmax']."""
    depth = -ball_cam[..., 2]
    safe = xp.maximum(depth, 1e-3)
    ty = np.tan(np.radians(FOVY_DEG) / 2)
    tx = ty * ASPECT
    rad = BALL_R / safe * P["vis_margin"]
    return ((depth > BALL_R) & (depth <= P["vis_dmax"])
            & (xp.abs(ball_cam[..., 0] / safe) <= tx + rad) & (xp.abs(ball_cam[..., 1] / safe) <= ty + rad))


def wrist_reset(xp, P, sev, u, n):
    """Per-episode wrist state. sev: severity index; u (WRIST_EP_U,), n (WRIST_EP_N,)."""
    lo, hi = P["seat_bias_lo"][sev], P["seat_bias_hi"][sev]
    z3 = xp.zeros(3, dtype=xp.float32)
    return {"sev": sev, "bias": (n[:3] * P["bias_sd"]).astype(xp.float32),
            "seat_bias": (lo + u[:3] * (hi - lo)).astype(xp.float32),
            "a": z3, "drop": xp.float32(0), "hold": xp.float32(0), "hold_rel": z3, "hold_p": xp.float32(0),
            "burst": xp.float32(0), "phantom": xp.float32(0), "ph_rel": z3, "ph_p": xp.float32(0),
            **_blind_reset(xp, P, sev, u)}


def _blind_reset(xp, P, sev, u):
    """Run 3's long lift-phase blindness (see wrist_step). No blind keys in P (run 1 / 2 parameter files): never."""
    if "blind_p" not in P:
        return {"blind_on": xp.float32(0), "blind_steps": xp.float32(0), "blind_phi": xp.float32(0),
                "blind_left": xp.float32(0), "blind_used": xp.float32(0)}
    lo, hi = P["blind_steps"][0], P["blind_steps"][1]
    return {"blind_on": (u[3] < P["blind_p"][sev]).astype(xp.float32),
            "blind_steps": xp.floor(lo + u[4] * (hi - lo + 1)).astype(xp.float32),
            "blind_phi": (u[5] * P["blind_phi_max"]).astype(xp.float32),
            "blind_left": xp.float32(0), "blind_used": xp.float32(0)}


def wrist_step(xp, P, s, ball_cup, ball_cam, lifted, u, n):
    """One 30 Hz wrist.pt reading. ball_cup: the true ball in the cup seat frame (m); ball_cam: the ball in the wrist
    camera frame (m); lifted: bool. Returns ((rel (3,), p), new state)."""
    sev = s["sev"]
    rho = P["rho"]
    # Dropout: a two-state Markov chain; entry likelier when lifted (real 5c-A: dropouts in the policy phase).
    enter = xp.where(lifted, P["drop_enter_lifted"][sev], P["drop_enter_low"][sev])
    drop = xp.where(s["drop"] > 0, u[0] >= P["drop_exit"][sev], u[0] < enter).astype(xp.float32)
    # Slow error: per-episode bias + AR(1) drift whose size grows with the ball's distance from the seat (sigma
    # interpolated between the measured distance bins; noise_mult widens it to the real traces' 1-step jumps).
    a = rho * s["a"] + xp.sqrt(1 - rho ** 2) * n[:3]
    dist = xp.sqrt(xp.sum(ball_cup ** 2))
    sig = xp.stack([xp.interp(dist, P["sig_d"], P["sig"][:, k]) for k in range(3)])
    err = s["bias"] + sig * P["noise_mult"][sev] * a + xp.where(dist < SEAT_NEAR_M, s["seat_bias"], 0.0)
    # One-frame spikes (p stays high).
    sdir = n[3:6] / xp.maximum(xp.sqrt(xp.sum(n[3:6] ** 2)), 1e-6)
    spike = xp.where(u[1] < P["spike_p"][sev], (SPIKE_MM[0] + u[2] * (SPIKE_MM[1] - SPIKE_MM[0])) / 1000, 0.0) * sdir
    seen_rel = ball_cup + err + spike
    seen_p = _quantile(xp, P["p_vis_q"][sev], u[3])
    # Invisible / dropped out: an output of wrist.pt on an invisible frame, held 1-5 steps.
    bank = P["bank_id"][sev]
    nb = P["bank_p"].shape[-1]
    idx = xp.minimum((u[4] * nb).astype(xp.int32), nb - 1)
    new_hold = s["hold"] <= 0
    hold_rel = xp.where(new_hold, P["bank_rel"][bank, idx], s["hold_rel"])
    hold_p = xp.where(new_hold, P["bank_p"][bank, idx], s["hold_p"])
    hold = xp.where(new_hold, xp.floor(HOLD_STEPS[0] + u[5] * (HOLD_STEPS[1] - HOLD_STEPS[0] + 1)), s["hold"]) - 1
    # Bursts while lifted: blackout (bank output) or phantom (a confident ball 4-9 cm from the seat, real glare).
    start = (s["burst"] <= 0) & lifted & (u[6] < P["burst_p"][sev])
    burst = xp.where(start, xp.floor(BURST_STEPS[0] + u[7] * (BURST_STEPS[1] - BURST_STEPS[0] + 1)),
                     xp.maximum(s["burst"], 0.0))
    phantom = xp.where(start, (u[8] < 0.5).astype(xp.float32), s["phantom"])
    pdir = n[6:9] / xp.maximum(xp.sqrt(xp.sum(n[6:9] ** 2)), 1e-6)
    ph_rel = xp.where(start, (PHANTOM_M[0] + u[9] * (PHANTOM_M[1] - PHANTOM_M[0])) * pdir, s["ph_rel"])
    ph_p = xp.where(start, 0.6 + 0.4 * u[10], s["ph_p"])
    in_burst = burst > 0

    visible = wrist_visible(xp, P, ball_cam)
    use_seen = visible & (drop <= 0)
    rel = xp.where(use_seen, seen_rel, hold_rel)
    # A dropout (ball in view, wrist.pt unsure) has p < 0.5 by definition; a truly invisible ball keeps the bank's p
    # (wrist.pt is confidently wrong on ~12 % of clean invisible frames, ~31 % of harsh ones).
    p = xp.where(use_seen, seen_p, xp.where(visible, 0.5 * hold_p, hold_p))
    rel = xp.where(in_burst & (phantom > 0), ph_rel + n[9:12] * PHANTOM_JITTER_M, xp.where(in_burst, hold_rel, rel))
    p = xp.where(in_burst & (phantom > 0), ph_p, xp.where(in_burst, hold_p, p))
    hold = xp.where(use_seen & ~in_burst, 0.0, hold)       # a fresh bank draw after the next loss of sight
    # Long lift-phase blindness (run 3; real sessions 1 / 3: 35-45 frames in front of a white monitor or a bright
    # beige wall, LAB_NOTES Step 6): once per episode (blind_on), from the first lifted step, for blind_steps frames:
    # each frame a phantom (4-12 cm off, the real offsets' p10-p90) with the episode's share blind_phi, else the true
    # position +- blind_sd; p from the real stretches' distribution. Overrides the outputs above.
    blind = {k: s[k] for k in ("blind_on", "blind_steps", "blind_phi", "blind_left", "blind_used")}
    if "blind_p" in P:
        start_b = (s["blind_on"] > 0) & (s["blind_used"] <= 0) & lifted
        left = xp.where(start_b, s["blind_steps"], s["blind_left"])
        in_blind = left > 0
        bdir = n[12:15] / xp.maximum(xp.sqrt(xp.sum(n[12:15] ** 2)), 1e-6)
        boff = (P["blind_off_m"][0] + u[13] * (P["blind_off_m"][1] - P["blind_off_m"][0])) * bdir
        b_rel = xp.where(u[12] < s["blind_phi"], ball_cup + boff, ball_cup + n[15:18] * P["blind_sd_m"])
        b_p = _quantile(xp, P["blind_p_q"], u[14])
        rel = xp.where(in_blind, b_rel, rel)
        p = xp.where(in_blind, b_p, p)
        blind.update(blind_left=xp.maximum(left - 1, 0.0).astype(xp.float32),
                     blind_used=xp.where(start_b, 1.0, s["blind_used"]).astype(xp.float32))
    new = {"sev": sev, "bias": s["bias"], "seat_bias": s["seat_bias"], "a": a.astype(xp.float32), "drop": drop,
           "hold": hold.astype(xp.float32), "hold_rel": hold_rel.astype(xp.float32),
           "hold_p": hold_p.astype(xp.float32), "burst": xp.maximum(burst - 1, 0.0).astype(xp.float32),
           "phantom": phantom.astype(xp.float32), "ph_rel": ph_rel.astype(xp.float32), "ph_p": ph_p.astype(xp.float32),
           **blind}
    return (rel.astype(xp.float32), p.astype(xp.float32)), new


def c920_reset(xp, P, sev, u, n):
    period = xp.floor(C920_PERIOD[0] + u[0] * (C920_PERIOD[1] - C920_PERIOD[0] + 1)).astype(xp.float32)
    return {"sev": sev, "bias": (n[:2] * P["c920_bias_sd"][sev]).astype(xp.float32), "period": period,
            "count": xp.float32(0), "xy": xp.zeros(2, dtype=xp.float32), "p": xp.float32(0),
            "age": xp.float32(C920_AGE_MAX), "seen": xp.float32(0)}


def c920_step(xp, P, s, ball_cm, cup_over_m, u, n, ball_height_m=0.0):
    """One 30 Hz step of the asynchronous C920 stream. ball_cm: the true ball (cm, Step 4 frame); cup_over_m: the
    horizontal distance cup seat - ball (m; c920.pt's low-p share is tabulated against it); ball_height_m: the ball's
    height above the table (the carried mode, run-3 parameter files only). Returns ((x_cm, y_cm, p, fresh, age), new
    state); a new c920.pt output every `period` steps, the first at step 0."""
    sev = s["sev"]
    fresh = s["count"] <= 0
    occ_p = xp.interp(cup_over_m, P["c920_occ_d"], P["c920_occ_p"])     # low-p share vs cup-ball distance
    occluded = u[0] < occ_p
    outlier = u[1] < P["c920_outlier_p"]
    odir = n[2:4] / xp.maximum(xp.sqrt(xp.sum(n[2:4] ** 2)), 1e-6)
    xy_seen = ball_cm + s["bias"] + n[:2] * P["c920_noise_cm"] + xp.where(outlier, (5.0 + 10.0 * u[2]) * odir, 0.0)
    p_seen = _quantile(xp, P["c920_p_vis_q"], u[3])
    p_occ = _quantile(xp, P["c920_p_occ_q"], u[3])
    if "c920_carried_occ" in P:
        # Carried ball (run 3; real sessions 1-3, cup > 15 cm with the wrist confirming the seated ball): c920.pt was
        # trained on table balls; a lifted ball is unsure on ~1/3 of the fresh frames, its xy then jumps around, and
        # even when sure it has a long error tail (LAB_NOTES Step 6 run 3).
        carried = ball_height_m > C920_CARRIED_M
        tdir = n[6:8] / xp.maximum(xp.sqrt(xp.sum(n[6:8] ** 2)), 1e-6)
        tail = xp.where(u[5] < P["c920_carried_tail_p"],
                        (P["c920_carried_tail_cm"][0] + u[6] * (P["c920_carried_tail_cm"][1] - P["c920_carried_tail_cm"][0]))
                        * tdir, 0.0)
        xy_carried = ball_cm + n[4:6] * P["c920_carried_sd_cm"] + tail
        occ_carried = u[4] < P["c920_carried_occ"]
        xy_seen = xp.where(carried, xp.where(occ_carried, ball_cm + n[4:6] * P["c920_carried_occ_sd_cm"], xy_carried),
                           xy_seen)
        p_seen = xp.where(carried & occ_carried, p_occ, p_seen)
        occluded = occluded & ~carried            # a carried ball's unsure output is a jumping xy, not a held one
    xy_new = xp.where(occluded, s["xy"], xy_seen)
    p_new = xp.where(occluded, p_occ, p_seen)
    xy = xp.where(fresh, xy_new, s["xy"])
    p = xp.where(fresh, p_new, s["p"])
    age = xp.where(fresh, 0.0, xp.minimum(s["age"] + 1, C920_AGE_MAX))
    count = xp.where(fresh, s["period"], s["count"]) - 1
    new = {"sev": sev, "bias": s["bias"], "period": s["period"], "count": count.astype(xp.float32),
           "xy": xy.astype(xp.float32), "p": p.astype(xp.float32), "age": age.astype(xp.float32),
           "seen": xp.maximum(s["seen"], fresh.astype(xp.float32))}
    return (xy[0], xy[1], p, fresh.astype(xp.float32), age), new


class SensorNP:
    """numpy convenience wrapper for the CPU envs (SFT data, Gate 1 arm (a)): one episode's wrist + C920 streams."""

    def __init__(self, params=None):
        self.P = {k: np.asarray(v) for k, v in (params or load_params()).items()}

    def reset(self, rng, sev=None, force_blind=False):
        """force_blind: this episode gets the long lift-phase blindness (evaluation; needs a run-3 parameter file)."""
        self.rng = rng
        self.sev = int(rng.choice(3, p=SEVERITY_P)) if sev is None else int(sev)
        self.w = wrist_reset(np, self.P, self.sev, rng.random(WRIST_EP_U), rng.standard_normal(WRIST_EP_N))
        if force_blind:
            self.w["blind_on"] = np.float32(1)
        self.c = c920_reset(np, self.P, self.sev, rng.random(C920_EP_U), rng.standard_normal(C920_EP_N))

    def step(self, ball_cup, ball_cam, lifted, ball_cm, cup_over_m, ball_height_m=0.0):
        r = self.rng
        (rel, p), self.w = wrist_step(np, self.P, self.w, np.asarray(ball_cup, np.float32),
                                      np.asarray(ball_cam, np.float32), bool(lifted), r.random(WRIST_U),
                                      r.standard_normal(WRIST_N))
        c_out, self.c = c920_step(np, self.P, self.c, np.asarray(ball_cm, np.float32), float(cup_over_m),
                                  r.random(C920_U), r.standard_normal(C920_N), float(ball_height_m))
        return (np.asarray(rel, float), float(p)), tuple(float(x) for x in c_out)
