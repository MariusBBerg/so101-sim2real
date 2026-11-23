"""Step 6 run 3: fit the long lift-phase blindness of the simulated wrist sensor (sim/sensor_model.py, "blind") on
the real failure stretches, and the carried-ball mode of the simulated C920 on all real lifts, and write policies/rl_pickup/sensor_model_run3.npz = the frozen sensor_model.npz + the
blind parameters (the old file stays unchanged: runs 1 / 2 and their gates stay reproducible).

Stretches (LAB_NOTES Step 6 real sessions 1 and 3; the ball was seated in the cup in all four, seen in the frames):
session 1 trial06_a1 k64-108 and trial10_a1 k70-104 (white monitor behind the ball), session 3 trial01_a1 k62-98 and
trial02_a1 k59-101 (bright beige wall). Fitted: the p distribution (21 quantiles of all frames); the phantom offsets
(frames > 40 mm from the seat reading (10, 0, 3) mm: p10-p90); the near-seat scatter. Set by hand from the same data:
the length range 20-45 frames (observed 35-45; the user's 20-45), the phantom share per episode U[0, 0.75] (observed
2-74 % per stretch), the share of blinded episodes per severity (clean 0, moderate 0.4, harsh 0.6; pre-registered).

C920 carried mode: every fresh C920 output of the three real sessions with the cup > 15 cm up and the wrist confirming
the seated ball within +-3 steps (p >= 0.9, |rel| < 25 mm); the true ball = the cup seat from the encoders'
kinematics (sim/pickup_rl.ActorInputs). Fitted: the unsure share (p < 0.5), the sure frames' spread (robust sd per
axis, pooled) and tail (share > 8 cm, its p50-p95 range), the unsure frames' xy scatter (robust sd).
(First version: wrist blindness only. Its check on run 2 failed: 62 / 64 successes. The real traces showed the C920
failing at the same moments; LAB_NOTES Step 6 run 3.)

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.fit_blind
"""

import hashlib
import json

import numpy as np

import config
from sim import sensor_model as S

STRETCHES = (("20261123_160515", "trial06_a1", 64, 108), ("20261123_160515", "trial10_a1", 70, 104),
             ("20261123_171532", "trial01_a1", 62, 98), ("20261123_171532", "trial02_a1", 59, 101))
SEAT_READING_MM = np.array([10.0, 0.0, 3.0])
PHANTOM_MM = 40.0
OUT = config.POLICY_DIR / "rl_pickup" / "sensor_model_run3.npz"
BLIND_P = (0.0, 0.4, 0.6)
BLIND_STEPS = (20, 45)
BLIND_PHI_MAX = 0.75


def main():
    P_all, D_all, near = [], [], []
    for run, tag, a, b in STRETCHES:
        t = json.load(open(config.DATA_DIR / "pickup_step6_real" / run / f"{tag}.json"))["trace"]
        seg = [s for s in t if a <= s["k"] <= b]
        p = np.array([s["wrist_p"] for s in seg])
        r = np.array([s["wrist_rel_mm"] for s in seg])
        d = np.linalg.norm(r - SEAT_READING_MM, axis=1)
        P_all.append(p)
        D_all.append(d)
        near.append(r[d <= PHANTOM_MM] - SEAT_READING_MM)
        print(f"{run} {tag}: {len(seg)} frames, p<0.5 {np.mean(p < .5):.0%}, phantom share {np.mean(d > PHANTOM_MM):.0%}")
    P_all, D_all, near = np.concatenate(P_all), np.concatenate(D_all), np.concatenate(near)
    params = S.load_params()
    params.update(
        blind_p=np.asarray(BLIND_P, np.float32), blind_steps=np.asarray(BLIND_STEPS, np.float32),
        blind_phi_max=np.float32(BLIND_PHI_MAX),
        blind_off_m=np.asarray(np.percentile(D_all[D_all > PHANTOM_MM], [10, 90]) / 1000, np.float32),
        blind_sd_m=np.float32(near.std() / 1000), blind_p_q=np.asarray(np.quantile(P_all, np.linspace(0, 1, 21)),
                                                                        np.float32))
    print(f"blind: p quantiles {params['blind_p_q'].round(2).tolist()}; phantom offsets {params['blind_off_m'] * 100} cm; "
          f"near-seat sd {params['blind_sd_m'] * 1000:.1f} mm; {len(P_all)} frames")
    params.update(fit_c920_carried())
    np.savez(OUT, **params)
    print(f"wrote {OUT} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


SESSIONS = ("20261123_160515", "20261123_165716", "20261123_171532")
CARRIED_CUP_CM = 15.0
TAIL_CM = 8.0


def fit_c920_carried():
    import glob
    from experiments.pickup.perception_data import build_const
    from sim.pickup_model import build_pickup_model
    from sim.pickup_rl import ActorInputs
    from sim.throw_model import counts_to_angles
    const = build_const()
    inputs = ActorInputs(build_pickup_model(), const["rest"])
    err, p_all = [], []
    for run in SESSIONS:
        for f in sorted(glob.glob(str(config.DATA_DIR / "pickup_step6_real" / run / "trial*_a?.json"))):
            t = json.load(open(f))["trace"]
            for s in t:
                if s["c920_age"] != 0 or s["c920_ball_cm"] is None or s["cup_z_cm"] < CARRIED_CUP_CM:
                    continue
                near = [u for u in t if abs(u["k"] - s["k"]) <= 3]
                if not any(u["wrist_p"] >= 0.9 and np.linalg.norm(u["wrist_rel_mm"]) < 25 for u in near):
                    continue
                enc = counts_to_angles({m + 1: float(s["pos"][m]) for m in range(6)}, calibrated=True)
                o = inputs(np.zeros(3), 0.0, np.zeros(5, np.float32), enc, np.zeros(6), np.asarray(s["goal"], float))
                seat = np.array([o[27] * 12 + 18, o[28] * 20])
                err.append(np.array(s["c920_ball_cm"]) - seat)
                p_all.append(s["c920_p"])
    err, p_all = np.array(err), np.array(p_all)
    sure = p_all >= 0.5
    e_sure = err[sure]
    r_sure = np.linalg.norm(e_sure, axis=1)
    core = e_sure[r_sure <= TAIL_CM]
    robust = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))    # noqa: E731
    out = {"c920_carried_occ": np.float32(np.mean(~sure)),
           "c920_carried_sd_cm": np.float32(robust(core.ravel())),
           "c920_carried_tail_p": np.float32(np.mean(r_sure > TAIL_CM)),
           "c920_carried_tail_cm": np.asarray(np.percentile(r_sure[r_sure > TAIL_CM], [50, 95])
                                              if np.any(r_sure > TAIL_CM) else [TAIL_CM, TAIL_CM], np.float32),
           "c920_carried_occ_sd_cm": np.float32(robust(err[~sure].ravel()) if np.any(~sure) else 5.0)}
    print(f"C920 carried: {len(err)} fresh frames; unsure {out['c920_carried_occ']:.2f}; sure sd "
          f"{out['c920_carried_sd_cm']:.1f} cm, tail > {TAIL_CM:.0f} cm {out['c920_carried_tail_p']:.2f} "
          f"({out['c920_carried_tail_cm'].round(1)} cm); unsure xy sd {out['c920_carried_occ_sd_cm']:.1f} cm")
    return out


if __name__ == "__main__":
    main()
