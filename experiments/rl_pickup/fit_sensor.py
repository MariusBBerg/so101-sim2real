"""Step 6.0: fit the simulated sensors (sim/sensor_model.py) -> policies/rl_pickup/sensor_model.npz.

Clean level: fitted on rendered frames through the frozen nets (outputs/rl_pickup/sensor_calib, sensor_calib_data.py).
Moderate / harsh: the clean error shape, widened to the real 5c-A traces (data/pickup_5ca_real/20261122_225652 =
moderate, 20261122_232456 = harsh; policy phase): dropout share and run length, 1-step jump p90 (noise_mult tuned by
bisection running the model itself over the calibration trajectories), p quantiles, spike rate; seated bias, burst
rates and the C920 bias factor are the pre-registered values (LAB_NOTES 2026-11-23, Step 6).
Prints the checks (model vs target) and the sha256 of the written file.

Run from the repo root:  .venv/bin/python -m experiments.rl_pickup.fit_sensor
"""

import glob
import hashlib
import json

import numpy as np

import config
from sim import sensor_model as S

CALIB = config.ROOT / "outputs" / "rl_pickup" / "sensor_calib"
REAL = {"moderate": "20261122_225652", "harsh": "20261122_232456"}
K_Q = 21                                    # quantiles per p distribution
BANK = 512
SEAT_BIAS = {"lo": (-0.01, -0.01, -0.01), "hi": (0.03, 0.01, 0.005)}    # moderate / harsh (pre-registered)
BURST_P = {"clean": 0.0, "moderate": 0.01, "harsh": 0.03}               # per lifted step (harsh = eval_5cb_sim's)
SPIKE_P_REAL = 0.019                        # half the real > 38 mm jump rate (one spike = two jumps)
C920_BIAS_FACTOR = 2.0                      # moderate / harsh (real bowl 2.0 cm vs sim 1.2 cm)
POLICY_STAGE = 4
C920_OCC_EDGES = (0.0, 0.03, 0.06, 0.10, 0.20, 2.0)


def load():
    W, C, ep0 = [], [], 0
    for f in sorted(glob.glob(str(CALIB / "shard_*.npz"))):
        d = np.load(f)
        w, c = d["wrist"].astype(float), d["c920"].astype(float)
        w[:, 0] += ep0
        c[:, 0] += ep0
        ep0 += int(w[:, 0].max()) + 1
        W.append(w)
        C.append(c)
    cols = list(d["wrist_cols"])
    W = {k: v for k, v in zip(cols, np.concatenate(W).T)}
    C = {k: v for k, v in zip(list(d["c920_cols"]), np.concatenate(C).T)}
    return W, C


def real_targets(run):
    P, runs, J = [], [], []
    for f in sorted(glob.glob(str(config.DATA_DIR / "pickup_5ca_real" / run / "trial*_a*.json"))):
        t = json.load(open(f))["trace"]
        pol = [s for s in t if s["phase"] == "policy" and s["wrist_p"] is not None and s.get("raw_wrist_mm")]
        if len(pol) < 2:
            continue
        p = np.array([s["wrist_p"] for s in pol])
        r = np.array([s["raw_wrist_mm"] for s in pol], float)
        P.append(p)
        cur = 0
        for b in p < .5:
            if b:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        ok = (p[1:] >= .5) & (p[:-1] >= .5)
        J.append(np.linalg.norm(r[1:] - r[:-1], axis=1)[ok])
    P = np.concatenate(P)
    return {"drop_share": float(np.mean(P < .5)), "run_mean": float(np.mean(runs)),
            "jump_p90_mm": float(np.percentile(np.concatenate(J), 90)),
            "p_q": np.quantile(P[P >= .5], np.linspace(0, 1, K_Q))}


def episodes(W):
    ep = W["ep"]
    starts = np.r_[0, np.where(np.diff(ep) != 0)[0] + 1, len(ep)]
    return [slice(a, b) for a, b in zip(starts[:-1], starts[1:])]


def fit_visibility(W):
    L = W["vis"] > 0.5
    cam = np.c_[W["cx"], W["cy"], W["cz"]]
    best = None
    for m in np.linspace(-1.0, 3.0, 17):
        for dmax in np.linspace(0.15, 0.45, 13):
            v = S.wrist_visible(np, {"vis_margin": m, "vis_dmax": dmax}, cam)
            acc = np.mean(v == L)
            if best is None or acc > best[0]:
                best = (acc, m, dmax)
    acc, m, dmax = best
    v = S.wrist_visible(np, {"vis_margin": m, "vis_dmax": dmax}, cam)
    print(f"visibility rule: margin {m:.2f}, dmax {dmax:.3f} m -> agreement with the segmentation label {acc:.3f} "
          f"(pre-registered >= 0.95); with clean wrist.pt p>=0.5: {np.mean(v == (W['p'] >= .5)):.3f}; "
          f"label visible share {L.mean():.3f}, rule {v.mean():.3f}")
    return m, dmax, acc


def fit_error(W, eps):
    b = np.c_[W["bx"], W["by"], W["bz"]]
    e = np.c_[W["rx"], W["ry"], W["rz"]] - b
    ok = (W["vis"] > 0.5) & (W["p"] >= 0.5)
    dist = np.linalg.norm(b, axis=1)
    ep_mean = np.zeros_like(e)
    means = []
    for s in eps:
        m = ok[s]
        if m.sum() >= 10:
            mu = e[s][m].mean(0)
            ep_mean[s] = mu
            means.append(mu)
    bias_sd = np.std(means, axis=0)
    r = e - ep_mean
    # sigma(d) per axis: robust std per distance bin, then a weighted line.
    edges = np.array([0, .02, .04, .06, .08, .10, .13, .16, .22])
    mids, sig, wts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (dist >= lo) & (dist < hi)
        if m.sum() > 50:
            mids.append(np.median(dist[m]))
            sig.append(1.4826 * np.median(np.abs(r[m] - np.median(r[m], 0)), 0))
            wts.append(np.sqrt(m.sum()))
    mids, sig = np.array(mids), np.array(sig)
    sig_at = np.stack([np.interp(dist, mids, sig[:, a]) for a in range(3)], axis=1)
    z = r / sig_at
    rho = np.zeros(3)
    pairs = ok[1:] & ok[:-1] & (W["ep"][1:] == W["ep"][:-1]) & (W["t"][1:] == W["t"][:-1] + 1)
    for a in range(3):
        rho[a] = np.corrcoef(z[1:, a][pairs], z[:-1, a][pairs])[0, 1]
    print(f"wrist error: bias_sd {np.round(bias_sd * 1000, 1)} mm, rho {np.round(rho, 3)}, sigma (mm) at "
          + ", ".join(f"{d * 100:.0f} cm {np.round(v * 1000, 1)}" for d, v in zip(mids, sig)))
    for lag in (5, 15):
        pl = ok[lag:] & ok[:-lag] & (W["ep"][lag:] == W["ep"][:-lag]) & (W["t"][lag:] == W["t"][:-lag] + lag)
        meas = [np.corrcoef(z[lag:, a][pl], z[:-lag, a][pl])[0, 1] for a in range(3)]
        print(f"  lag {lag}: measured {np.round(meas, 2)} vs AR(1) {np.round(rho ** lag, 2)} "
              f"(the per-episode bias carries the rest)")
    return bias_sd, mids, sig, rho


def markov_rates(drop, valid, same):
    """(enter, exit) per step of a 0/1 dropout series over consecutive valid steps."""
    pr = valid[1:] & valid[:-1] & same
    a, b = drop[:-1][pr], drop[1:][pr]
    enter = np.mean(b[a == 0]) if np.any(a == 0) else 0.0
    exit_ = np.mean(b[a == 1] == 0) if np.any(a == 1) else 1.0
    return float(enter), float(exit_)


def simulate(P, W, eps, sev, seed=0):
    """Run the wrist model over the calibration trajectories. Returns rel (N, 3), p (N,)."""
    rng = np.random.default_rng(seed)
    rel, p = np.zeros((len(W["t"]), 3)), np.zeros(len(W["t"]))
    b = np.c_[W["bx"], W["by"], W["bz"]]
    cam = np.c_[W["cx"], W["cy"], W["cz"]]
    for s in eps:
        st = S.wrist_reset(np, P, sev, rng.random(S.WRIST_EP_U), rng.standard_normal(S.WRIST_EP_N))
        for i in range(s.start, s.stop):
            (rel[i], p[i]), st = S.wrist_step(np, P, st, b[i], cam[i], W["cup_z"][i] > S.LIFTED_Z,
                                              rng.random(S.WRIST_U), rng.standard_normal(S.WRIST_N))
    return rel, p


def jump_stats(W, rel, p, mask):
    pairs = mask[1:] & mask[:-1] & (p[1:] >= .5) & (p[:-1] >= .5) & (W["ep"][1:] == W["ep"][:-1])
    j = np.linalg.norm(rel[1:] - rel[:-1], axis=1)[pairs] * 1000
    return np.percentile(j, 90), np.mean(p[mask] < .5)


def main():
    W, C = load()
    eps = episodes(W)
    print(f"calibration data: {len(W['t'])} wrist steps, {len(eps)} episodes, {len(C['t'])} C920 frames")
    m, dmax, vis_acc = fit_visibility(W)
    bias_sd, sig_d, sig, rho = fit_error(W, eps)

    vis = S.wrist_visible(np, {"vis_margin": m, "vis_dmax": dmax}, np.c_[W["cx"], W["cy"], W["cz"]])
    same = (W["ep"][1:] == W["ep"][:-1]) & (W["t"][1:] == W["t"][:-1] + 1)
    lifted = W["cup_z"] > S.LIFTED_Z
    drop_c = (W["p"] < .5).astype(float)
    enter_low, exit_c = markov_rates(drop_c, vis & ~lifted, same)
    enter_lift, _ = markov_rates(drop_c, vis & lifted, same)
    b = np.c_[W["bx"], W["by"], W["bz"]]
    e = np.linalg.norm(np.c_[W["rx"], W["ry"], W["rz"]] - b, axis=1)
    okc = vis & (W["p"] >= .5)
    sig_max = np.interp(np.linalg.norm(b[okc], axis=1), sig_d, sig.max(1))
    spike_c = float(np.mean(e[okc] > 0.038 + 3 * sig_max))
    print(f"clean dropout: enter low {enter_low:.4f} / lifted {enter_lift:.4f}, exit {exit_c:.3f}; spike rate "
          f"{spike_c:.4f}")

    rng = np.random.default_rng(0)
    inv_c = np.where(~vis)[0]
    inv_h = np.where(~vis | (W["burst"] > 0))[0]
    bank_c, bank_h = rng.choice(inv_c, BANK), rng.choice(inv_h, BANK)
    bank_rel = np.stack([np.c_[W["rx"], W["ry"], W["rz"]][bank_c], np.c_[W["hrx"], W["hry"], W["hrz"]][bank_h]])
    bank_p = np.stack([W["p"][bank_c], W["hp"][bank_h]])
    print(f"invisible banks: clean P(p>=.5) {np.mean(bank_p[0] >= .5):.3f}, harsh {np.mean(bank_p[1] >= .5):.3f}")
    q = np.linspace(0, 1, K_Q)
    p_vis_clean = np.quantile(W["p"][okc], q)

    real = {k: real_targets(v) for k, v in REAL.items()}
    for k, v in real.items():
        print(f"real {k}: dropout {v['drop_share']:.3f}, run mean {v['run_mean']:.2f}, jump p90 {v['jump_p90_mm']:.1f} mm")
    # Moderate / harsh dropout: exit from the run length, entry from the share (stationary share = in / (in + out)).
    drop_exit = [exit_c] + [1 / real[k]["run_mean"] for k in ("moderate", "harsh")]
    enter_real = [real[k]["drop_share"] * (1 / real[k]["run_mean"]) / (1 - real[k]["drop_share"])
                  for k in ("moderate", "harsh")]

    f32 = lambda x: np.asarray(x, np.float32)    # noqa: E731
    P = {"vis_margin": f32(m), "vis_dmax": f32(dmax), "rho": f32(rho), "sig_d": f32(sig_d), "sig": f32(sig),
         "bias_sd": f32(bias_sd), "noise_mult": f32([1, 1, 1]),
         # The real rates were measured in the policy phase only; used at all heights (no real approach-phase label).
         "drop_enter_low": f32([enter_low] + enter_real), "drop_enter_lifted": f32([enter_lift] + enter_real),
         "drop_exit": f32(drop_exit), "spike_p": f32([spike_c, SPIKE_P_REAL, SPIKE_P_REAL]),
         "burst_p": f32([BURST_P[s] for s in S.SEVERITIES]),
         "seat_bias_lo": f32([[0, 0, 0], SEAT_BIAS["lo"], SEAT_BIAS["lo"]]),
         "seat_bias_hi": f32([[0, 0, 0], SEAT_BIAS["hi"], SEAT_BIAS["hi"]]),
         "p_vis_q": f32([p_vis_clean, real["moderate"]["p_q"], real["harsh"]["p_q"]]),
         "bank_id": np.array([0, 1, 1], np.int32), "bank_rel": f32(bank_rel), "bank_p": f32(bank_p)}

    # noise_mult: bisection on the policy-stage 1-step jump p90 (simulated vs real), fitted on moderate with its
    # bursts off. Harsh uses the same value: both real runs jump alike (p90 25 vs 28 mm) and differ in dropouts; harsh
    # adds the bursts / phantoms on top (its jumps then exceed the real ones, by design).
    pol = W["stage"] == POLICY_STAGE
    burst_mod = P["burst_p"][1]
    P["burst_p"][1] = 0.0
    for sev, k in ((1, "moderate"),):
        lo, hi = 1.0, 12.0
        for _ in range(12):
            mid = (lo + hi) / 2
            P["noise_mult"][sev] = mid
            rel, p = simulate(P, W, eps, sev)
            j90, _ = jump_stats(W, rel, p, pol)
            lo, hi = (mid, hi) if j90 < real[k]["jump_p90_mm"] else (lo, mid)
        P["noise_mult"][sev] = (lo + hi) / 2
    P["noise_mult"][2] = P["noise_mult"][1]
    P["burst_p"][1] = burst_mod
    print(f"noise_mult: {np.round(P['noise_mult'], 2)}")

    # Checks: the model on the same trajectories vs its targets.
    print("checks (model on the calibration trajectories):")
    dist = np.linalg.norm(b, axis=1)
    for sev, name in enumerate(S.SEVERITIES):
        rel, p = simulate(P, W, eps, sev, seed=1)
        j90, drop = jump_stats(W, rel, p, pol)
        target = (f"clean pixels jump p90 {jump_stats(W, np.c_[W['rx'], W['ry'], W['rz']], W['p'], pol)[0]:.1f} "
                  f"dropout {np.mean(W['p'][pol] < .5):.3f}" if sev == 0 else
                  f"real jump p90 {real[name]['jump_p90_mm']:.1f} dropout {real[name]['drop_share']:.3f}")
        err = np.linalg.norm(rel - b, axis=1) * 1000
        line = []
        for lo_, hi_ in ((0, .03), (.06, .10), (.10, .15), (.15, .22)):
            mm = vis & (p >= .5) & (dist >= lo_) & (dist < hi_)
            line.append(f"{np.median(err[mm]):.1f}" if mm.sum() else "-")
        print(f"  {name:8s}: policy-stage jump p90 {j90:.1f} mm, dropout {drop:.3f} (target: {target}); "
              f"error median by distance 0-3/6-10/10-15/15-22 cm: {'/'.join(line)} mm")
    pix = []
    for lo_, hi_ in ((0, .03), (.06, .10), (.10, .15), (.15, .22)):
        mm = okc & (dist >= lo_) & (dist < hi_)
        pix.append(f"{np.median(e[mm] * 1000):.1f}")
    eh = np.linalg.norm(np.c_[W["hrx"], W["hry"], W["hrz"]] - b, axis=1)
    okh = vis & (W["hp"] >= .5)
    print(f"  pixels clean error medians: {'/'.join(pix)} mm; sim-augment (harsh renders): error median "
          f"{np.median(eh[okh]) * 1000:.1f} mm, policy-stage jump p90 "
          f"{jump_stats(W, np.c_[W['hrx'], W['hry'], W['hrz']], W['hp'], pol)[0]:.1f}, dropout lifted "
          f"{np.mean(W['hp'][vis & lifted] < .5):.3f}")

    # C920.
    vis_c = C["op"] >= .5
    # Low-p share tabulated against the cup-ball distance (the fit found no arm occlusion near the ball; the low-p
    # frames are mostly knocked-away balls far from the cup).
    occ_d, occ_p = [], []
    for lo_, hi_ in zip(C920_OCC_EDGES[:-1], C920_OCC_EDGES[1:]):
        mm = (C["cup_over"] >= lo_) & (C["cup_over"] < hi_)
        occ_d.append(np.median(C["cup_over"][mm]))
        occ_p.append(float(np.mean(~vis_c[mm])))
    err = np.c_[C["ox"] - C["tx"], C["oy"] - C["ty"]]
    # Error fit only on balls resting in / near the pickup zone (knocked-away balls far off it dominated a plain std).
    on_table = vis_c & (C["ball_z"] < 0.03) & (C["tx"] > 5) & (C["tx"] < 35) & (np.abs(C["ty"]) < 25)
    means = []
    resid = np.zeros_like(err)
    for e_ in np.unique(C["ep"]):
        mm = on_table & (C["ep"] == e_)
        if mm.sum() >= 4:
            mu = err[mm].mean(0)
            means.append(mu)
            resid[C["ep"] == e_] = err[C["ep"] == e_] - mu
    means = np.array(means)
    c_bias = float(1.4826 * np.median(np.abs(means - np.median(means, 0))))      # robust sd, both axes pooled
    c_noise = float(1.4826 * np.median(np.abs(resid[on_table])))
    c_out = float(np.mean(np.linalg.norm(resid[on_table], axis=1) > 5.0))
    P.update({"c920_bias_sd": f32([c_bias, c_bias * C920_BIAS_FACTOR, c_bias * C920_BIAS_FACTOR]),
              "c920_noise_cm": f32(c_noise), "c920_outlier_p": f32(c_out), "c920_occ_d": f32(occ_d),
              "c920_occ_p": f32(occ_p),
              "c920_p_vis_q": f32(np.quantile(C["op"][vis_c], q)), "c920_p_occ_q": f32(np.quantile(C["op"][~vis_c], q))})
    ea = np.linalg.norm(np.c_[C["ax"] - C["tx"], C["ay"] - C["ty"]], axis=1)
    print(f"C920: low-p share vs cup-ball distance "
          + ", ".join(f"{d * 100:.0f} cm {v:.3f}" for d, v in zip(occ_d, occ_p)) + "; "
          f"bias sd {c_bias:.2f} cm, noise {c_noise:.2f} cm, outliers > 5 cm {c_out:.3f}; total error median "
          f"{np.median(np.linalg.norm(err[on_table], axis=1)):.2f} cm (augmented frames: "
          f"{np.median(ea[(C['ap'] >= .5) & (C['ball_z'] < .03)]):.2f} cm, P(p>=.5) {np.mean(C['ap'] >= .5):.2f})")

    S.PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(S.PARAMS_PATH, **P)
    print(f"wrote {S.PARAMS_PATH} sha256 {hashlib.sha256(S.PARAMS_PATH.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
