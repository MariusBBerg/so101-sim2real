"""Score frozen Exp 11 trajectories against the logger's per-motor timestamps."""

import hashlib
import json

import numpy as np

import config

BATCH = "batch1"
ROOT = config.DATA_DIR / "stream_test"
MARGIN = 2.0
LAG_MS = np.arange(-150, 151)
MODELS = ("v1", "v2")


def checked_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return raw


def winner(a, b):
    if a - b >= MARGIN:
        return "v2"
    if b - a >= MARGIN:
        return "v1"
    return "tie"


def motor_score(samples, t_pred, predicted, motor):
    t = np.asarray(samples["t"], dtype=float)
    pos = np.asarray(samples["position"], dtype=float)
    if (t.ndim != 1 or len(t) < 2 or t.shape != pos.shape or np.any(np.diff(t) <= 0)
            or not np.isfinite(t).all() or not np.isfinite(pos).all()):
        raise ValueError(f"Invalid samples for motor {motor}")
    end = t_pred[-1]
    mask = (t >= 0) & (t <= end)
    ts, y = t[mask], pos[mask]
    if len(ts) < 2 or np.max(np.diff(np.r_[0., ts, end])) > 0.05:
        raise ValueError(f"Incomplete stream or sampling gap above 50 ms on motor {motor}")
    if motor in (5, 6):
        pre = (t >= -0.2) & (t < 0)
        if not pre.any():
            raise ValueError("Missing pre-hold for passive-joint displacement score")
        y = y - np.median(pos[pre])
        predicted = predicted - predicted[0]
    rmse = np.sqrt(np.mean((np.interp(ts, t_pred, predicted) - y)**2))
    # Every lag uses precisely the same samples, including at the search boundaries.
    use = (ts >= 0.150) & (ts <= end - 0.150)
    lag_mse = np.array([np.mean((np.interp(ts[use] - ms / 1000, t_pred, predicted)
                                 - y[use])**2) for ms in LAG_MS])
    identifiable = np.ptp(y[use]) >= 4 and np.ptp(predicted) >= 4
    return rmse, lag_mse, identifiable


def lag_text(curve, identifiable):
    if not identifiable:
        return "n/a"
    tied = LAG_MS[np.isclose(curve, np.min(curve), rtol=0, atol=1e-10)]
    return str(tied[np.argmin(abs(tied))])


def score_file(key, entry, cmd, log, order):
    meta = log["meta"]
    index = order.index(key)
    if (meta["command_sha256"] != entry["command_sha256"] or meta["name"] != key
            or meta["p_gain"] != entry["p_gain"] or meta["order"] != index
            or meta["run_order"][:index+1] != order[:index+1]):
        raise ValueError(f"{key}: command identity, gain or preceding session order changed")
    writes = [w for w in log["goal_writes"] if w["phase"] == "stream"]
    if ([w["goal"] for w in writes] != cmd["goals"] or
            not np.allclose([w["t_due"] for w in writes], np.arange(len(writes))/cmd["rate_hz"],
                            rtol=0, atol=1e-8)):
        raise ValueError(f"{key}: logged goal sequence differs from registration")
    t = np.asarray(entry["t_s"])
    metrics = {}
    for name in MODELS:
        q = np.asarray(entry[name])
        scores = [motor_score(log["samples"][str(j)], t, q[:, j-1], j) for j in range(1, 7)]
        primary = [scores[j-1] for j in entry["primary_motors"]]
        metrics[name] = [(s[0], lag_text(s[1], s[2])) for s in scores]
        metrics[name].append((np.sqrt(np.mean([s[0]**2 for s in primary])),
                              lag_text(np.mean([s[1] for s in primary], axis=0),
                                       any(s[2] for s in primary))))
    return metrics


def main():
    folder = ROOT / "predictions"
    reg = json.loads(checked_bytes(folder / f"{BATCH}.json",
                                   (folder / f"{BATCH}.sha256").read_text().strip()))
    deltas = []
    print("file joint | v1 RMSE lag_ms | v2 RMSE lag_ms | winner (2-count margin)")
    for key, entry in reg["files"].items():
        cmd = json.loads(checked_bytes(ROOT / "commands" / f"{key}.json", entry["command_sha256"]))
        path = ROOT / "real" / f"{key}.json"
        if not path.exists():
            print("Pending", key)
            continue
        metrics = score_file(key, entry, cmd, json.loads(path.read_text()), reg["order"])
        for label, (a, la), (b, lb) in zip((*range(1, 7), "file"), metrics["v1"], metrics["v2"]):
            print(f"{key} {label}  {a:.3f} {la:>4}   {b:.3f} {lb:>4}   {winner(a,b)}")
        deltas.append(metrics["v1"][-1][0] - metrics["v2"][-1][0])
    if len(deltas) != len(reg["files"]):
        raise SystemExit("Incomplete batch; no batch verdict")
    d = np.asarray(deltas)
    verdict = "inconclusive"
    for sign, name in ((1, "v2"), (-1, "v1")):
        if (sign*d).mean() >= MARGIN and 3*np.count_nonzero(sign*d >= MARGIN) >= 2*len(d):
            verdict = name
    print(f"{BATCH}: mean paired v1 minus v2 RMSE {d.mean():+.3f} counts; {verdict}")


if __name__ == "__main__":
    main()
