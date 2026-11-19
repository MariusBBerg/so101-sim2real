"""Throw F3 scoring: the pre-registered rule on data/throw_f3/real/throw*.json.

    .venv/bin/python -m experiments.throw.f3_score

Rule (LAB_NOTES "Throw F3"): the sim passes if the median real landing lies within
THROW_F3_RULE_CM of the forecast and >= THROW_F3_MIN_LANDED throws release and land.
"Median landing" = (median x, median y); distance to the forecast in the ruler frame.
A throw "landed" if the user typed x and y for it.
Description only: spread, the gripper's time to the ball-free gap (F2: 288 ms from the open
command), and the edge-to-axis frame check.
"""

import json

import numpy as np

import config
from experiments.throw.f3_plan import forecast_dir, forecast_from_edge, load_forecast



def score(landings, forecast_xy):
    """landings: list of (x_cm, y_cm) or None per throw. Returns the rule's numbers."""
    landed = np.array([p for p in landings if p is not None], float).reshape(-1, 2)
    result = {"throws": len(landings), "landed": len(landed)}
    if len(landed):
        median = np.median(landed, axis=0)
        result.update(median_cm=median.tolist(),
                      error_cm=float(np.hypot(*(median - np.array(forecast_xy)))),
                      std_cm=np.std(landed, axis=0, ddof=1).tolist() if len(landed) > 1 else None)
    result["passes"] = bool(len(landed) >= config.THROW_F3_MIN_LANDED
                            and result.get("error_cm", np.inf) <= config.THROW_F3_RULE_CM)
    return result


def gripper_free_time(log, t_open):
    """ms from the open command until the gripper reads >= THROW_F2_RELEASE (ball free)."""
    s = log["samples"]["6"]
    t, q = np.array(s["t"]), np.array(s["position"])
    cross = t[(t > t_open) & (q >= config.THROW_F2_RELEASE)]
    return float((cross[0] - t_open) * 1000) if len(cross) else None


def main():
    forecast = load_forecast()
    forecast_xy = forecast_from_edge(forecast)
    t_open = forecast["throw"]["t_open"]
    logs = [json.loads(p.read_text()) for p in sorted((forecast_dir() / "real").glob("throw*.json"))]
    if not logs:
        raise SystemExit("No throws logged yet.")
    landings = []
    for log in logs:
        meta = log["meta"]
        x, y = meta["landing"]["x_cm"], meta["landing"]["y_cm"]
        landings.append((x, y) if x is not None else None)
        free = gripper_free_time(log, t_open) if t_open is not None else None  # catapult: no open
        print(f"{meta['name']}: landing {meta['landing']['text']!r}"
              + (f", gripper free after {free:.0f} ms" if free is not None else ""))
    result = score(landings, forecast_xy)
    print(f"\nForecast {forecast['name']} (ruler frame): x {forecast_xy[0]:.1f}, y {forecast_xy[1]:+.1f} cm")
    print(json.dumps(result, indent=2))
    axis = {log["meta"]["edge_to_axis_cm"] for log in logs} - {None}
    print(f"Edge -> pan axis measured: {sorted(axis) or 'not measured'} (sim 2.6 cm)")
    print("PASS" if result["passes"] else "FAIL", "(pre-registered rule)")


if __name__ == "__main__":
    main()
