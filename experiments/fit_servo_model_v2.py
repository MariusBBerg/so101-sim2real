"""Report all 26 development runs. Set REFIT=True to repeat the offline fit."""

from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import config
from experiments.servo_model import simulate_segment
from experiments.servo_model_v2_steps import WINDOW, Segment, read_run, rmse, stop_error
from sim.fitted_servo import load_params
from sim.servo_model_v2 import FITTED, JointLoad, Parameters, simulate_hold

REFIT = False
SETS = ("exp1", "exp2", "exp5_extended", "exp7_elbow")
FIT_TIMES = np.arange(201) * 0.006
MOTION_WINDOW = 0.6


@dataclass(frozen=True)
class Run:
    path: Path
    p: int
    amplitude: int
    load: JointLoad
    segments: list[Segment]


def development_runs():
    runs = []
    for folder in SETS:
        for p in (16, 32):
            for amp in ((200,) if folder == "exp1" else (50, 100, 200, 400)):
                suffix = "" if folder == "exp1" else f"_A{amp}"
                path = config.DATA_DIR / folder / f"pan_step_real_P{p}{suffix}.json"
                meta, segments = read_run(path)
                if meta["p_gain"] != p or segments[0].after - segments[0].before != amp:
                    raise ValueError(f"{path}: gain or commanded amplitude mismatch")
                load = JointLoad.from_pose(meta["start_pose"], meta["motor"])
                runs.append(Run(path, p, amp, load, segments))
    return runs


def fit(runs):
    data = [(run, s, np.interp(FIT_TIMES, s.t, s.q)) for run in runs for s in run.segments]

    def residuals(log_parameters):
        params = Parameters(*map(float, np.exp(log_parameters)))
        errors = []
        for run, s, observed in data:
            t, x, _ = simulate_hold(run.load, run.p, s.before, s.after, s.x0, 0, WINDOW, params)
            errors.append(np.interp(FIT_TIMES, t, x) - observed)
        return np.concatenate(errors)

    initial = Parameters(5000, 20, 1, 0.15, 0.4)
    result = least_squares(residuals, np.log(astuple(initial)), diff_step=5e-5, ftol=1e-9)
    if not result.success:
        raise RuntimeError(result.message)
    return Parameters(*map(float, np.exp(result.x)))


def report(runs, params):
    old = load_params()
    old_args = [old[key] for key in ("delay_s", "k", "kd", "U", "c", "f")]
    print("dataset P amp | full RMSE old/v2 | first 0.6 s old/v2 | stops real/v2 (step, back)")
    totals = []
    for run in runs:
        old_errors, errors, masks, stops = [], [], [], []
        for s in run.segments:
            t, x, _ = simulate_hold(run.load, run.p, s.before, s.after, s.x0, 0, WINDOW, params)
            predicted = np.interp(s.t, t, x)
            baseline = simulate_segment(dict(t=s.t, x0=s.x0, goal_before=s.before,
                                             goal_after=s.after), run.p, *old_args)
            old_errors.append(baseline - s.q)
            errors.append(predicted - s.q)
            masks.append(s.t <= MOTION_WINDOW)
            stops.extend([stop_error(s.t, pos, s.after) for pos in (s.q, predicted)])
        row = [rmse(old_errors), rmse(errors)]
        row += [rmse([e[m] for e, m in zip(errs, masks)]) for errs in (old_errors, errors)]
        totals.append(row)
        print(f"{run.path.parent.name:15} {run.p:2} {run.amplitude:3}",
              " ".join(f"{v:7.2f}" for v in row + stops))
    print("Mean of run RMSEs", np.mean(totals, axis=0).round(3))


if __name__ == "__main__":
    runs = development_runs()
    params = fit(runs) if REFIT else FITTED
    print(params)
    report(runs, params)
