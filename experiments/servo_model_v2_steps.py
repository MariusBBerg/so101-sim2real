"""Offline reading and scoring conventions shared by model development and prediction."""

from dataclasses import dataclass
import json

import numpy as np

WINDOW = 1.2
EDGES = ("step", "back")


@dataclass(frozen=True)
class Segment:
    t: np.ndarray             # s from the first sample with the new commanded goal
    q: np.ndarray             # absolute encoder counts
    x0: float                 # observed pre-edge position, retrospective fits only
    before: float
    after: float


def read_run(path):
    """Read both complete goal changes, including exp1's older metadata schema."""
    log = json.loads(path.read_text())
    t, q, goal = [np.asarray(log[key], dtype=float) for key in ("t", "position", "goal")]
    if (t.ndim != 1 or not len(t) or q.shape != t.shape or goal.shape != t.shape
            or not all(np.isfinite(a).all() for a in (t, q, goal)) or np.any(np.diff(t) <= 0)):
        raise ValueError(f"{path}: invalid time, position or goal series")
    changes = np.flatnonzero(np.diff(goal)) + 1
    if len(changes) != 2 or goal[changes[1]] != goal[0]:
        raise ValueError(f"{path}: expected a step and a return to the initial commanded goal")
    segments = []
    for i, end in zip(changes, (changes[1], len(t))):
        t0 = t[i]
        before = (t >= t0 - 0.05) & (t < t0)
        if not np.any(before) or t[end - 1] < t0 + WINDOW:
            raise ValueError(f"{path}: missing pre-step position or incomplete {WINDOW} s window")
        window = (t >= t0) & (t <= t0 + WINDOW)
        # Subtraction can put a sample at the inclusive endpoint one ULP above 1.2.
        elapsed = np.minimum(t[window] - t0, WINDOW)
        segments.append(Segment(elapsed, q[window], np.median(q[before]),
                                goal[i - 1], goal[i]))
    return log["meta"], segments


def rmse(residuals):
    return float(np.sqrt(np.mean(np.concatenate(residuals) ** 2)))


def stop_error(t, position, goal):
    """Signed settled position minus commanded goal in the [1.0, 1.2] s tail."""
    tail = (t >= 1.0) & (t <= WINDOW)
    if not np.any(tail):
        raise ValueError("No observations in the stop window")
    return float(np.median(position[tail]) - goal)
