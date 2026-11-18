"""Generate independent noisy poses and run the same estimator as the real session."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from experiments.fit_kinematic_calibration import Landmarks, center_counts, fit
from experiments.log_kinematic_calibration import SAMPLES, capture
from experiments.kinematic_protocol import OBSERVATIONS, PROTOCOL
from sim.kinematic_mapping import RAD_PER_COUNT, calibrated_angles

TRIALS = 24
TRUE_OFFSET = np.array([3, -5, 7, 10, -14, 58])
TRUE_SIGN = np.array([1, -1, 1, -1, -1, 1])


class RecordedBurst:
    """In-memory device with only the two read registers the operator logger uses."""

    def __init__(self, samples):
        self.samples = samples
        self.index = 0

    def read(self, motor, address, size):
        if (address, size) == (40, 1):
            return bytes(1)
        if (address, size) != (56, 2) or motor != self.index % 6 + 1:
            raise AssertionError("Unexpected request to simulated reader")
        count = self.samples[self.index // 6, motor - 1]
        self.index += 1
        return int(count).to_bytes(2, "little")


def solve_pose(g, o, target, pitch_error=0., roll_error=0.):
    low, high = g.model.jnt_range.T
    low, high = low + np.radians(4), high - np.radians(4)
    if o.is_jaw:
        nominal = np.radians([0, -60, 40, 35, 0, 20])
        def residual(q):
            point, _ = g.evaluate(q, True)
            return np.r_[point - target, 0.02 * (q - nominal), max(0., 0.09 - g.data.site("gripperframe").xpos[2]) * 10]
        # Distinct roll branches for the different ruler directions.
        seeds = [nominal + np.radians([0, 0, 0, 0, roll, 0]) for roll in (0, 100, -100)]
        fits = [least_squares(residual, q, bounds=(low, high)) for q in seeds]
        return min(fits, key=lambda f: np.linalg.norm(f.fun)).x

    shallow = o.name.endswith("1")
    roll = np.radians((-45 if shallow else 50) + roll_error)
    elevation = np.radians((-48 if shallow else -70) + pitch_error)
    def pose(arm):
        return np.r_[arm, roll, 0.55]
    def residual(arm):
        point, _ = g.evaluate(pose(arm), False)
        shaft_z = -g.data.xaxis[4, 2]
        return np.r_[point - target, 2 * (shaft_z - np.sin(elevation))]
    initial = np.radians([0, -55, 65, 35])
    result = least_squares(residual, initial, bounds=(low[:4], high[:4]))
    return pose(result.x)


def main():
    rng = np.random.default_rng(1106)
    g = Landmarks()
    center = center_counts()
    sessions = []
    # Placement errors are shared across marks. A separate error per physical
    # mark is shared by its two postures. Jaw landmark mismatch is body-fixed.
    for i in range(TRIALS):
        yaw = Rotation.from_rotvec([0, 0, np.radians(rng.normal(0, 0.5))])
        origin = np.array([64.635, 0, 0])
        translation = rng.normal(0, [0.8, 0.8, 0.8])
        marks = {letter: rng.normal(0, [0.6, 0.6, 0.3]) for letter in "ABCDEF"}
        actual = Landmarks()
        actual.points = [(body, xyz + rng.normal(0, 0.0004, 3)) for body, xyz in actual.points]
        sign = TRUE_SIGN.copy() if i % 2 == 0 else -TRUE_SIGN
        height = rng.uniform(40, 60)
        session = dict(protocol=PROTOCOL, height_mm=height, center_counts=center.tolist(), counts={})
        worst_ik = 0.
        for o in OBSERVATIONS:
            target = o.target(height)
            if o.is_jaw:
                target = Rotation.from_rotvec(rng.normal(0, np.radians(1.5), 3)).apply(target)
                target *= (1 + rng.normal(0, 0.8) / np.linalg.norm(target))
            else:
                target = (origin + yaw.apply(target-origin) + translation
                          + marks[o.name[0]] + rng.normal(0, 1.0, 3))
            q = solve_pose(actual, o, target, rng.normal(0, 3), rng.normal(0, 6))
            reached, _ = actual.evaluate(q, o.is_jaw)
            worst_ik = max(worst_ik, np.linalg.norm(reached - target))
            raw = center + sign * (q - np.radians(TRUE_OFFSET)) / RAD_PER_COUNT
            raw += rng.normal(0, 1, 6)  # shared setting error across the short burst
            burst = np.rint(raw + rng.normal(0, 0.45, (SAMPLES, 6))).astype(int) % 4096
            median, _ = capture(RecordedBurst(burst), wait=lambda _: None)
            if median is None:
                raise RuntimeError("Synthetic static burst failed stability check")
            session["counts"][o.name] = median
        if worst_ik > 0.25:
            raise RuntimeError(f"Unreachable synthetic target ({worst_ik:.2f} mm)")
        m = fit(session, g)
        # Independent Exp 9 site poses, comparing actual site to mapped FK.
        distances = []
        for _ in range(32):
            q = np.radians(rng.uniform([-40,-80,20,20,-60,0], [40,-20,88,85,60,70]))
            c = np.rint(center + sign * (q - np.radians(TRUE_OFFSET)) / RAD_PER_COUNT) % 4096
            g.evaluate(q, False)
            target = g.data.site("gripperframe").xpos.copy()
            g.evaluate(calibrated_angles(c, m), False)
            distances.append(1000*np.linalg.norm(target - g.data.site("gripperframe").xpos))
        sessions.append((m, sign, np.sqrt(np.mean(np.square(distances)))))
    errors = np.array([np.array(m["offset_deg"]) - TRUE_OFFSET for m, _, _ in sessions])
    print("trials", TRIALS, "correct six signs", sum(np.array_equal(m["sign"], s) for m,s,_ in sessions),
          "passed quality", sum(m["quality_ok"] for m,_,_ in sessions))
    print("offset RMS deg", np.round(np.sqrt(np.mean(errors**2,axis=0)),3))
    print("offset abs 95th deg", np.round(np.percentile(abs(errors),95,axis=0),3))
    for key in ("fit_rms_mm", "check_touch_rms_mm", "check_vector_rms_mm", "next_sign_rms_mm"):
        print(key, "median / p95", np.round(np.percentile([m[key] for m,_,_ in sessions],[50,95]),3))
    print("site RMS mm median / p95", np.round(np.percentile([v for _,_,v in sessions],[50,95]),3))
    print("fit Jacobian singular values first trial", np.round(sessions[0][0]["jacobian_singular_mm_per_rad"],2))


if __name__ == "__main__":
    main()
