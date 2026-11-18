"""Fit six offsets and check encoder signs using the preassigned fit observations."""

import itertools
import json

import mujoco
import numpy as np
from scipy.optimize import least_squares

from experiments.kinematic_protocol import OBSERVATIONS, PROTOCOL, SESSION
from sim.fitted_servo import MODEL_PATH
from sim.kinematic_mapping import JOINTS, MAPPING_FILE, RAD_PER_COUNT, calibrated_angles, center_counts

# Most distal point on each visual mesh, centred across the rounded nose (body-local mm).
FIXED = ("gripper", (-8.8, -0.218, -104.425))
MOVING = ("moving_jaw_so101_v1", (-10.2, -82.0, 18.9))
BOUNDS_DEG = np.array([65, 65, 65, 65, 65, 140])


class Landmarks:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.points = [(self.model.body(body).id, np.asarray(mm) / 1000)
                       for body, mm in (FIXED, MOVING)]

    def evaluate(self, q, jaw, jacobian=False):
        m, d = self.model, self.data
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        if jacobian:
            mujoco.mj_comPos(m, d)
        positions, derivatives = [], []
        for body, local in self.points[:2 if jaw else 1]:
            pos = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
            positions.append(pos * 1000)
            if jacobian:
                jac = np.empty((3, m.nv))
                mujoco.mj_jac(m, d, jac, None, pos, body)
                derivatives.append(jac * 1000)
        def observable(items):
            return items[1] - items[0] if jaw else items[0]
        return observable(positions), observable(derivatives) if jacobian else None


def fit(session, geometry):
    if session["protocol"] != PROTOCOL:
        raise ValueError("Unknown measurement protocol")
    height = session["height_mm"]
    counts = session["counts"]
    center = np.asarray(session["center_counts"])
    train = [o for o in OBSERVATIONS if o.split == "fit"]
    # Over the MJCF jaw range the tip separation increases with opening for the
    # 25–60 mm references. Use the two prescribed apertures for a direct sign check.
    jaw_delta = (counts["J2"][5] - counts["J1"][5] + 2048) % 4096 - 2048
    if abs(jaw_delta) < 10:
        raise ValueError("J1 and J2 show no resolved change of jaw aperture")
    relative = (np.array([counts[o.name] for o in train]) - center) * RAD_PER_COUNT
    targets = [o.target(height) for o in train]
    bounds = np.radians(BOUNDS_DEG)
    candidates = []
    for first_five in itertools.product((1, -1), repeat=5):
        sign = np.array((*first_five, int(np.sign(jaw_delta))))
        raw = relative * sign

        def evaluate(offset, deriv=False):
            values = []
            for q, o, target in zip(raw + offset, train, targets):
                pos, jac = geometry.evaluate(q, o.is_jaw, deriv)
                values.append(jac if deriv else pos - target)
            return np.vstack(values) if deriv else np.concatenate(values)

        # Seed the large jaw offset with the 25 mm ruler pose (~4 degrees).
        initial = np.zeros(6)
        initial[5] = np.clip(np.radians(4) - raw[[o.name for o in train].index("J1"), 5], -bounds[5], bounds[5])
        result = least_squares(evaluate, initial, jac=lambda x: evaluate(x, True),
                               bounds=(-bounds, bounds), max_nfev=100)
        score = np.sqrt(np.sum(result.fun**2) / len(train))
        candidates.append((score, sign, result))
    candidates.sort(key=lambda row: row[0])
    score, sign, solution = candidates[0]
    mapping = dict(center_counts=center.tolist(), sign=sign.tolist(),
                   offset_deg=np.degrees(solution.x).tolist(), joint_order=list(JOINTS))
    singular = np.linalg.svd(solution.jac, compute_uv=False)
    errors = {}
    for o in OBSERVATIONS:
        q = calibrated_angles(counts[o.name], mapping)
        p, _ = geometry.evaluate(q, o.is_jaw)
        errors[o.name] = float(np.linalg.norm(p - o.target(height)))
    mapping.update(fit_rms_mm=score, next_sign_rms_mm=candidates[1][0],
                   jacobian_singular_mm_per_rad=singular.tolist(), errors_mm=errors)
    for kind, jaw in (("touch", False), ("vector", True)):
        check = [errors[o.name] for o in OBSERVATIONS if o.split == "check" and o.is_jaw == jaw]
        mapping["check_" + kind + "_rms_mm"] = float(np.sqrt(np.mean(np.square(check))))
    mapping["quality_ok"] = bool(singular[-1] > 10 and candidates[1][0] - score > 2
                                 and not solution.active_mask.any()
                                 and mapping["check_touch_rms_mm"] <= 5
                                 and mapping["check_vector_rms_mm"] <= 6)
    return mapping


def main():
    session = json.loads(SESSION.read_text())
    mapping = fit(session, Landmarks())
    print(json.dumps(mapping, indent=2))
    if not mapping["quality_ok"]:
        raise SystemExit("Quality checks failed. Review the marks, directions, and base registration.")
    with MAPPING_FILE.open("x") as f:
        json.dump(mapping, f, indent=2)
    print("Wrote opt-in mapping", MAPPING_FILE)


if __name__ == "__main__":
    main()
