"""Payload estimation from simulated SO-101 telemetry.

Assumes an airborne, held payload with a known approximate COM in the cup
frame. Goals represent the servo reference during a settled hold or slow
continuous sweep. Samples during acceleration, impacts and goal transients
are outside the quasi-static model.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.arm import COUNTS_TO_RAD, JOINT_NAMES
from sim.pickup_model import ball_rest_in_cup, pickup_spec
from sim.servo_model_v2 import FITTED
from sim.servo_v2 import ArmServos
from sim.throw_cup import CUP_BODY
from sim.throw_model import counts_to_angles

P_GAIN = 32
PITCH = np.array([1, 2, 3])
_MIN_SPEED = 0.025               # rad/s, discard reversals and stiction
_MAX_SPEED = 0.22                # rad/s, quasi-static approximation
_POSE_TOLERANCE = 0.012          # rad, max mismatch between counter-moving poses
_MIN_LEVER = 0.15                # N m/kg at one joint


@dataclass(frozen=True)
class HeftEstimate:
    """Positive mass estimate with a model-based uncertainty and joint-observation count."""
    mass_kg: float
    uncertainty_kg: float
    snr: float
    identifiable: bool
    method: str
    samples: int

    @property
    def mass_g(self):
        return self.mass_kg * 1000


def _telemetry_array(value, name):
    value = np.asarray(value, dtype=float)
    if value.ndim == 1:
        value = value[None, :]
    if value.ndim != 2 or value.shape[1] != len(JOINT_NAMES) or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values for all six joints")
    return value


def _angles(counts):
    return counts_to_angles(dict(enumerate(counts, 1)), calibrated=True)


class HeftEstimator:
    """Fit the actuator residual to the payload's gravity torque per kilogram.

    Encoders and goals are raw counts; qvel is in calibrated rad/s. Optional
    load is the sign-decoded STS3215 register reading, in register units. A
    caller-supplied signed Nm/unit calibration enables load as an alternative
    torque observation. There is no built-in conversion from load to torque.
    """

    def __init__(self, *, p_gain=P_GAIN, params=FITTED, payload_cup_m=None, friction_scale=1.0,
                 encoder_sigma_counts=0.75, torque_floor_nm=0.005, friction_asymmetry=0.03,
                 load_nm_per_unit=None, load_sigma_units=0.5):
        self.model = pickup_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.cup = self.model.body(CUP_BODY).id
        self.payload_cup_m = np.asarray(ball_rest_in_cup() if payload_cup_m is None else payload_cup_m, dtype=float)
        if self.payload_cup_m.shape != (3,) or not np.isfinite(self.payload_cup_m).all():
            raise ValueError("payload_cup_m must be a finite point in the cup frame")
        self.stiffness = params.stiffness * np.broadcast_to(p_gain, (6,)) / 16
        self.params = params
        self.noise_nm = self.stiffness[PITCH] * COUNTS_TO_RAD * encoder_sigma_counts
        self.torque_floor_nm = float(torque_floor_nm)
        self.friction_asymmetry = float(friction_asymmetry)
        self.friction_scale = np.broadcast_to(friction_scale, (6,))[PITCH]
        self.load_nm_per_unit = None if load_nm_per_unit is None else np.broadcast_to(load_nm_per_unit, (6,))
        self.load_sigma_units = float(load_sigma_units)
        limits = np.r_[self.stiffness, self.friction_scale, encoder_sigma_counts,
                       self.torque_floor_nm, self.friction_asymmetry, self.load_sigma_units]
        if (not np.isfinite(limits).all() or np.any(self.stiffness <= 0)
                or np.any(self.friction_scale < 0) or encoder_sigma_counts < 0
                or self.torque_floor_nm <= 0 or not 0 <= self.friction_asymmetry <= 1
                or self.load_sigma_units < 0):
            raise ValueError("Expected positive gain and torque floor, and nonnegative noise and friction")
        if self.load_nm_per_unit is not None:
            if not np.isfinite(self.load_nm_per_unit).all() or (self.load_nm_per_unit[PITCH] == 0).any():
                raise ValueError("Expected finite, nonzero Nm per register unit for each pitch joint")

    def _gravity(self, q):
        self.data.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        bias = np.empty(self.model.nv)
        mujoco.mj_rne(self.model, self.data, 0, bias)
        point = self.data.xpos[self.cup] + self.data.xmat[self.cup].reshape(3, 3) @ self.payload_cup_m
        jac = np.empty((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jac, None, point, self.cup)
        return bias[PITCH], -jac[:, PITCH].T @ self.model.opt.gravity

    def estimate(self, enc, goal, qvel, load=None, *, present_load=None, paired=False):
        """Use near-stationary holds or matched slow forward/reverse samples."""
        if present_load is not None:
            if load is not None:
                raise ValueError("Pass either load or present_load")
            load = present_load
        enc = _telemetry_array(enc, "enc")
        goal = _telemetry_array(goal, "goal")
        qvel = _telemetry_array(qvel, "qvel")
        if enc.shape != goal.shape or enc.shape != qvel.shape:
            raise ValueError("enc, goal and qvel must have matching shapes")
        if load is not None:
            load = _telemetry_array(load, "load")
            if load.shape != enc.shape:
                raise ValueError("load must match the shape of enc")
        method = "paired_wiggle" if paired else "static_hold"
        if not len(enc):
            return HeftEstimate(np.nan, np.inf, 0.0, False, method, 0)

        q = np.stack([_angles(row) for row in enc])
        ref = np.stack([_angles(row) for row in goal])
        delta = (ref - q + np.pi) % (2 * np.pi) - np.pi
        torque = self.stiffness * delta - self.params.damping * qvel
        noise = self.noise_nm
        if load is not None and self.load_nm_per_unit is not None:
            torque = load * self.load_nm_per_unit
            noise = self.load_sigma_units * np.abs(self.load_nm_per_unit[PITCH])
        gravity, lever = map(np.stack, zip(*(self._gravity(row) for row in q)))
        residual = torque[:, PITCH] - gravity
        dry = self.friction_scale * (self.params.friction + self.params.load_friction * np.abs(gravity))

        if paired:
            residual, lever, systematic = _pair_opposite_sweeps(
                q, qvel, residual, lever, dry, self.friction_asymmetry
            )
            noise = noise / np.sqrt(2)
        else:
            stationary = np.max(np.abs(qvel[:, :5]), axis=1) <= _MIN_SPEED
            residual, lever = residual[stationary], lever[stationary]
            # A static gearbox can supply a range of balancing torques. Use
            # the worst plausible augmented bias when computing its bound.
            systematic = (dry[stationary] + noise
                          + self.friction_scale * self.params.load_friction * 0.06 * np.abs(lever))

        valid = np.abs(lever) >= _MIN_LEVER
        count = int(valid.sum())
        if not count:
            return HeftEstimate(np.nan, np.inf, 0.0, False, method, 0)
        x, y = lever[valid], residual[valid]
        sigma = np.broadcast_to(np.hypot(noise, self.torque_floor_nm), lever.shape)[valid]
        denominator = np.sum((x / sigma) ** 2)
        raw_mass = np.sum(x * y / sigma**2) / denominator
        # Keep the systematic bound separate from white telemetry noise.
        # A single hold can retain the same encoder quantization error.
        correlated = np.sum(np.abs(x) * (systematic[valid] + self.torque_floor_nm) / sigma**2) / denominator
        scatter = np.sqrt(np.mean(((y - raw_mass * x) / sigma) ** 2))
        uncertainty_kg = float(correlated + max(1.0, scatter) / np.sqrt(denominator))
        mass = float(max(0.0, raw_mass))
        snr = mass / uncertainty_kg
        return HeftEstimate(mass, uncertainty_kg, snr, snr >= 2 and (not paired or count >= 6), method, count)


def _pair_opposite_sweeps(q, velocity, residual, lever, dry, friction_asymmetry):
    """Pair each moving joint's forward/reverse observations at the same arm pose."""
    ys, xs, bounds = [], [], []
    for col, joint in enumerate(PITCH):
        v = velocity[:, joint]
        slow = np.max(np.abs(velocity[:, :5]), axis=1) <= _MAX_SPEED
        forward = np.flatnonzero(slow & (v >= _MIN_SPEED))
        remaining = np.flatnonzero(slow & (v <= -_MIN_SPEED))
        for i in forward:
            if not remaining.size:
                break
            gap = np.max(np.abs(q[remaining] - q[i]), axis=1)
            j = np.argmin(gap)
            if gap[j] > _POSE_TOLERANCE:
                continue
            match = remaining[j]
            remaining = np.delete(remaining, j)
            y = np.zeros(3)
            x = np.zeros(3)
            bound = np.zeros(3)
            y[col] = (residual[i, col] + residual[match, col]) / 2
            x[col] = (lever[i, col] + lever[match, col]) / 2
            difference = abs(dry[i, col] - dry[match, col]) / 2
            bound[col] = difference + friction_asymmetry * (dry[i, col] + dry[match, col]) / 2
            ys.append(y)
            xs.append(x)
            bounds.append(bound)
    return tuple(np.asarray(values).reshape(-1, 3) for values in (ys, xs, bounds))


def _native_model(payload_cup_m):
    spec = pickup_spec()
    body = spec.body(CUP_BODY).add_body(name="heft_payload", pos=payload_cup_m)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], mass=0.03,
                  contype=0, conaffinity=0)
    model = spec.compile()
    # This is a suspended-payload experiment. Remove table and jaw contacts.
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    return model


def _native_trajectory(model, base_counts, mass_kg, friction_scale):
    data = mujoco.MjData(model)
    body = model.body("heft_payload").id
    model.body_mass[body] = mass_kg
    model.body_inertia[body] = (2 / 5) * mass_kg * 0.02**2
    joints = [model.joint(name).id for name in JOINT_NAMES]
    servos = ArmServos(model, joints, P_GAIN)
    servos.friction_scale[:] = friction_scale
    origin_counts = np.full(6, 2048.0)
    origin_q = _angles(origin_counts)
    radians_per_count = _angles(origin_counts + 1) - origin_q
    base = _angles(base_counts)
    direction = np.array([0, 1, -0.85, 0.70, 0, 0])
    settle_s, leg_s, sample_ticks = 1.0, 1.8, 20
    settle = round(settle_s / servos.dt)
    leg = round(leg_s / servos.dt)
    amplitude = 0.11
    data.qpos[servos.qpos_indices] = base - amplitude * direction
    servos.reset(data.qpos[servos.qpos_indices])
    holds, sweeps = [], []
    for tick in range(settle + 2 * leg):
        phase = (tick - settle) / leg
        stroke = -1 + 2 * np.clip(phase, 0, 1) - 2 * np.clip(phase - 1, 0, 1)
        goal = base + amplitude * stroke * direction
        q = data.qpos[servos.qpos_indices]
        v = data.qvel[servos.dofs]
        if tick % sample_ticks == 0:
            observation = ((q - origin_q) / radians_per_count + origin_counts,
                           (goal - origin_q) / radians_per_count + origin_counts, v.copy())
            if settle * 0.8 <= tick < settle:
                holds.append(observation)
            if 0.22 <= phase <= 0.88 or 1.22 <= phase <= 1.88:
                sweeps.append(observation)
        servos.update_pose(model, data)
        data.ctrl[servos.actuators] = servos.torque(goal, q, v)
        mujoco.mj_step(model, data)
    return np.asarray(holds).transpose(1, 0, 2), np.asarray(sweeps).transpose(1, 0, 2)


def characterize_heft(*, seed=738, masses_g=None, poses_counts=None):
    """Run independent native MuJoCo sweeps with continuously sampled payloads.

    Includes 3, 15, 35 and 60 g plus interpolating draws by default. Uses three
    arm geometries, fitted load-dependent friction with independent per-motor
    scale variation, and encoder quantization plus 0.6 count Gaussian jitter.
    Exact COM and perfect unloaded geometry are supplied in every scenario.
    """
    rng = np.random.default_rng(seed)
    if masses_g is None:
        masses_g = np.r_[[3, 15, 35, 60], rng.uniform(3, 60, size=12)]
    masses_g = np.asarray(masses_g, dtype=float)
    if not np.isfinite(masses_g).all() or masses_g.ndim != 1 or not len(masses_g):
        raise ValueError("Expected a nonempty vector of finite masses in grams")
    if masses_g.min() <= 0 or masses_g.max() > 60:
        raise ValueError("Expected validation masses in (0, 60] g")
    poses = np.array([
        [2100, 1900, 2580, 1520, 2048, 3050],
        [2100, 2050, 2470, 1430, 2048, 3050],
        [2100, 2200, 2350, 1330, 2048, 3050],
    ]) if poses_counts is None else _telemetry_array(poses_counts, "poses_counts")
    if not len(poses):
        raise ValueError("Expected at least one pose")
    model = _native_model(ball_rest_in_cup())
    estimators = {
        (friction, noise): HeftEstimator(friction_scale=float(friction), encoder_sigma_counts=0.75 * noise)
        for friction in (False, True)
        for noise in (False, True)
    }
    rows = []
    for index, mass in enumerate(masses_g):
        pose = poses[index % len(poses)]
        draw = rng.uniform(0.85, 1.15, 6)
        for friction in (False, True):
            for paired, observation in zip((False, True), _native_trajectory(model, pose, mass / 1000, draw * friction)):
                enc, goal, velocity = observation
                noisy = np.rint(enc + rng.normal(0, 0.6, enc.shape))
                for noise, reading in ((False, enc), (True, noisy)):
                    result = estimators[friction, noise].estimate(reading, goal, velocity, paired=paired)
                    rows.append({"true_g": float(mass), "estimate": result, "friction": friction, "noise": noise})
    mae_g = {}
    for friction, noise in estimators:
        for method in ("static_hold", "paired_wiggle"):
            selected = [row for row in rows if (row["friction"], row["noise"], row["estimate"].method)
                        == (friction, noise, method)]
            error = np.array([abs(row["true_g"] - row["estimate"].mass_g) for row in selected])
            mae_g[method, friction, noise] = float(error.mean())
    return {"rows": rows, "mae_g": mae_g}
