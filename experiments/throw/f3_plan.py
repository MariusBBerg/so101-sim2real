"""Throw F3: throw A from the frozen forecast, and the safety screen shared by the real script
and the tests.

Screen = for every motion of the session: calibrated ranges (motors 1-5, gripper below the strip
stop), the usual table clearance of the gripper (sim/clearance.py, >= 5 cm), and the flour
tray: any arm part above the tray's footprint must be >= MIN_CLEARANCE_M above its rim.
The tray check uses all arm meshes and the measured gripper mapping (sim/throw_model.py).
Both checks use the stage-3 CALIBRATED mapping for motors 1-5 (since 2026-11-19, after F3b;
F3 and F3b were screened with the original one, which was up to ~10 deg off; margins were >= 15 cm).
"""

import functools
import hashlib
import json
import math

import mujoco
import numpy as np

import config
from sim.arm import MODEL_PATH, load_limits
from sim.clearance import clearance_for
from sim.throw_model import counts_to_angles

LIMIT_MARGIN = 50     # counts from the calibrated range ends (as so101/session.py)
PATH_SPACING = 10     # counts between screened points (largest joint)
OVERSHOOT = config.THROW_F1_OVERSHOOT_MARGIN  # counts past the throw's goal, screened too


def forecast_dir(name=None):
    """data/<name>, default config.THROW_F3_ACTIVE: holds forecast.json and real/."""
    return config.DATA_DIR / (name or config.THROW_F3_ACTIVE)


def load_forecast(name=None):
    """A frozen forecast (default: the active one). Refuses a file whose sha256 is not the
    pre-registered one."""
    name = name or config.THROW_F3_ACTIVE
    path = forecast_dir(name) / "forecast.json"
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != config.THROW_F3_FORECASTS[name]:
        raise SystemExit(f"{path} has sha256 {sha}, not the pre-registered one.")
    forecast = json.loads(raw)
    forecast["name"] = name
    throw = forecast["throw"]
    forecast["start"] = {int(k): v for k, v in throw["start"].items()}
    forecast["goal"] = {**forecast["start"], **{int(k): v for k, v in throw["goal"].items()}}
    return forecast


def forecast_from_edge(forecast):
    """Forecast landing (x, y) in cm in the ruler frame (x from the base's front edge).
    F3c on: the forecast stores ruler_landing_m (see to_ruler). F3/F3b: sim world x = ruler line."""
    x, y = forecast["forecast"].get("ruler_landing_m", forecast["forecast"]["landing_m"])
    return (x - config.THROW_F3_EDGE_X) * 100, y * 100


@functools.cache
def ruler_heading():
    """(pan axis xy, heading rad): the sim's world heading of the arm at pan =
    THROW_STRAIGHT_PAN_COUNT (calibrated mapping), relative to its heading at pan angle 0."""
    model, data, _ = _arm_points()
    pan_body = model.jnt_bodyid[0]
    headings = []
    for angle in (0.0, counts_to_angles({1: config.THROW_STRAIGHT_PAN_COUNT, 2: 2048, 3: 2048,
                                          4: 2048, 5: 2048, 6: 2048}, calibrated=True)[0]):
        data.qpos[:] = 0
        data.qpos[0] = angle
        mujoco.mj_kinematics(model, data)
        tip = data.xpos[model.body("gripper").id][:2] - data.xpos[pan_body][:2]
        headings.append(math.atan2(tip[1], tip[0]))
    axis = data.xpos[pan_body][:2].copy()
    return axis, headings[1] - headings[0]


def to_ruler(xy):
    """Sim world xy (m, any shape (..., 2)) -> ruler frame: rotated about the pan axis so that
    the arm at THROW_STRAIGHT_PAN_COUNT points along +x (the ruler's centre line)."""
    axis, heading = ruler_heading()
    c, s = math.cos(-heading), math.sin(-heading)
    p = np.asarray(xy, float) - axis
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], axis=-1) + axis


@functools.cache
def _arm_points():
    """Model, data, and the mesh vertices of every body above the base (they can move)."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    base = model.body("base").id
    points = {}
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        if body > base and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            points[g] = model.mesh_vert[start:start + count].copy()
    return model, data, points


def _set_pose(pose):
    """Model and data at pose ({motor 1..6: counts}, calibrated mapping), kinematics done."""
    model, data, points = _arm_points()
    angles = np.clip(counts_to_angles(pose, calibrated=True), model.jnt_range[:6, 0], model.jnt_range[:6, 1])
    data.qpos[:6] = angles
    mujoco.mj_kinematics(model, data)
    return model, data, points


def table_clearance(pose):
    """Lowest point (m) of the gripper's geometry (sim/clearance.py rule), calibrated mapping."""
    model, data, _ = _set_pose(pose)
    return clearance_for(model).lowest(data)


def tray_clearance(pose):
    """Lowest point (m, above the table) of any arm part above the tray's footprint, or inf.
    pose: {motor 1..6: counts}."""
    model, data, points = _set_pose(pose)
    x0, x1 = config.THROW_F3_TRAY_X
    lowest = math.inf
    for g, p in points.items():
        world = p @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        world[:, :2] = to_ruler(world[:, :2])  # the tray is aligned with the ruler
        over = ((world[:, 0] > x0) & (world[:, 0] < x1)
                & (np.abs(world[:, 1]) < config.THROW_F3_TRAY_HALF_WIDTH))
        if over.any():
            lowest = min(lowest, world[over, 2].min())
    return lowest


def screen_path(a, b, label):
    """Straight path a -> b ({motor 1..6: counts}), every PATH_SPACING counts.
    Returns (lowest gripper point over the table m, lowest arm point over the tray m, problems)."""
    limits = load_limits()
    motors = range(1, 7)
    a_arr = np.array([a[m] for m in motors], float)
    b_arr = np.array([b[m] for m in motors], float)
    n = max(2, math.ceil(np.max(np.abs(b_arr - a_arr)) / PATH_SPACING) + 1)
    problems, table, tray = [], math.inf, math.inf
    for f in np.linspace(0, 1, n):
        point = dict(zip(motors, np.round((1 - f) * a_arr + f * b_arr).astype(int).tolist()))
        for motor in range(1, 6):
            lo, hi = limits[motor]
            if not lo + LIMIT_MARGIN <= point[motor] <= hi - LIMIT_MARGIN:
                problems.append(f"{label}: motor {motor} = {point[motor]} outside calibrated range")
        if point[6] > config.THROW_GRIPPER_MAX_GOAL:
            problems.append(f"{label}: gripper = {point[6]} past the strip stop")
        table = min(table, table_clearance(point))
        tray = min(tray, tray_clearance(point))
    if table < config.MIN_CLEARANCE_M:
        problems.append(f"{label}: gripper comes to {table * 100:.1f} cm of the table "
                        f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm)")
    need = config.THROW_F3_TRAY_RIM_M + config.MIN_CLEARANCE_M
    if tray < need:
        problems.append(f"{label}: arm comes to {tray * 100:.1f} cm above the table over the tray "
                        f"(minimum {need * 100:.0f} cm: rim + clearance)")
    return table, tray, sorted(set(problems))


def session_poses(held, forecast):
    """The session's waypoints, all {motor 1..6: counts}:
    held -> arm (1-4) to throw A's start -> roll to throw A's -> gripper to grip-open (= ready)."""
    seq = forecast["sequence"]
    start = forecast["start"]
    at_start = {**held, **{m: start[m] for m in (1, 2, 3, 4)}}
    rolled = {**at_start, 5: start[5]}
    ready = {**rolled, 6: seq["grip_open_count"]}
    return at_start, rolled, ready


def screen_session(held, forecast):
    """Every motion of the session. The return trip retraces the same paths, so they are
    screened once. Returns (lowest table m, lowest tray m, problems)."""
    seq = forecast["sequence"]
    at_start, rolled, ready = session_poses(held, forecast)
    goal = forecast["goal"]
    start = forecast["start"]
    past_goal = {m: goal[m] + int(np.sign(goal[m] - start[m])) * OVERSHOOT if m in (2, 3, 4) else goal[m]
                 for m in (1, 2, 3, 4)}
    checks = [(held, at_start, "ramp held -> throw A arm pose"),
              (at_start, rolled, "wrist roll to throw A"),
              (rolled, ready, "gripper to grip-open")]
    for gripper in (seq["squeeze_count"], seq["open_goal_count"]):
        a = {**ready, 6: gripper}
        b = {**a, **past_goal}
        checks.append((a, b, f"throw (gripper {gripper}), {OVERSHOOT} counts past the goal"))
    checks.append(({**ready, 6: seq["squeeze_count"]}, {**ready, 6: seq["open_goal_count"]},
                   "gripper at the start pose, squeeze .. open"))
    table, tray, problems = math.inf, math.inf, []
    for a, b, label in checks:
        t, r, found = screen_path(a, b, label)
        table, tray, problems = min(table, t), min(tray, r), problems + found
    return table, tray, problems
