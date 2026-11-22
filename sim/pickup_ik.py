"""Step 5b teacher, approach part (plans/step5_pickup.md): the claw pre-grasp for a ball position, by lookup.

The claw start pool (sim/pickup_env_mjx.start_pools()["scoop"]: screened pre-grasp poses at the straight pan, each with
the ball place it was built for) is an exact table: for a ball seen at distance r from the pan axis and angle theta,
take the pool pose whose ball lies at the closest distance (and least sideways), then turn the pan so that its ball
direction becomes theta. Every pose returned is a screened pool pose turned about the pan axis (the screen's result
does not depend on the pan on a flat table). No free-form IK solve. Used by the 5b teacher (IK approach -> RL grasp)
and as the DAgger expert's approach in 5c.

Approach path (teacher_eval, 2026-11-21): a straight joint-space move from the high start pose to the pre-grasp dips
the jaws / cup 3-7 mm into the table near its end, which the screen refuses (1 / 40 paths passed); via a HOVER pose
(the pre-grasp with the cup raised HOVER_RISE_M straight up, x / y / tilt held, by small Jacobian steps) 40 / 40 pass.

Assumptions: the ball's seen position (camera, with its bias) is what the lookup uses; the hidden lift sag is not
compensated (the real arm sits lower at reach, 5a.1).
"""

import functools
import math

import jax.numpy as jnp
import mujoco
import numpy as np

import config
from sim.throw_cup import CUP_BODY, CUP_VISUAL
from sim.throw_frame import ruler_heading
from sim.throw_model import counts_to_angles

HOVER_RISE_M = 0.08                      # 3 cm: path dips; 5 cm: 11 / 32 balls nudged; 8 cm: 2 / 32 (nominal)
HOVER_STEP_M = 0.005


@functools.cache
def pregrasp_table():
    """Host-built table over the claw pool: {"poses": (n, 6) counts, "ball_r": (n,) m from the pan axis,
    "ball_heading": (n,) rad (world, about the pan axis), "side": (n,) m (the ball's sideways offset in the pool),
    "rad_per_count": pan heading change per pan count (sign included, measured)}."""
    from sim.pickup_env_mjx import _quat_rot, start_pools
    from sim.pickup_safety import _screen, count_ranges, screen_pose
    model, data, *_ = _screen()
    poses, offsets = start_pools()["scoop"]
    cup = model.body(CUP_BODY).id
    g = model.geom(CUP_VISUAL).id
    mesh = model.geom_dataid[g]
    verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    opening_m = float((verts @ _quat_rot(model.geom_quat[g]).T + model.geom_pos[g])[:, 2].max())
    axis = np.asarray(ruler_heading()[0], float)
    ranges = count_ranges()
    lo3 = np.array([ranges[m][0] for m in (2, 3, 4)], float)
    hi3 = np.array([ranges[m][1] for m in (2, 3, 4)], float)

    def opening_xy(pose):
        data.qpos[:6] = counts_to_angles({m + 1: float(c) for m, c in enumerate(pose)}, calibrated=True)
        mujoco.mj_kinematics(model, data)
        return (data.xpos[cup] + data.xmat[cup].reshape(3, 3) @ np.array([0, 0, opening_m]))[:2]

    def features(pose):
        data.qpos[:6] = counts_to_angles({m + 1: float(c) for m, c in enumerate(pose)}, calibrated=True)
        mujoco.mj_kinematics(model, data)
        r = data.xmat[cup].reshape(3, 3)
        return np.r_[data.xpos[cup], math.degrees(math.acos(np.clip(r[2, 2], -1, 1)))]

    def hover(pose):
        """The pose with the cup raised HOVER_RISE_M straight up (x, y and tilt held), motors 2-4.
        Damped least squares + per-step joint-limit clamping and pickup-screen check prevent singularity
        blow-ups and unsafe clipped hovers near full reach."""
        p = np.array(pose, float)
        p[5] = 3200.0
        w = np.array([1.0, 1.0, 1.5, 0.002])
        rhs = np.array([0.0, 0.0, HOVER_STEP_M, 0.0]) * w
        for _ in range(round(HOVER_RISE_M / HOVER_STEP_M)):
            f0, jac = features(p), np.zeros((4, 3))
            for j, motor in enumerate((1, 2, 3)):
                q = p.copy()
                q[motor] += 5
                jac[:, j] = (features(q) - f0) / 5
            jw = jac * w[:, None]
            dp = np.clip(np.linalg.solve(jw.T @ jw + 1e-9 * np.eye(3), jw.T @ rhs), -80.0, 80.0)
            cand = p.copy()
            cand[1:4] = np.clip(p[1:4] + dp, lo3, hi3)
            if screen_pose({m + 1: int(round(c)) for m, c in enumerate(cand)}, "pickup")[0]:
                break
            p = cand
        return np.round(p)

    ball_r, ball_heading, hovers = [], [], []
    for pose, offset in zip(poses, offsets):
        hovers.append(hover(pose))
        opening = opening_xy(pose) - axis
        h = math.atan2(opening[1], opening[0])
        c, s = math.cos(h), math.sin(h)
        ball = opening + np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
        ball_r.append(np.linalg.norm(ball))
        ball_heading.append(math.atan2(ball[1], ball[0]))
    # Pan direction, measured: the opening's heading change for +100 pan counts.
    p = np.array(poses[0], float)
    a = opening_xy(p) - axis
    b = opening_xy(p + np.array([100, 0, 0, 0, 0, 0])) - axis
    rad_per_count = (math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])) / 100
    return {"poses": np.asarray(poses, float), "hovers": np.asarray(hovers, float), "ball_r": np.array(ball_r), "ball_heading": np.array(ball_heading),
            "side": np.asarray(offsets)[:, 1], "rad_per_count": rad_per_count, "axis": axis}


def lookup(table, ball_xy):
    """numpy version of PregraspLookup for one ball (world xy, m): (pre-grasp counts (6,), hover counts (6,)).
    Moved from experiments/pickup/teacher_cpu.py (2026-11-22), unchanged."""
    t = table
    rel = ball_xy - t["axis"]
    r, theta = np.linalg.norm(rel), math.atan2(rel[1], rel[0])
    i = int(np.argmin(np.abs(t["ball_r"] - r) + 0.5 * np.abs(t["side"])))
    turn = math.atan2(math.sin(theta - t["ball_heading"][i]), math.cos(theta - t["ball_heading"][i]))
    pan = round(turn / t["rad_per_count"])
    return t["poses"][i] + np.r_[pan, 0, 0, 0, 0, 0], t["hovers"][i] + np.r_[pan, 0, 0, 0, 0, 0]


class PregraspLookup:
    """JAX version of the lookup (vmap-able): lookup(ball_world_xy) -> (pre-grasp (6,), hover (6,), distance error m)."""

    def __init__(self):
        t = pregrasp_table()
        self.poses = jnp.asarray(t["poses"], jnp.float32)
        self.hovers = jnp.asarray(t["hovers"], jnp.float32)
        self.ball_r = jnp.asarray(t["ball_r"])
        self.ball_heading = jnp.asarray(t["ball_heading"])
        self.side = jnp.asarray(t["side"])
        self.rad_per_count = float(t["rad_per_count"])
        self.axis = jnp.asarray(t["axis"])

    def __call__(self, ball_xy):
        rel = ball_xy - self.axis
        r, theta = jnp.linalg.norm(rel), jnp.arctan2(rel[1], rel[0])
        i = jnp.argmin(jnp.abs(self.ball_r - r) + 0.5 * jnp.abs(self.side))   # closest distance, least sideways
        turn = jnp.arctan2(jnp.sin(theta - self.ball_heading[i]), jnp.cos(theta - self.ball_heading[i]))
        pan = jnp.round(turn / self.rad_per_count)
        return self.poses[i].at[0].add(pan), self.hovers[i].at[0].add(pan), jnp.abs(self.ball_r[i] - r)
