"""Offline audit witnesses. Run .venv/bin/python -m experiments.throw.audit_env.

The count waypoints below are simulation fixtures, including known unsafe cases.
Every episode starts from the unmodified ThrowEnv reset and uses its action limits.
No policy files, bus, network, rendering, or output files are needed.
"""
import numpy as np

import config
from experiments.throw.check_cup import rim_clearance
from sim.throw_env import ARM, MAX_DELTA_COUNTS, ThrowEnv
from sim.throw_frame import ruler_heading, to_ruler
from sim.throw_model import counts_to_angles

# (control ticks at first waypoint, first waypoint, final waypoint)
WITNESSES = {
    "short_limit": (18, [886, 3000, 2698], [1595, 1122, 3067]),
    "short": (18, [985, 2800, 2889], [1578, 1206, 3137]),
    "threshold": (0, None, [1987, 1241, 3213]),
    "rim": (14, [1294, 2472, 2915], [2071, 1137, 3153]),
    "long": (14, [1273, 2601, 2771], [1929, 1157, 3016]),
}
SEED = 50000
RANDOM_SEEDS = range(50000, 50010)


def replay(env, witness, seed=SEED):
    ticks, first, last = WITNESSES[witness]
    env.reset(seed=seed)
    ball = env.sim.ball_body
    path = [env.data.xpos[ball].copy()]
    while True:
        goal = first if env.step_count < ticks else last
        delta = np.clip((goal - env.goal_counts) / MAX_DELTA_COUNTS, -1, 1)
        _, _, terminated, truncated, info = env.step(np.r_[delta, 0.0])
        path.append(env.data.xpos[ball].copy())
        if terminated or truncated:
            break
    path = np.array(path)
    xy = to_ruler(path[:, :2])
    # A negative value at even one sample is sufficient to disprove clearance.
    gap = rim_clearance(*xy.T, path[:, 2])
    return info, gap


def over_tray(env):
    """Lowest sampled gripper/cup geometry point within the ruler-frame footprint."""
    floor = np.inf
    for geom, local in zip(env.sim.clearance.geoms, env.sim.clearance.points):
        world = local @ env.data.geom_xmat[geom].reshape(3, 3).T + env.data.geom_xpos[geom]
        x, y = to_ruler(world[:, :2]).T
        near, far = config.THROW_F3_TRAY_X
        inside = (near < x) & (x < far) & (abs(y) < config.THROW_F3_TRAY_HALF_WIDTH)
        if inside.any():
            floor = min(floor, world[inside, 2].min())
    return floor


def main():
    print("Pan pivot (m), rotation (rad)", ruler_heading())
    print("Targets from front edge (cm)", 100 * (np.array(config.THROW_RL_TARGET_X) - config.THROW_F3_EDGE_X))
    for mode in ("fine", "coarse"):
        env = ThrowEnv(seat="cup", randomize=False, cup_collision=mode)
        obs, info = env.reset(seed=SEED)
        print(mode, "nominal target, obs", info["target"], obs)
        for bound in (env.low, env.high):
            pose = {**env.start, **dict(zip(ARM, bound))}
            print("count limit / calibrated deg", bound, np.degrees(counts_to_angles(pose, True)[1:4]))
        print("XML stops (deg)", np.degrees(env.model.jnt_range[1:4]))
        for name in WITNESSES:
            result, gap = replay(env, name)
            print(mode, name, result, "sampled rim gap mm", 1000 * gap)
            if name == "rim":
                stopped = env.data.qpos[:6].copy()
                for _ in range(700):
                    env.sim._step(env.servos, env.command)
                print("max joint travel after landing (deg)", np.degrees(abs(env.data.qpos[:6] - stopped)).max())

        env.reset(seed=SEED)
        for _ in range(14):
            _, _, end, cut, info = env.step([1, 0, 0, 0])
            if end or cut:
                break
        print("over-tray height (cm), outcome", 100 * over_tray(env), info["outcome"])

        env = ThrowEnv(seat="cup", randomize=True, cup_collision=mode)
        ball = env.sim.ball_body
        positions = np.array([d.xpos[ball] for d in env.seated])
        print(mode, "cached seats / xyz spread mm", len(positions), np.ptp(positions, axis=0) * 1000)
        env.reset(seed=SEED)
        print("randomized target, friction scales", env.target, env.servos.friction_scale)
        for name in WITNESSES:
            rows = [replay(env, name, seed)[0] for seed in RANDOM_SEEDS]
            landed = [r for r in rows if r["outcome"] == "landed"]
            print(mode, name, "randomized valid / total", len(landed), len(rows),
                  "valid x from edge cm", [round((r["landing"][0] - config.THROW_F3_EDGE_X) * 100, 2)
                                           for r in landed])


if __name__ == "__main__":
    main()
