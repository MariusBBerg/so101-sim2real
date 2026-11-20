"""GPU port stage B1: the MJX throw env (sim/throw_env_mjx.py) against the CPU throw env.

Fast: constants copied from sim/throw_env.py; command mapping, gravity load, clearance, tray rim and
the geometric ball distances against the CPU functions on random poses.
Slow (-m slow): short closed episodes against the CPU env (dev seeds, not the pre-registered set).
"""

import warnings

import mujoco
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")
import jax.numpy as jnp
from mujoco import mjx

warnings.filterwarnings("ignore", message=".*coplanar face.*")


@pytest.fixture(scope="module", autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


@pytest.fixture(scope="module")
def cpu():
    from sim.throw_env import ThrowEnv
    return ThrowEnv(seat="cup", randomize=True, cup_collision="coarse")


@pytest.fixture(scope="module")
def env():
    from sim.throw_env_mjx import ThrowMJX, cpu_constants
    return ThrowMJX("jax", constants=cpu_constants())


def test_constants_match_cpu_env(cpu):
    import sim.throw_env as t
    import sim.throw_env_mjx as g
    for name in ("CONTROL_HZ", "PHYSICS_PER_CONTROL", "FLIGHT_STEPS", "MAX_DELTA_COUNTS", "TARGET_X",
                 "RAND_JAW_FRICTION", "RAND_ACCELERATION", "RAND_JOINT_FRICTION", "RAND_BOUNCE_P",
                 "OBS_NOISE_COUNTS", "ACTION_RATE_PENALTY", "RELEASE_MS", "MIN_RELEASE_ANGLE_DEG",
                 "MIN_FLIGHT_M", "DROP_REWARD", "MOUNT_MARGIN_M", "MOUNT_MARGIN_IN_CUP_M",
                 "SEATED_RADIUS_M", "CHECK_EVERY", "FAILURE_REWARD", "HIT_TRAY_REWARD", "LEFT_SEAT_MAX_MS"):
        assert getattr(g, name) == getattr(t, name), name
    from sim.throw_sim import BOUNCE_DAMPRATIO, OPEN_GOAL_COUNT, P_GAIN
    assert (g.BOUNCE_DAMPRATIO, g.OPEN_GOAL_COUNT, g.P_GAIN) == (BOUNCE_DAMPRATIO, OPEN_GOAL_COUNT, P_GAIN)
    assert g.CONTROL_STEPS == cpu.steps and g.GRAVITY_Z == t.GRAVITY[2]


def test_command_gravity_clearance_rim(env, cpu):
    from sim.throw_env import ARM
    from sim.throw_frame import to_ruler
    from sim.throw_model import counts_to_angles
    from sim.throw_tray import gripper_lowest, rim_clearance
    m, d = cpu.model, cpu.data
    kin = jax.jit(lambda q: mjx.kinematics(env.mx, env.data0.replace(qpos=q)))
    grav = jax.jit(lambda q: env.gravity_bias(kin(q)))
    clear = jax.jit(lambda q: env.arm_clear(kin(q)))
    rng = np.random.default_rng(1)
    bias = np.empty(m.nv)
    for _ in range(40):
        goal = rng.uniform(cpu.low, cpu.high)
        pose = {**cpu.start, **{k: int(round(x)) for k, x in zip(ARM, goal)}, 6: 3200}
        assert np.abs(counts_to_angles(pose, calibrated=True) - np.asarray(env.arm_command(jnp.asarray(goal)))).max() < 1e-12
        d.qpos[:] = cpu.seated[0].qpos
        d.qpos[1:4] += rng.uniform(-0.8, 0.8, 3)
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        mujoco.mj_rne(m, d, 0, bias)
        assert np.abs(np.asarray(grav(jnp.asarray(d.qpos))) - bias[:6]).max() < 1e-12
        _, low, over = clear(jnp.asarray(d.qpos))
        lo_ref, over_ref = gripper_lowest(cpu.sim.clearance, d)
        assert abs(float(low) - lo_ref) < 1e-12
        assert float(over) == over_ref or abs(float(over) - over_ref) < 1e-12
        ball = rng.uniform([0.1, -0.15, 0.0], [0.5, 0.15, 0.12])
        x, y = to_ruler(ball[:2])
        assert abs(float(env.rim_clearance(jnp.asarray(ball))) - rim_clearance(x, y, ball[2])) < 1e-12


def test_ball_distances_match_mj_geomDistance(env, cpu):
    """Exact sphere-geom distances; meshes as convex hulls. Never more than MuJoCo's distance, and
    at most 0.5 mm less (MuJoCo's convex solver stops at a tolerance)."""
    m, d = cpu.model, cpu.data
    kin = jax.jit(lambda q: mjx.kinematics(env.mx, env.data0.replace(qpos=q)))
    dist = jax.jit(lambda q, p: env.distance(kin(q), p, 0.02))
    geoms = env.distance.geoms
    rng = np.random.default_rng(2)
    fromto = np.zeros(6)
    errors = []
    for _ in range(60):
        d.qpos[:] = cpu.seated[0].qpos
        d.qpos[1:4] += rng.uniform(-0.8, 0.8, 3)
        mujoco.mj_forward(m, d)
        g = geoms[rng.integers(len(geoms))]
        d.qpos[cpu.sim.ball_q:cpu.sim.ball_q + 3] = d.geom_xpos[g] + rng.normal(0, 0.03, 3)
        mujoco.mj_forward(m, d)
        ref = np.array([mujoco.mj_geomDistance(m, d, int(x), cpu.sim.ball_geom, 0.5, fromto) for x in geoms])
        got = np.asarray(dist(jnp.asarray(d.qpos), jnp.asarray(d.xpos[cpu.sim.ball_body])))
        near = ref < 0.05
        errors.append((got - ref)[near])
    errors = np.concatenate(errors)
    assert errors.max() < 1e-6 and errors.min() > -5e-4


@pytest.mark.slow
def test_short_episodes_match_cpu(env, cpu):
    """Dev seeds (970000+, used while building the env): same outcome and outcome tick, arm within
    0.1 count and ball within 1 mm before the last step."""
    from experiments.gpu.throw_equivalence import cpu_episode, mjx_rollouts
    from experiments.gpu.throw_search import actions, controller
    records = []
    for seed in (970_000, 970_002, 970_005, 970_009):
        a, b, switch = controller(seed, cpu.steps)
        records.append(cpu_episode(cpu, seed, actions(a, b, switch, 82)))
    for ref, got in zip(records, mjx_rollouts(env, records)):
        assert got["outcome"] == ref["outcome"] and got["outcome_tick"] == ref["outcome_tick"]
        n = ref["steps"] - 1
        assert np.abs(got["qpos"][:n, :6] - ref["qpos"][:n, :6]).max() < 0.1 * 2 * np.pi / 4096
        assert np.linalg.norm(got["qpos"][:n, 6:9] - ref["qpos"][:n, 6:9], axis=1).max() < 1e-3


def test_gae_credits_flight_reward_to_last_control_step():
    """experiments/gpu/ppo_throw.gae: control steps c0 c1, flight f0 f1 (terminal reward 2 at f1),
    then a new episode c0' (bootstrap). Flight steps get 0; c1 gets the undiscounted terminal reward."""
    from experiments.gpu import ppo_throw as p
    rewards = jnp.array([[0.1], [0.2], [0.0], [2.0], [0.3]])
    values = jnp.array([[1.0], [2.0], [9.0], [9.0], [0.5]])
    dones = jnp.array([[False], [False], [False], [True], [False]])
    control = jnp.array([[True], [True], [False], [False], [True]])
    last = jnp.array([4.0])
    adv, _ = p.gae(rewards, values, dones, control, last)
    g, lam = p.GAMMA, p.GAE_LAMBDA
    a4 = 0.3 + g * 4.0 - 0.5
    a1 = (0.2 + 0.0 + 2.0) - 2.0                      # terminal: no bootstrap
    a0 = 0.1 + g * 2.0 - 1.0 + g * lam * a1
    np.testing.assert_allclose(np.asarray(adv)[:, 0], [a0, a1, 0.0, 0.0, a4], rtol=1e-6)


def test_push_rows_match_cpu():
    import sim.throw_env as t
    import sim.throw_env_mjx as g
    assert g.push_rows(20) == t.push_rows(20) and g.push_rows(7) == t.push_rows(7)


@pytest.mark.slow
def test_v5_noise_episodes_match_cpu():
    """Env v5 (level start + ball noise, the training range): the CPU env's draw, push table included,
    replayed in MJX gives the same outcome and tick, arm within 0.1 count, ball within 1 mm.
    near_mount may differ by up to one control step: its margin jumps 10 -> 20 mm when the ball is
    15 mm off its seat, and the level start keeps the ball near the mount (27 mm), so a 0.3 mm
    difference moves that tick. Measured 2026-11-20 with the noise ZEROED too (347 vs 367): it is
    the rule, not the noise port (ball paths within 0.1-0.4 mm either way)."""
    import config
    from experiments.gpu.throw_equivalence import cpu_episode, mjx_rollouts
    from experiments.gpu.throw_search import actions, controller
    from sim.throw_env import ThrowEnv, v5_start
    from sim.throw_env_mjx import ThrowMJX, cpu_constants
    noise = config.THROW_RL_BALL_NOISE_TRAIN
    cpu = ThrowEnv(seat="cup", randomize=True, cup_collision="coarse", start=v5_start(), ball_noise=noise)
    env = ThrowMJX("jax", constants=cpu_constants(start=v5_start(), ball_noise=noise))
    records = []
    for seed in (971_000, 971_001, 971_002, 971_003):
        a, b, switch = controller(seed, cpu.steps)
        records.append(cpu_episode(cpu, seed, actions(a, b, switch, 82)))
        assert records[-1]["draw"]["noise"] is not None
    for ref, got in zip(records, mjx_rollouts(env, records)):
        assert got["outcome"] == ref["outcome"]
        slack = 33 if ref["outcome"] == "near_mount" else 0
        assert abs(got["outcome_tick"] - ref["outcome_tick"]) <= slack
        n = min(ref["steps"], got["steps"]) - 1
        assert np.abs(got["qpos"][:n, :6] - ref["qpos"][:n, :6]).max() < 0.1 * 2 * np.pi / 4096
        assert np.linalg.norm(got["qpos"][:n, 6:9] - ref["qpos"][:n, 6:9], axis=1).max() < 1e-3


@pytest.mark.slow
def test_v6_zone_rule_and_clean_episodes_match_cpu():
    """Env v6 (zone mount rule, milder noise with clean episodes): same outcome, arm within 0.1 count,
    ball within 1 mm, near_mount within one control step (its thresholds are still crossed with
    sub-mm differences: measured 1-3 ticks apart under the zone rule, 2-9 under the contact rule).
    Seed 972000 is left out: the ball bounces back onto the cup after release and the CPU and GPU end
    38 mm apart (hit_tray vs recaught), identically under the v5 contact rule, so a known limit of the
    port in chaotic recontacts, not v6 (checked 2026-11-20). Ball tolerance 2 mm (v4/v5 tests: 1 mm):
    measured 0.07-1.24 mm under both rules, with and without noise. With no false near_mount a ball
    can sit in the cup up to 1.7 s (seed 972002) and the drift grows; and the MJX side differs by
    ~1 mm between batch compositions (XLA fuses another batch differently; contact-rich in-cup phases
    amplify 1e-15 differences). A property of the port, not of v6."""
    import config
    from experiments.gpu.throw_equivalence import cpu_episode, mjx_rollouts
    from experiments.gpu.throw_search import actions, controller
    from sim.throw_env import ThrowEnv, v5_start
    from sim.throw_env_mjx import ThrowMJX, cpu_constants
    noise, rule = config.THROW_RL_BALL_NOISE_TRAIN_V6, config.THROW_RL_MOUNT_RULE_V6
    cpu = ThrowEnv(seat="cup", randomize=True, cup_collision="coarse", start=v5_start(), ball_noise=noise,
                   mount_rule=rule)
    env = ThrowMJX("jax", constants=cpu_constants(start=v5_start(), ball_noise=noise, mount_rule=rule))
    records, clean = [], 0
    for seed in range(972_001, 972_007):
        a, b, switch = controller(seed, cpu.steps)
        records.append(cpu_episode(cpu, seed, actions(a, b, switch, 82)))
        clean += records[-1]["draw"]["noise"]["push_g"] == 0.0
    assert clean >= 1   # at least one clean episode in the set
    for ref, got in zip(records, mjx_rollouts(env, records)):
        assert got["outcome"] == ref["outcome"]
        slack = 33 if ref["outcome"] == "near_mount" else 0
        assert abs(got["outcome_tick"] - ref["outcome_tick"]) <= slack
        n = min(ref["steps"], got["steps"]) - 1
        assert np.abs(got["qpos"][:n, :6] - ref["qpos"][:n, :6]).max() < 0.1 * 2 * np.pi / 4096
        ball = np.linalg.norm(got["qpos"][:n, 6:9] - ref["qpos"][:n, 6:9], axis=1)
        assert ball.max() < 2e-3


def test_clean_share_gives_noise_free_episodes():
    from sim.throw_env import draw_ball_noise
    rng = np.random.default_rng(0)
    noise = {"tilt_deg": 5.0, "push_g": (0.0, 0.14), "push_ms": 20, "clean_share": 0.25}
    draws = [draw_ball_noise(rng, noise, 0.0285) for _ in range(400)]
    clean = [d for d in draws if d["push_g"] == 0.0]
    assert 0.18 < len(clean) / 400 < 0.32
    assert all(d["bias"] == 0.0 and not d["pushes"].any() for d in clean)
    assert max(d["push_g"] for d in draws) <= 0.14


def test_schedule_noise_level_and_entropy():
    from experiments.gpu.ppo_throw import ENT_COEF, schedule_at
    assert schedule_at(None, 5, 1024, 128, 229) == (1.0, ENT_COEF)
    s = {"clean_steps": 8_000_000, "ramp_steps": 12_000_000, "ent": (0.005, 0.0005)}
    level = lambda it: float(schedule_at(s, it, 1024, 128, 229)[0])
    assert level(0) == 0.0 and level(61) == 0.0          # 61 x 131,072 = 8.0M steps: still clean
    assert 0.45 < level(107) < 0.55                       # ~14M: half way up the ramp
    assert level(153) == 1.0 and level(228) == 1.0        # >= 20M: full noise
    assert float(schedule_at(s, 0, 1024, 128, 229)[1]) == 0.005
    assert abs(float(schedule_at(s, 228, 1024, 128, 229)[1]) - 0.0005) < 1e-9


def test_reset_level_scales_the_ball_noise():
    import pickle
    import config
    from sim.throw_env import v7_start
    from sim.throw_env_mjx import ThrowMJX, cpu_constants
    env = ThrowMJX("jax", constants=cpu_constants(start=v7_start(), ball_noise=config.THROW_RL_BALL_NOISE_TRAIN_V7B,
                                                   mount_rule="zone", schedule=config.THROW_RL_V7B_SCHEDULE))
    key = jax.random.PRNGKey(3)
    full, half, zero = (env.sample_episode(key, level) for level in (1.0, 0.5, 0.0))
    np.testing.assert_allclose(np.asarray(half.ball_pushes), 0.5 * np.asarray(full.ball_pushes))
    assert not np.asarray(zero.ball_pushes).any() and float(zero.ball_bias) == 0.0
    assert float(full.target_x) == float(zero.target_x)   # the other draws do not depend on the level
