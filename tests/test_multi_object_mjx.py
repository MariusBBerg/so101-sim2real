"""Native fine-cup references and batched MJX physics (simulation only)."""

import itertools
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
import pytest

from sim import pickup_env_mjx as E
from sim.multi_object_mjx import Frame, MultiObjectMJX
from sim.multi_object_model import OPENING, TYPES, make_object, properties, sample_object
from sim.pickup_cpu import PickupCPU
from sim.pickup_model import pickup_spec
from sim.throw_cup import MOVING_JAW
from sim.throw_model import AIR_DENSITY, BALL_MASS

KEY = jax.random.PRNGKey(45)
ACTIONS = np.array(
    [[0.15, -0.12, 0.08, 0.10, 0, -0.2], [-0.10, 0.12, -0.06, -0.08, 0.10, 0.2], [0.10, 0, -0.08, 0.07, -0.06, 0]],
    np.float32,
)


@pytest.fixture(scope="module")
def env():
    return MultiObjectMJX(nudge_p=0, drop_probability=0)


@pytest.fixture(scope="module")
def reset(env):
    return jax.jit(jax.vmap(env.reset_from))


@pytest.fixture(scope="module")
def step(env):
    return jax.jit(jax.vmap(env.step))


def stack(rows):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *rows)


def batch(draws, reset):
    return reset(stack(draws), jax.random.split(KEY, len(draws)))


def cpu_const(b):
    return {
        name: np.asarray(getattr(b, name)) for name in ("axis", "torque_max", "low", "high", "max_delta", "rest")
    } | {"rot": np.asarray(b.to_ruler_rot)}


def native(b, draw, cup="fine"):
    """Compile the actual native primitive. MuJoCo computes the inertia and bounds
    independently. PickupCPU supplies the screened servo replay and fine CAD cup.
    """
    obj = draw.object

    def spec_for_shape(*args, **kwargs):
        spec = pickup_spec(*args, **kwargs)
        spec.memory = 128 << 20  # native fine CAD can produce hundreds of simultaneous contacts
        g = spec.geom("ball")
        x, y, z = np.asarray(obj.extents_xyz, np.float64)
        i = int(obj.shape_id)
        g.type, g.mass = TYPES[i], float(obj.mass)
        g.size = ([x / 2, 0, 0], [x / 2, y / 2, z / 2], [x / 2, z / 2, 0], [x / 2, (z - x) / 2, 0])[i]
        return spec

    with patch("sim.pickup_cpu.pickup_spec", spec_for_shape):
        cpu = PickupCPU(cpu_const(b), cup=cup)
    cpu.reset(jax.tree.map(np.asarray, draw.plant)._asdict(), 51)
    cpu.data.qpos[cpu.ball_q + 2] = float(obj.z0) + 0.0005
    cpu.model.geom_friction[cpu.ball_geom, 1] = float(obj.torsional)
    mujoco.mj_forward(cpu.model, cpu.data)
    return cpu


def test_training_shapes_fit_and_have_bounded_aspects():
    draws = jax.jit(jax.vmap(sample_object, in_axes=(0, None)))(jax.random.split(KEY, 1024), 0.5)
    shapes, ext = np.asarray(draws.shape_id), np.asarray(draws.extents_xyz)
    assert set(shapes) == set(range(4))
    assert ext.max() <= 0.048 and ext.max(-1).min() >= 0.018
    assert np.all(ext.max(-1) / ext.min(-1) <= 1.80001)
    assert np.all(ext[:, 0] * np.where(shapes == 1, np.sqrt(2), 1) <= OPENING + 1e-8)
    assert np.all((draws.mass >= 0.003) & (draws.mass <= 0.060))
    assert 0 < (draws.drag_coeff == 0).sum() < 1024


def test_extreme_shapes_fine_cpu_replay_contacts_and_no_leakage(env, reset, step):
    b = env.base
    base = env.sample_episode(KEY)
    keys = jax.random.split(KEY, 4)
    bodies = np.asarray(b.bodies)
    table, jaw = b.model.geom("table").id, b.model.body(MOVING_JAW).id
    geom_body = np.asarray(b.model.geom_bodyid)
    max_arm = max_xyz = max_rest = max_seated = max_jaw = max_pen = 0.0

    def contacts(s, pos, quat):
        i = s.object.shape_id
        d = s.env.data
        qa = b.qadr[i]
        qpos = d.qpos.at[qa + jnp.arange(3)].set(pos).at[qa + 3 + jnp.arange(4)].set(quat)
        model = b.episode_model(s.env.episode, s.object)
        kin = mjx.kinematics(model, b.data0.replace(qpos=qpos, qvel=d.qvel))
        c = mjx.collision(model, kin)._impl.contact
        return c.geom, c.dist

    collisions = jax.jit(jax.vmap(contacts))

    def check_contacts(states, pos, quat, partner):
        geoms, distances = jax.device_get(collisions(states, pos, quat))
        for i in range(4):
            pairs = geoms[i][distances[i] < 0]
            active = int(b.geoms[i])
            assert not np.isin(pairs, np.delete(np.asarray(b.geoms), i)).any()
            others = pairs[(pairs == active).any(axis=1)].ravel()
            assert partner in geom_body[others]

    def reposition(s, pos, quat):
        qa = b.qadr[s.object.shape_id]
        qpos = s.env.data.qpos.at[qa + jnp.arange(3)].set(pos).at[qa + 3 + jnp.arange(4)].set(quat)
        d = mjx.kinematics(b.mx, b.data0.replace(qpos=qpos, qvel=s.env.data.qvel))
        return s._replace(env=s.env._replace(data=Frame.from_data(d)))

    place = jax.jit(jax.vmap(reposition))
    for extent, mass in itertools.product((0.018, 0.048), (0.003, 0.060)):
        draws = [base._replace(object=make_object(i, extent, 1.5, mass)) for i in range(4)]
        start = batch(draws, reset)
        cpus = [native(b, draw) for draw in draws]
        for i, cpu in enumerate(cpus):
            obj = draws[i].object
            np.testing.assert_allclose(properties(obj)[2], cpu.model.body_inertia[cpu.ball], rtol=5e-6)
            m = b.episode_model(base.plant, obj)
            np.testing.assert_allclose(m.body_invweight0[bodies[i]], cpu.model.body_invweight0[cpu.ball], rtol=5e-6)
        states = start
        for action in ACTIONS:
            states, r, done, info = step(states, jnp.tile(action, (4, 1)), keys)
            d = states.env.data
            assert all(np.isfinite(x).all() for x in (d.qpos, d.qvel, r, states.priv))
            geoms, distances = collisions(
                states,
                d.qpos[jnp.arange(4)[:, None], b.qadr[:, None] + jnp.arange(3)],
                d.qpos[jnp.arange(4)[:, None], b.qadr[:, None] + 3 + jnp.arange(4)],
            )
            for i, cpu in enumerate(cpus):
                cpu.step(action)
                xyz = np.asarray(d.xpos[i, bodies[i]])
                max_arm = max(max_arm, np.max(abs(np.asarray(d.qpos[i, :6]) - cpu.data.qpos[:6])))
                max_xyz = max(max_xyz, np.linalg.norm(xyz - cpu.data.xpos[cpu.ball]))
                max_rest = max(max_rest, abs(xyz[2] - float(draws[i].object.z0)))
                parked = np.delete(bodies, i)
                np.testing.assert_allclose(d.xpos[i, parked, 2], 2.0, atol=1e-6)
                hit = np.asarray(distances[i]) < 0
                pairs = np.asarray(geoms[i])[hit]
                assert not np.isin(pairs, np.delete(np.asarray(b.geoms), i)).any()
                assert any(set(pair) == {int(b.geoms[i]), table} for pair in pairs)
                max_pen = max(
                    max_pen, -np.min(np.asarray(distances[i])[np.any(np.asarray(geoms[i]) == b.geoms[i], axis=1)])
                )
        assert np.max(np.abs(np.asarray(states.env.data.qvel)[np.arange(4), np.asarray(b.vadr) + 2])) < 0.035

        # Repeat a control interval in contact with the cup, not just on the table.
        # Start level so both cup surfaces support the same oriented solid.
        seated_pose = jnp.array([1381.0, 2000.0, 2900.0, 1250.0, 2048.0, 3200.0])
        seated_draws = [d._replace(plant=d.plant._replace(start=seated_pose, lift_offset=0.0)) for d in draws]
        seats = batch(seated_draws, reset)
        sd = seats.env.data
        quat = sd.xquat[:, b.cup_body]
        rot = sd.xmat[:, b.cup_body]
        z0 = np.array([float(d.object.z0) for d in draws])
        # Half a millimetre into the floor surface produces a definite cup contact.
        pos = sd.xpos[:, b.cup_body] + rot[:, :, 2] * (0.00725 + z0[:, None] - 0.0005)
        check_contacts(seats, pos, quat, b.cup_body)
        tip_pos = sd.geom_xpos[:, b.tip_geom] + jnp.array([0.0, 0.0, 1.0]) * z0[:, None]
        check_contacts(seats, tip_pos, jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (4, 1)), jaw)
        # Release from just above the predicted support height. The earlier
        # deliberately overlapping probes are solely narrow-phase checks.
        aligned = place(seats, pos, quat)
        seat_xyz = jax.vmap(lambda s: b.geometry(s.env.data, s.object)[-1])(aligned)
        pos = seat_xyz + 0.002 * rot[:, :, 2]
        placed = place(seats, pos, quat)
        after, _, _, _ = step(placed, jnp.tile(ACTIONS[0], (4, 1)), keys)
        identity = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (4, 1))
        jaws = place(seats, tip_pos, identity)
        closing = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.4])
        jaw_after, *_ = step(jaws, jnp.tile(closing, (4, 1)), keys)
        for i, cpu in enumerate(cpus):

            def native_contact(center, orientation, action):
                cpu.reset(jax.tree.map(np.asarray, seated_draws[i].plant)._asdict(), 51)
                cpu.data.qpos[cpu.ball_q : cpu.ball_q + 7] = np.r_[center, orientation]
                mujoco.mj_forward(cpu.model, cpu.data)
                cpu.step(action)
                assert not cpu.data.warning.number.any(), cpu.data.warning
                return cpu.data.xpos[cpu.ball].copy()

            ref = native_contact(pos[i], quat[i], ACTIONS[0])
            max_seated = max(max_seated, np.linalg.norm(after.env.data.xpos[i, bodies[i]] - ref))
            ref = native_contact(tip_pos[i], identity[i], closing)
            max_jaw = max(max_jaw, np.linalg.norm(jaw_after.env.data.xpos[i, bodies[i]] - ref))
    print(
        f"16 corners: max arm {max_arm:.8g} rad, table xyz {max_xyz:.8g} m, rest {max_rest:.8g} m, "
        f"penetration {max_pen:.8g} m, loaded fine/coarse xyz {max_seated:.8g} m, jaw {max_jaw:.8g} m"
    )
    assert max_arm < 0.02 and max_xyz < 0.002 and max_rest < 0.002 and max_pen < 0.002
    assert max_seated < 0.012 and max_jaw < 0.012


def test_legacy_40mm_sphere_open_loop(env, reset, step):
    # Kind zero is a plain table start on both plants; use exactly the same draws.
    b = env.base
    draw = env.sample_episode(KEY)._replace(object=make_object(0, 0.040, 1.0, BALL_MASS))
    start = batch([draw] * 4, reset)
    legacy = E.PickupMJX()
    old, _ = jax.jit(legacy.reset_from)(draw.plant, KEY)
    old_step = jax.jit(legacy.step)
    cpu = native(b, draw)
    max_mjx = max_cpu = 0.0
    for act in ACTIONS:
        start, _, _, _ = step(start, jnp.tile(act, (4, 1)), jax.random.split(KEY, 4))
        old, *_ = old_step(old, jnp.array(act), KEY)
        cpu.step(act)
        q = np.asarray(start.env.data.qpos[0, :13])
        max_mjx = max(max_mjx, np.max(abs(q - old.data.qpos)))
        max_cpu = max(max_cpu, np.max(abs(q - cpu.data.qpos)))
    print(f"40 mm sphere max generalized coordinate delta: MJX {max_mjx:.9g}, fine CPU {max_cpu:.9g}")
    assert max_mjx < 0.001 and max_cpu < 0.02


def test_ballistic_range_and_analytic_quadratic_drag(env, reset, step):
    from scipy.integrate import solve_ivp

    b = env.base
    draw = env.sample_episode(KEY)
    obj = make_object(0, 0.040, 1.0, 0.003, 1.2)
    starts = batch([draw._replace(object=obj._replace(drag_coeff=jnp.array(cd))) for cd in (0.0, 1.2, 0.0, 1.2)], reset)
    s, d = starts.env, starts.env.data
    q, v = int(b.qadr[0]), int(b.vadr[0])
    # Away from the robot, with a measured horizontal launch at t=0.
    pos = jnp.array([1.0, 1.0, 0.6])
    qpos = d.qpos.at[:, q : q + 3].set(pos)
    qvel = d.qvel.at[:2, v].set(4.0).at[2:, v + 2].set(4.0)
    states = starts._replace(env=s._replace(data=d._replace(qpos=qpos, qvel=qvel)))
    for _ in range(8):
        states, *_ = step(states, jnp.zeros((4, 6)), jax.random.split(KEY, 4))
    x = np.asarray(states.env.data.qpos[:, q]) - 1
    t = 8 * 0.033
    k = 0.5 * AIR_DENSITY * 1.2 * np.pi * 0.020**2 / 0.003

    def rhs(_, y):
        vel = y[2:]
        return np.r_[vel, np.array([0.0, -9.81]) - k * np.linalg.norm(vel) * vel]

    ref = solve_ivp(rhs, (0, t), [0.0, 0.6, 4.0, 0.0], rtol=1e-10, atol=1e-12).y[0, -1]
    assert x[1] < x[0] and abs(x[0] - 4 * t) < 0.0002 and abs(x[1] - ref) < 0.002
    # Vertical free flight with gravity and upward velocity has a closed form
    # before the apex: v = sqrt(g/k)*tan(theta0 - sqrt(g*k)*t).
    rise = np.asarray(states.env.data.qpos[2:, q + 2]) - 0.6
    theta = np.arctan(4 * np.sqrt(k / 9.81))
    expected = np.log(np.cos(theta - np.sqrt(9.81 * k) * t) / np.cos(theta)) / k
    np.testing.assert_allclose(rise, [4 * t - 9.81 * t * t / 2, expected], atol=0.0025)
    print(f"flight after {t}s: vacuum {x[0]:.7f} m, drag {x[1]:.7f} m, reference {ref:.7f} m")


def test_batched_step_action_derivative(env, reset):
    draw = env.sample_episode(KEY)
    keys = jax.random.split(KEY, 4)

    @jax.jit
    def action_jvp(states, actions):
        def reward_and_pose(a):
            nxt, reward, _, _ = jax.vmap(env.step)(states, a, keys)
            return reward, nxt.env.data.qpos

        return jax.jvp(reward_and_pose, (actions,), (jnp.ones_like(actions),))[1]

    # Servo commands are rounded counts and locally constant. Away from a
    # count boundary the action-rate penalty has a known nonzero derivative.
    for extent, mass in itertools.product((0.018, 0.048), (0.003, 0.060)):
        states = batch([draw._replace(object=make_object(i, extent, 1.5, mass)) for i in range(4)], reset)
        dr, dq = action_jvp(states, jnp.full((4, 6), 0.125))
        assert np.isfinite(dq).all() and np.isfinite(dr).all()
        np.testing.assert_allclose(dr, -2 * 0.125 * E.REWARD_SCALE * E.ACTION_RATE_PENALTY, atol=1e-7)


def test_object_velocity_gradient_in_flight_and_contact(env, reset):
    """The full 33-tick transition must transmit a *nonzero* physical derivative."""
    b = env.base
    draw = env.sample_episode(KEY)
    keys = jax.random.split(KEY, 4)
    rows = jnp.arange(4)

    def position(states, vx):
        d = states.env.data
        d = d._replace(qvel=d.qvel.at[rows, b.vadr].set(vx))
        states = states._replace(env=states.env._replace(data=d))
        new, *_ = jax.vmap(env.step)(states, jnp.zeros((4, 6)), keys)
        return new.env.data.qpos[rows, b.qadr]

    derivative = jax.jit(lambda s, v: jax.jvp(lambda x: position(s, x), (v,), (jnp.ones_like(v),))[1])
    forward = jax.jit(position)
    worst = 0.0
    for extent, mass in itertools.product((0.018, 0.048), (0.003, 0.060)):
        states = batch([draw._replace(object=make_object(i, extent, 1.6, mass, 1.0)) for i in range(4)], reset)
        for airborne in (False, True):
            if airborne:
                d = states.env.data
                q = d.qpos.at[rows[:, None], b.qadr[:, None] + jnp.arange(3)].set(jnp.array([1.0, 1.0, 0.6]))
                states = states._replace(env=states.env._replace(data=d._replace(qpos=q)))
            vx = jnp.full(4, 3.0 if airborne else 0.1)
            dx = derivative(states, vx)
            assert np.isfinite(dx).all()
            if airborne:
                eps = 0.003
                reference = (forward(states, vx + eps) - forward(states, vx - eps)) / (2 * eps)
                worst = max(worst, np.max(abs(dx - reference)))
                assert np.min(dx) > 0.025
    print(f"largest free-flight velocity JVP error vs central differences {worst:.8g} s")
    assert worst < 0.0003


@pytest.mark.skipif(not any(d.platform == "gpu" for d in jax.devices()), reason="Warp requires a CUDA JAX device")
def test_cuda_warp_mixed_worlds():
    # CUDA CI can run this exact fixture, including per-world parameter changes,
    # global contact buffers, two consecutive steps and a subset of worlds reset.
    from experiments.multi_obj.ppo_rnn_fast import Engine
    from sim.pickup_rl import load_actor
    import config

    e = MultiObjectMJX(impl="warp", worlds=4, steps=2)
    engine = Engine(
        e, load_actor(config.POLICY_DIR / "rl_pickup" / "sft.npz"), dict(envs=4, chunk_steps=4, critic_hidden=(16,))
    )
    carry, params, _, norm = engine.initialize(KEY)
    draw = e.sample_episode(KEY)
    states = batch(
        [draw._replace(object=make_object(i, 0.048, 1.6, 0.003)) for i in range(4)], jax.jit(jax.vmap(e.reset_from))
    )
    states = states._replace(env=states.env._replace(step_count=jnp.array([0, 1, 0, 1])))
    _, traj = engine.rollout(carry._replace(worlds=states), params, norm, KEY)
    assert np.isfinite(np.asarray(traj["reward"])).all() and not traj["overflow"].any()
    np.testing.assert_array_equal(traj["reset_before"][1], [False, True, False, True])


def test_post_seat_hold_drop_and_nudge(env, reset, step):
    b = env.base
    from sim.multi_object_mjx import EMPTY_CUP_POSE
    from copy import copy

    negatives = copy(env)
    negatives.empty_probability = 1.0
    empty = jax.jit(negatives.reset)(KEY)
    np.testing.assert_array_equal(empty.env.goal_counts, EMPTY_CUP_POSE)
    assert empty.done_label == 0 and empty.env.data.xpos[b.cup_body, 2] > E.SUCCESS_HEIGHT_M
    draw = env.sample_episode(KEY)._replace(object=make_object(0, 0.040, 1.0, BALL_MASS))
    draw = draw._replace(
        plant=draw.plant._replace(start=jnp.array([1381.0, 2000.0, 2900.0, 1250.0, 2048.0, 3200.0]), lift_offset=0.0)
    )
    states = batch([draw] * 4, reset)
    d = states.env.data
    pos = d.xpos[:, b.cup_body] + d.xmat[:, b.cup_body] @ b.rest
    q = d.qpos.at[:, b.ball_q : b.ball_q + 3].set(pos)
    kin = jax.jit(jax.vmap(lambda q: Frame.from_data(mjx.kinematics(b.mx, b.data0.replace(qpos=q)))))(q)
    states = states._replace(
        env=states.env._replace(data=kin, held_steps=jnp.array([9, 38, 39, 39])),
        drop_planned=jnp.array([False, False, False, True]),
    )
    nxt, _, done, info = step(states, jnp.zeros((4, 6)), jax.random.split(KEY, 4))
    np.testing.assert_array_equal(nxt.done_label, [1, 1, 1, 0])
    np.testing.assert_array_equal(done, [False, False, True, False])
    assert info["dropped_now"][3] and nxt.dropped[3] and nxt.env.held_steps[3] == 0
    # Timed nudge on a resting object and a geometric nudge with the seat high
    # above the object. Reference distance must be recomputed after teleport.
    s = env.reset_from(draw, KEY)._replace(nudge_mode=jnp.int32(2), nudge_step=0)
    k = jax.random.PRNGKey(83)
    for mode in (1, 2):
        seat = b.geometry(s.env.data, s.object)[-1]
        qa = b.ball_q
        qpos = s.env.data.qpos.at[qa : qa + 2].set(seat[:2])
        d = Frame.from_data(mjx.kinematics(b.mx, b.data0.replace(qpos=qpos)))
        moved, now, _ = env._displace(s._replace(env=s.env._replace(data=d), nudge_mode=mode, nudge_above=1.0), k)
        assert now
        kin = mjx.kinematics(b.mx, moved.data)
        fresh_dist = b.geometry(kin, s.object)[2]
        np.testing.assert_allclose(moved.seat_distance, min(fresh_dist, E.PROGRESS_CLIP_M), atol=1e-7)
        # Overlapping the proposed destination with the jaw tip blocks both modes.
        tip = d.geom_xpos.at[b.tip_geom].set(moved.data.qpos[qa : qa + 3])
        blocked = s._replace(env=s.env._replace(data=d._replace(geom_xpos=tip)), nudge_mode=mode, nudge_above=1.0)
        assert not env._displace(blocked, k)[1]
