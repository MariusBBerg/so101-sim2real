"""Step 7 fixed-topology bowl throws, encoder-only heft, and real log replay."""

import copy
import hashlib
import json

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

import config
from sim import throw_env_mjx as baseline
from sim.multi_object_model import SHAPES, make_object, properties
from sim.multi_object_throw_mjx import (
    ACTION_DIM,
    OBJECT_DRAG_CD,
    OBJECT_MASS_KG,
    OBJECT_SPAN_M,
    OBS_DIM,
    MultiObjectThrowMJX,
    ObjectEstimate,
)
from sim.throw_env import v7_start
from sim.throw_model import BALL_MASS, BALL_RADIUS


pytestmark = pytest.mark.filterwarnings("ignore:.*coplanar face.*")
KEY = jax.random.key(7307)


@pytest.fixture(scope="module", autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


@pytest.fixture(scope="module")
def env():
    return MultiObjectThrowMJX()


@pytest.fixture(scope="module")
def batched(env):
    reset = jax.jit(jax.vmap(env.reset_from, in_axes=(0, None)))
    step = jax.jit(jax.vmap(env.step, in_axes=(0, None, 0)))
    return reset, step


def _batch(episodes):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *episodes)


def _draws(env):
    draw = env.sample_episode(KEY)
    nominal = draw.throw._replace(jaw_friction=jnp.array(1.0), joint_friction=jnp.ones(6),
                                  acceleration=jnp.array(1.0), bounce=jnp.array(False),
                                  target_x=jnp.array(0.395))
    return [
        draw._replace(
            throw=nominal,
            obj=make_object(shape, 0.032, 1.0 if shape == 0 else 1.30, mass,
                            OBJECT_DRAG_CD[1] if mass == OBJECT_MASS_KG[0] else OBJECT_DRAG_CD[0]),
            yaw=jnp.array(0.0), slide=jnp.array(0.35),
        )
        for shape in range(len(SHAPES)) for mass in OBJECT_MASS_KG
    ]


def test_standard_sphere_through_full_step4_throw():
    from experiments.gpu.throw_equivalence import draw_of
    from experiments.gpu.throw_search import actions, controller
    from sim.throw_env import ThrowEnv

    # The established Step 4 development fixture finishes with a table landing.
    seed = 900063
    cpu = ThrowEnv(seat="cup", randomize=True, cup_collision="coarse")
    cpu.reset(seed=seed)
    recorded = draw_of(cpu)
    draw = baseline.Episode(**{key: jnp.asarray(recorded[key]) for key in (
        "seat", "target_x", "jaw_friction", "joint_friction", "bounce", "acceleration"
    )})
    constants = baseline.cpu_constants()
    step4 = baseline.ThrowMJX(constants=constants)
    step7 = MultiObjectThrowMJX(constants=constants)
    noise = jnp.zeros(6)
    reference, reference_obs = jax.jit(step4.reset_from)(draw, noise)
    sample = step7.legacy_episode(draw)
    assert sample.obj.mass == BALL_MASS
    np.testing.assert_allclose(sample.obj.extents_xyz, np.full(3, 2 * BALL_RADIUS))
    current, current_obs = jax.jit(step7.reset_from)(sample, noise)
    np.testing.assert_array_equal(reference_obs, current_obs[:18])
    old_step, new_step = jax.jit(step4.step_with_noise), jax.jit(step7.step_with_noise)
    sphere_delta = arm_delta = 0.0
    for action in actions(*controller(seed, step4.steps), step4.steps + baseline.FLIGHT_STEPS):
        reference, _, _, old_done, _, old_info = old_step(reference, action, noise)
        current, _, _, new_done, _, new_info = new_step(current, action, noise)
        assert new_done == old_done
        if old_done:
            break
        arm_delta = max(arm_delta, float(np.max(abs(current.data.qpos[:6] - reference.data.qpos[:6]))))
        sphere_delta = max(sphere_delta, float(np.linalg.norm(current.data.qpos[6:9] - reference.data.qpos[6:9])))
    assert old_done and old_info["outcome"] == new_info["outcome"] == baseline.CODE["landed"]
    assert reference.book.released and current.book.released
    assert abs(int(old_info["outcome_tick"]) - int(new_info["outcome_tick"])) <= 2
    np.testing.assert_allclose(new_info["landing"], old_info["landing"], atol=0.002, rtol=0)
    np.testing.assert_allclose(new_info["release_velocity"], old_info["release_velocity"], atol=0.04, rtol=0)
    landing_delta = np.linalg.norm(new_info["landing"] - old_info["landing"]) * 1000
    print(f"Step 4 parity: largest COM delta {sphere_delta * 1000:.6g} mm, arm {arm_delta:.6g} rad, "
          f"landing delta {landing_delta:.6g} mm, ticks {old_info['outcome_tick']}/{new_info['outcome_tick']}")
    assert arm_delta < 0.002 and sphere_delta < 0.002


def test_v7_seated_launch_for_all_shapes_at_mass_extremes(env, batched):
    draws = _batch(_draws(env))
    reset, step = batched
    noise = jnp.zeros(6)
    states, obs = reset(draws, noise)
    assert obs.shape == (8, OBS_DIM) == (8, 23)
    assert np.isfinite(obs).all()
    start = v7_start()
    np.testing.assert_allclose(states.goal_counts, np.tile([start[i] for i in (2, 3, 4)], (8, 1)))
    assert np.isfinite(states.data.qpos).all() and (np.linalg.norm(states.rest[:, :2], axis=1) <= 0.0121).all()
    for index, episode in enumerate(_draws(env)):
        geom, body = env.geoms[episode.obj.shape_id], env.bodies[episode.obj.shape_id]
        model = env.episode_model(episode)
        geom_size, _, inertia = properties(episode.obj)
        np.testing.assert_allclose(model.geom_size[geom], geom_size)
        np.testing.assert_allclose(model.body_inertia[body], inertia)
        assert model.body_mass[body] == pytest.approx(float(episode.obj.mass))
        assert model.body_gravcomp[body] == 0
        active_z = states.data.xpos[index, body, 2]
        parked = np.arange(4) != int(episode.obj.shape_id)
        assert 0.05 < active_z < 0.5
        assert (states.data.xpos[index, env.bodies[parked], 2] > 2).all()
        # Independent native narrow-phase check at the actual MJX reset pose.
        native = copy.copy(env.model)
        native.geom_size[int(geom)] = np.asarray(geom_size)
        native.geom_rbound[int(geom)] = float(episode.obj.bounding_radius)
        native.geom_aabb[int(geom), 3:] = np.asarray(episode.obj.extents_xyz) / 2
        data = mujoco.MjData(native)
        data.qpos[:] = np.asarray(states.data.qpos[index])
        mujoco.mj_forward(native, data)
        gaps = [c.dist for c in data.contact if int(geom) in c.geom]
        assert min(gaps, default=0.0) >= -1e-5, (index, gaps)

    keys = jax.random.split(KEY, 8)
    for _ in range(3):
        states, _, reward, done, _, info = step(states, jnp.zeros(ACTION_DIM), keys)
    assert np.isfinite(reward).all() and np.isfinite(states.data.qvel).all()
    assert not info["overflow"].any()
    held = np.asarray(states.book.supported_once & ~states.book.released & ~done)

    # Same archived Step 4a bowl commands for all eight seat-to-flight trials.
    forecast = json.loads((config.DATA_DIR / "throw_bowl_4a" / "forecast.json").read_text())
    goals = forecast["throws"][0]["goals"]
    for tick in range(env.steps + baseline.FLIGHT_STEPS - 3):
        if tick < len(goals):
            delta = (np.asarray(goals[tick]) - np.asarray(states.goal_counts[0])) / baseline.MAX_DELTA_COUNTS
            action = jnp.r_[delta, 0.0]
        else:
            action = jnp.zeros(ACTION_DIM)
        states, _, reward, done, _, info = step(states, action, keys)
        assert np.isfinite(reward).all() and not info["overflow"].any()
        if np.all(done):
            break
    outcomes = np.asarray(info["outcome"])
    details = [
        f"{name}/{mass * 1000:.0f}g: {baseline.OUTCOMES[code]} (held={hold}, released={released})"
        for (name, mass), code, hold, released in zip(
            ((name, mass) for name in SHAPES for mass in OBJECT_MASS_KG),
            outcomes, held, np.asarray(states.book.released),
        )
    ]
    print("; ".join(details))
    print("Seated replay ruler x (m):", np.asarray(info["landing"])[:, 0])
    assert np.all(held), details
    assert np.all(done), details
    assert np.all(states.book.released), details
    assert not np.isin(outcomes, [baseline.CODE[name] for name in ("clearance", "tray_clearance",
                                                                 "near_mount", "touched_arm")]).any(), details


def test_light_box_is_stable_after_nonaligned_v7_reset(env, batched):
    draw = env.sample_episode(KEY)._replace(obj=make_object(1, 0.031, 1.35, 0.003, 0.6))
    reset, step = batched
    states, _ = reset(_batch([draw] * 8), jnp.zeros(6))
    keys = jax.random.split(KEY, 8)
    for _ in range(3):
        states, _, _, done, _, info = step(states, jnp.zeros(ACTION_DIM), keys)
    outcome = baseline.OUTCOMES[int(info["outcome"][0])]
    assert not np.any(done), (
        f"Light rotated box hold failed as {outcome} at tick {int(info['outcome_tick'][0])}, "
        f"closest mount clearance {float(info['min_mount_m'][0]) * 1000:.3f} mm"
    )
    assert np.all(states.book.supported_once) and not np.any(states.book.released)


def test_batched_release_and_landing_have_expected_mass_drag_response(env, batched):
    common = env.sample_episode(KEY)
    extents = 0.04
    light, heavy = OBJECT_MASS_KG
    low_drag, high_drag = OBJECT_DRAG_CD
    variants = _batch([
        common._replace(obj=make_object(shape, extents, 1.3, mass, cd))
        for shape in range(len(SHAPES))
        for mass, cd in ((light, high_drag), (heavy, low_drag))
    ])
    reset, step = batched
    noise = jnp.zeros(6)
    states, _ = reset(variants, noise)

    # Matched launches inside the catch workspace isolate flight drag from cup
    # traction. Each state takes the same zero arm commands through release and landing.
    q = env.qadr[variants.obj.shape_id][:, None]
    v = env.vadr[variants.obj.shape_id][:, None]
    world = jnp.arange(8)[:, None]
    xy = (jnp.array([0.23, 0.045]) - env.ruler_axis) @ env.ruler_rot + env.ruler_axis
    vxy = jnp.array([0.78, 0.0]) @ env.ruler_rot
    pos, velocity = jnp.r_[xy, 0.18], jnp.r_[vxy, 0.65]
    orientation = jnp.array([1.0, 0, 0, 0])
    data = states.data._replace(qpos=states.data.qpos.at[world, q + jnp.arange(7)].set(jnp.r_[pos, orientation]),
                                qvel=states.data.qvel.at[world, v + jnp.arange(3)].set(velocity))
    book = states.book._replace(supported_once=jnp.ones(8, dtype=bool),
                                release_pos=jnp.broadcast_to(pos, (8, 3)),
                                release_vel=jnp.broadcast_to(velocity, (8, 3)))
    states = states._replace(data=data, book=book)
    keys = jax.random.split(KEY, 8)
    for _ in range(baseline.FLIGHT_STEPS):
        states, _, reward, done, _, info = step(states, jnp.zeros(ACTION_DIM), keys)
        if np.all(done):
            break
    assert np.all(done) and np.isfinite(reward).all()
    assert np.all(states.book.released)
    np.testing.assert_array_equal(info["outcome"], baseline.CODE["landed"])
    differences = np.asarray(info["landing"][1::2, 0] - info["landing"][::2, 0])
    print("Matched-flight range differences (mm):", differences * 1000)
    assert np.all(differences > 0.001)


def test_actor_receives_no_hidden_object_draw(env):
    episode = env.sample_episode(KEY)
    noise = jnp.zeros(6)
    state, obs = jax.jit(env.reset_from)(episode, noise)
    assert obs.shape == (OBS_DIM,)
    estimate = episode.estimate
    expected = np.r_[estimate.mass / OBJECT_MASS_KG[1], estimate.extents_xyz / OBJECT_SPAN_M[1],
                     estimate.drag_coeff / OBJECT_DRAG_CD[1]]
    np.testing.assert_allclose(obs[-5:], expected, atol=1e-7)

    other = make_object((episode.obj.shape_id + 1) % len(SHAPES), 0.045, 1.5, 0.003, 1.3)
    changed_truth = episode._replace(obj=other)
    np.testing.assert_array_equal(env.observation(state._replace(episode=changed_truth), noise), obs)
    changed_est = ObjectEstimate(jnp.array(0.016), jnp.array([0.019, 0.023, 0.027]), jnp.array(0.8))
    with_new_estimate = env.observation(state._replace(episode=episode._replace(estimate=changed_est)), noise)
    np.testing.assert_array_equal(with_new_estimate[:-5], obs[:-5])
    assert not np.allclose(with_new_estimate[-5:], obs[-5:])


def test_heft_from_simulated_arm_trajectories():
    from sim.heft_estimator import characterize_heft

    masses = [3, 15, 35, 60]
    result = characterize_heft(masses_g=masses)
    assert len(result["rows"]) == 32
    for friction in (False, True):
        for noise in (False, True):
            for method in ("static_hold", "paired_wiggle"):
                rows = [r for r in result["rows"] if r["friction"] == friction and r["noise"] == noise
                        and r["estimate"].method == method]
                assert [r["true_g"] for r in rows] == masses
                assert all(np.isfinite(r["estimate"].mass_g) and r["estimate"].uncertainty_kg >= 0 for r in rows)
            mae = result["mae_g"]["paired_wiggle", friction, noise]
            print(f"Heft MAE friction={friction}, noise={noise}: {mae:.2f} g")
            assert mae < 3.0
    static = result["mae_g"]["static_hold", True, True]
    assert result["mae_g"]["paired_wiggle", True, True] < static


def test_real_audit_missing_directory(tmp_path):
    from experiments.multi_obj.audit_real_throws import audit

    result = audit(tmp_path / "missing")
    assert result["missing"] and result["skipped"] == 0 and result["throws"] == []
    assert result["groups"]["hit"]["n"] == result["groups"]["miss"]["n"] == 0


def test_real_audit_preserves_recorded_trials():
    from experiments.multi_obj.audit_real_throws import DEFAULT_ROOT, audit

    if not DEFAULT_ROOT.is_dir():
        pytest.skip("Step 6 trial logs unavailable")
    paths = sorted(DEFAULT_ROOT.glob("*/trial*.json"))
    fingerprints = {path: hashlib.sha256(path.read_bytes()).digest() for path in paths}
    result = audit(DEFAULT_ROOT)
    assert not result["missing"]
    assert len(result["throws"]) >= 27
    assert result["groups"]["hit"]["n"] == 24 and result["groups"]["miss"]["n"] == 3
    assert len(result["excluded_handoffs"]) == 4
    assert all(r["peak_wrist_rad_s"] > 0 for r in result["throws"])
    both = result["all_groups"]
    assert both["hit"]["n"] + both["miss"]["n"] == len(result["throws"])
    assert all(g["replayed_landings"] > 0 for g in both.values())
    misses = [r for r in result["throws"] if not r["hit"] and r["landing_cm"] is not None]
    assert misses and all(np.isfinite([r["target_cm"], r["landing_cm"], r["landing_error_cm"]]).all() for r in misses)
    assert all(r["landing_error_cm"] == pytest.approx(r["landing_cm"] - r["target_cm"]) for r in misses)
    assert sorted(DEFAULT_ROOT.glob("*/trial*.json")) == paths
    assert {path: hashlib.sha256(path.read_bytes()).digest() for path in paths} == fingerprints


@pytest.mark.skipif(
    not any("cuda" in getattr(d.client, "platform_version", "").lower() for d in jax.devices()),
    reason="MJX Warp requires CUDA",
)
def test_warp_mixed_primitive_throw_steps():
    pytest.importorskip("warp")
    with jax.enable_x64(False):
        warp = MultiObjectThrowMJX(impl="warp", worlds=8)
        draws = _batch(_draws(warp))
        reset = jax.jit(jax.vmap(warp.reset_from, in_axes=(0, None)))
        step = jax.jit(jax.vmap(warp.step, in_axes=(0, None, 0)))
        states, obs = reset(draws, jnp.zeros(6, jnp.float32))
        assert np.isfinite(obs).all()
        keys = jax.random.split(KEY, 8)
        for _ in range(2):
            states, obs, reward, _, _, info = step(states, jnp.zeros(ACTION_DIM, jnp.float32), keys)
            assert np.isfinite(obs).all() and np.isfinite(reward).all()
            assert not info["overflow"].any()
