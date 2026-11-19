"""GPU port stage A: the MJX reach env against the CPU reference env (impl="jax", float64).

Fast: kinematics helpers (gravity load, clearance, table contact) on random poses, and the
numpy policy adapter. Slow (-m slow): closed-loop episodes against the CPU env with the
pre-registered bounds of experiments/gpu/reach_equivalence.py (LAB_NOTES, GPU port stage A).
"""

import mujoco
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")
import jax.numpy as jnp

from sim.clearance import clearance_for
from sim.reach_env import build_model, touches_table


@pytest.fixture(scope="module", autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


@pytest.fixture(scope="module")
def env():
    from sim.reach_env_mjx import ReachMJX
    return ReachMJX("jax")


def test_gravity_clearance_and_table_match_cpu(env):
    model = build_model()   # contacts as in the CPU env, for touches_table
    data = mujoco.MjData(model)
    scratch = mujoco.MjData(model)
    bias = np.empty(model.nv)
    gravity = jax.jit(lambda q: env.gravity_bias(env.kinematics(env.data0, q)))
    lowest = jax.jit(lambda q: env.lowest_gripper(env.kinematics(env.data0, q)))
    touch = jax.jit(lambda q: env.touches_table(env.kinematics(env.data0, q)))
    rng = np.random.default_rng(11)
    touching = 0
    for _ in range(200):
        q = rng.uniform(model.jnt_range[:, 0], model.jnt_range[:, 1])
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        scratch.qpos[:] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        mujoco.mj_rne(model, scratch, 0, bias)
        np.testing.assert_allclose(gravity(q), bias, rtol=0, atol=1e-12)
        assert abs(float(lowest(q)) - clearance_for(model).lowest(data)) < 1e-12
        expected = touches_table(model, data)
        touching += expected
        assert bool(touch(q)) == expected
    assert touching > 20   # the random poses do exercise the table rule


def test_numpy_policy_matches_jax_network(tmp_path):
    from experiments.gpu import numpy_policy, ppo
    params = ppo.init_params(jax.random.PRNGKey(3), 26, 4)
    params["pi"][-1]["w"] = params["pi"][-1]["w"] * 100   # non-trivial output layer
    numpy_policy.save(tmp_path / "p.npz", params)
    policy = numpy_policy.NumpyPolicy(tmp_path / "p.npz")
    obs = np.random.default_rng(0).normal(size=(10, 26)).astype(np.float32)
    expected = np.clip(np.asarray(ppo.mlp(params["pi"], jnp.asarray(obs))), -1, 1)
    for i in range(10):
        np.testing.assert_allclose(policy.predict(obs[i])[0], expected[i], rtol=0, atol=1e-5)


@pytest.mark.slow
def test_closed_loop_matches_cpu_env():
    """A short version of experiments.gpu.reach_equivalence on held-out seeds, same rule."""
    from experiments.gpu import reach_equivalence as eq
    from sim.reach_env_mjx import ReachMJX
    episodes, census = eq.cpu_reference(eq.SEED_SETS["heldout"] + 50, n_policy=4, n_random=6,
                                        safety=eq.SAFETY_ACTIONS[:4])
    rows = eq.compare(episodes, eq.mjx_rollouts(ReachMJX("jax"), episodes))
    checks = eq.verdict(rows)
    print(checks, census)
    assert census["contacts_outside_mjx_pairs"] == 0
    assert census["max_simultaneous_contacts"] < 8   # sim.reach_env_mjx.MAX_CONTACTS
    assert checks["pass"], checks
