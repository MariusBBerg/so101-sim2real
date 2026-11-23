"""Step 6: sim/pickup_rl.py — the GRU actor in torch, numpy and JAX gives the same outputs."""

import numpy as np
import torch

from sim.pickup_rl import OBS_DIM, actor_step, export_torch, torch_actor


def test_torch_numpy_jax_parity():
    import jax.numpy as jnp
    torch.manual_seed(0)
    net = torch_actor()
    with torch.no_grad():
        net.obs_mean.normal_()
        net.obs_std.uniform_(0.5, 2.0)
    obs = torch.randn(2, 30, OBS_DIM)
    with torch.no_grad():
        a_t, d_t, _ = net(obs)
    W = export_torch(net)
    WJ = {k: jnp.asarray(v) for k, v in W.items()}
    h, hj = np.zeros((2, 128), np.float32), jnp.zeros((2, 128))
    for t in range(30):
        a, d, h = actor_step(np, W, h, obs[:, t].numpy())
        aj, dj, hj = actor_step(jnp, WJ, hj, jnp.asarray(obs[:, t].numpy()))
        np.testing.assert_allclose(a, a_t[:, t].numpy(), atol=1e-4)
        np.testing.assert_allclose(d, d_t[:, t].numpy(), atol=1e-4)
        np.testing.assert_allclose(np.asarray(aj), a, atol=1e-4)
        np.testing.assert_allclose(np.asarray(dj), d, atol=1e-4)


def test_numpy_actor_clips_only_at_execution():
    from sim.pickup_rl import ActorNP
    torch.manual_seed(1)
    W = export_torch(torch_actor())
    W["h2_b"][:6] = [5, -5, 0.3, 0, 2, -2]        # push the linear means outside [-1, 1]
    a, done = ActorNP(W).step(np.zeros(OBS_DIM, np.float32))
    raw, _, _ = actor_step(np, W, np.zeros(128, np.float32), np.zeros(OBS_DIM, np.float32))
    assert np.all(np.abs(a) <= 1.0) and np.abs(raw).max() > 1.5
    np.testing.assert_allclose(a, np.clip(raw, -1, 1), atol=1e-6)
    assert 0.0 <= done <= 1.0


def test_mjx_env_constants_match_their_sources():
    import inspect
    from sim import pickup_rl_mjx
    from sim.pickup_e2e import C920_AGE_MAX, V7_START
    from sim.pickup_vision import BALL_X0, BALL_XS, BALL_YS
    assert (BALL_X0, BALL_XS, BALL_YS, C920_AGE_MAX) == (18.0, 12.0, 20.0, 30)
    assert tuple(V7_START) == pickup_rl_mjx.V7_START
    assert "(cx - 18.0) / 12.0, cy / 20.0" in inspect.getsource(pickup_rl_mjx.PickupRLMJX.observe)
