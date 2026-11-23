"""Step 6: sim/sensor_model.py — numpy vs JAX parity (same draws), and the model's basic behaviour."""

import numpy as np
import pytest

from sim import sensor_model as S

pytestmark = pytest.mark.skipif(not S.PARAMS_PATH.exists(), reason="run experiments.rl_pickup.fit_sensor first")


def _trajectory(n, rng):
    """A ball drifting near / away from the seat, in and out of view, lifted for the second half."""
    t = np.arange(n)
    ball_cup = np.c_[0.08 * np.sin(t / 15), 0.03 * np.cos(t / 11), 0.02 * np.sin(t / 7)].astype(np.float32)
    ball_cam = np.c_[0.02 * np.sin(t / 9), 0.01 * np.cos(t / 13), -0.06 - 0.25 * (np.sin(t / 25) > 0.6)].astype(np.float32)
    lifted = t > n // 2
    ball_cm = np.c_[18 + 3 * np.sin(t / 30), 4 * np.cos(t / 30)].astype(np.float32)
    over = (0.02 + 0.1 * (np.sin(t / 17) > 0)).astype(np.float32)
    return ball_cup, ball_cam, lifted, ball_cm, over


@pytest.mark.parametrize("sev", [0, 1, 2])
def test_numpy_jax_parity(sev):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", False)
    P = S.load_params()
    PJ = {k: jnp.asarray(v) for k, v in P.items()}
    rng = np.random.default_rng(sev)
    n = 200
    traj = _trajectory(n, rng)
    eu, en = rng.random(S.WRIST_EP_U), rng.standard_normal(S.WRIST_EP_N)
    cu, cn = rng.random(S.C920_EP_U), rng.standard_normal(S.C920_EP_N)
    U, N = rng.random((n, S.WRIST_U)), rng.standard_normal((n, S.WRIST_N))
    CU, CN = rng.random((n, S.C920_U)), rng.standard_normal((n, S.C920_N))

    ws, cs = S.wrist_reset(np, P, sev, eu, en), S.c920_reset(np, P, sev, cu, cn)
    out_np = []
    for i in range(n):
        (rel, p), ws = S.wrist_step(np, P, ws, traj[0][i], traj[1][i], bool(traj[2][i]), U[i], N[i])
        c, cs = S.c920_step(np, P, cs, traj[3][i], traj[4][i], CU[i], CN[i])
        out_np.append(np.r_[rel, p, c])

    wstep = jax.jit(lambda s, a, b, l, u, n_: S.wrist_step(jnp, PJ, s, a, b, l, u, n_))
    cstep = jax.jit(lambda s, a, b, u, n_: S.c920_step(jnp, PJ, s, a, b, u, n_))
    ws = S.wrist_reset(jnp, PJ, sev, jnp.asarray(eu, jnp.float32), jnp.asarray(en, jnp.float32))
    cs = S.c920_reset(jnp, PJ, sev, jnp.asarray(cu, jnp.float32), jnp.asarray(cn, jnp.float32))
    out_j = []
    for i in range(n):
        (rel, p), ws = wstep(ws, traj[0][i], traj[1][i], jnp.asarray(traj[2][i]), jnp.asarray(U[i], jnp.float32),
                             jnp.asarray(N[i], jnp.float32))
        c, cs = cstep(cs, traj[3][i], traj[4][i], jnp.asarray(CU[i], jnp.float32), jnp.asarray(CN[i], jnp.float32))
        out_j.append(np.r_[np.asarray(rel), float(p), [float(x) for x in c]])
    np.testing.assert_allclose(np.array(out_np), np.array(out_j), atol=2e-4)


def test_invisible_ball_reads_from_the_bank():
    P = S.load_params()
    s = S.SensorNP(P)
    s.reset(np.random.default_rng(0), sev=0)
    behind = np.array([0.0, 0.0, 0.2])               # behind the camera: never visible
    for _ in range(50):
        (rel, p), _ = s.step(np.zeros(3), behind, False, np.array([18.0, 0.0]), 0.2)
        assert any(np.allclose(rel, b, atol=1e-6) for b in P["bank_rel"][0])


def test_clean_visible_error_is_small_and_moderate_drops_out_more():
    P = S.load_params()
    errs, drops = {}, {}
    for sev in (0, 1):
        s = S.SensorNP(P)
        e, d = [], []
        for ep in range(20):
            s.reset(np.random.default_rng(ep), sev=sev)
            for _ in range(100):
                (rel, p), _ = s.step(np.array([0.0, 0.0, 0.01]), np.array([0.0, 0.0, -0.08]), True,
                                     np.array([18.0, 0.0]), 0.2)
                d.append(p < 0.5)
                if p >= 0.5:
                    e.append(np.linalg.norm(rel - [0, 0, 0.01]))
        errs[sev], drops[sev] = np.median(e), np.mean(d)
    assert errs[0] < 0.012
    assert drops[1] > drops[0] + 0.05
