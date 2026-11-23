"""Action log densities, bootstrapping and optimizer state across multiple resets."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments.multi_obj.ppo_rnn_fast import Engine, gae, scan_actor, train
from sim.pickup_rl import load_actor
import config


class World(NamedTuple):
    obs: jax.Array
    priv: jax.Array
    done_label: jax.Array
    age: jax.Array
    length: jax.Array
    timeout: jax.Array


class Toy:
    def reset(self, key):
        k1, k2 = jax.random.split(key)
        x = jax.random.normal(k1, (42,))
        length = jax.random.randint(k2, (), 2, 6)
        return World(x, x[:8], jnp.float32(0), jnp.int32(0), length, x[0] > 0)

    def step(self, s, action, key):
        age = s.age + 1
        done = age == s.length
        obs = jnp.sin(s.obs + 0.1 * age + action.mean())
        term = done & ~s.timeout
        # True terminal features are deliberately invalid. Their value must never
        # enter the bootstrap, the next GRU step or an optimizer gradient.
        new = World(obs, jnp.where(term, jnp.nan, obs[:8]), (age > 1).astype(float), age, s.length, s.timeout)
        return new, action.sum() + age, done, {"terminated": term, "truncated": done & s.timeout}


def weights():
    return load_actor(config.POLICY_DIR / "rl_pickup" / "sft.npz")


CFG = dict(
    envs=4,
    chunk_steps=16,
    minibatch_episodes=2,
    epochs=2,
    critic_hidden=(12,),
    target_kl=0.0,
    critic_warmup_max=1,
    iterations=3,
    checkpoint_every=1,
)


def equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def finite(tree):
    return all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(tree))


def reference(t, timeout):
    arrays = {k: np.asarray(v) for k, v in t.items()}
    r, v, vn, term, trunc = (arrays[k] for k in ("reward", "value", "next_value", "terminated", "truncated"))
    expected = np.zeros_like(v)
    for world in range(r.shape[1]):
        tail = 0.0
        for k in reversed(range(len(r))):
            end = term[k, world] or trunc[k, world]
            bootstrap = 0.0 if term[k, world] or (trunc[k, world] and not timeout) else vn[k, world]
            tail = r[k, world] - v[k, world] + 0.995 * bootstrap + (0.0 if end else 0.995 * 0.95 * tail)
            expected[k, world] = tail
    return expected


def test_multi_reset_replay_gae_and_optimizers():
    e = Engine(Toy(), weights(), CFG)
    keys = jax.random.split(jax.random.PRNGKey(71), 7)
    carry, params, opt, norm = e.initialize(keys[0])
    carry, first = e.rollout(carry, params, norm, keys[1])
    _, t = e.rollout(carry, params, norm, keys[2])
    assert (np.abs(t["h0"][~carry.reset_before]) > 0).any()
    assert (np.asarray(t["reset_before"]).sum(0) >= 2).all()
    np.testing.assert_array_equal(t["reset_before"][0], first["terminated"][-1] | first["truncated"][-1])
    np.testing.assert_array_equal(t["reset_before"][1:], (t["terminated"] | t["truncated"])[:-1])
    for idx in (jnp.array([0, 2]), jnp.array([1, 3])):
        mb = {k: v[idx] if k == "h0" else v[:, idx] for k, v in t.items()}
        assert e.replay_error(params["pi"], mb)[0] < 1e-5
    _, (anchor, _) = scan_actor(e.sft, carry.h_sft, t["obs"], t["reset_before"])
    np.testing.assert_allclose(anchor, t["sft_mean"], atol=2e-6)
    assert t["terminated"].any() and t["truncated"].any() and (~(t["terminated"] | t["truncated"])[-1]).any()
    err, avg = e.replay_error(params["pi"], t)
    print(f"multi-reset logp max {float(err):.9g} mean {float(avg):.9g}")
    assert avg <= err < 1e-5 and finite(t)
    for bootstrap in (True, False):
        adv, ret = gae(
            t["reward"],
            t["value"],
            jnp.where(t["terminated"], jnp.nan, t["next_value"]),
            t["terminated"],
            t["truncated"],
            0.995,
            0.95,
            bootstrap,
        )
        np.testing.assert_allclose(adv, reference(t, bootstrap), atol=3e-6)
        np.testing.assert_allclose(ret, adv + t["value"])
    warm, wo, _ = e.warmup(params, opt, norm, t, keys[3], 0.001)
    assert equal(params["pi"], warm["pi"]) and equal(opt["pi"], wo["pi"])
    assert not equal(params["critic"], warm["critic"])
    new, no, metrics = e.update(warm, wo, norm, t, keys[4], 0.001, 0.05)
    assert finite((new, no, metrics)) and not equal(new["pi"]["actor"], params["pi"]["actor"])
    assert not equal(new["pi"]["log_std"], params["pi"]["log_std"])
    assert 0 < metrics["updates_done"] < metrics["critic_updates"] == 4
    assert no["critic"].t == wo["critic"].t + 4
    assert no["pi"].t == metrics["updates_done"]


def test_checkpoint_resumes_exact_next_chunk():
    blobs = {}

    def save(blob, iteration, history):
        blobs[iteration] = blob

    p, _, n, hist = train(Toy(), weights(), CFG, seed=13, checkpoint=save, log=lambda _: None)
    pp, _, nn, replay = train(Toy(), None, resume=blobs[2], log=lambda _: None)
    assert equal(p, pp) and equal(n, nn) and hist == replay
    assert [r["phase"] for r in hist] == ["warmup", "ppo", "ppo"]


def test_multi_object_smoke():
    from sim.multi_object_mjx import MultiObjectMJX

    cfg = dict(CFG, chunk_steps=32, epochs=1, minibatch_episodes=4)
    env = MultiObjectMJX(steps=8, worlds=4)
    e = Engine(env, weights(), cfg)
    ki, kr, ku = jax.random.split(jax.random.PRNGKey(37), 3)
    carry, params, opt, norm = e.initialize(ki)
    carry, t = e.rollout(carry, params, norm, kr)
    _, _, metrics = e.update(params, opt, norm, t, ku, 0.0001, 0.05)
    assert finite((t, metrics, carry.worlds.obs))
    max_err, mean_err = e.replay_error(params["pi"], t)
    ages = np.asarray(t["priv"][:, :, 62]) * env.steps
    np.testing.assert_allclose(ages, np.broadcast_to((np.arange(32) % 8)[:, None], (32, 4)))
    assert int(t["truncated"].sum()) == 16
    np.testing.assert_array_equal(t["reset_before"], np.broadcast_to((np.arange(32) % 8 == 0)[:, None], (32, 4)))
    assert carry.worlds.env.step_count.tolist() == [0] * 4
    assert t["reward"].size == 128 and max_err < 1e-5
    print(f"128/128 active; 16 resets; logp max {float(max_err):.9g} mean {float(mean_err):.9g}")
