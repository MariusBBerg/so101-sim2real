"""Step 5 pickup: model, safety screen and env basics (plans/step5_pickup.md)."""

import json

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

import config
from sim.pickup_model import build_pickup_model
from sim.pickup_safety import screen_path, screen_pose
from sim.throw_model import build_model, counts_to_angles

HELD = json.loads((config.DATA_DIR / "pickup_pose_probe" / "held_20261121_151444.json").read_text())


def test_throw_models_unchanged():
    # The pickup additions are opt-in: the throw models keep their geoms and have no explicit pairs.
    coarse = build_model(cup=True, cup_collision="coarse")
    assert (coarse.ngeom, coarse.npair) == (203, 0)
    assert abs(coarse.body_mass[coarse.body("camera_mount").id] - 0.013444) < 1e-6


def test_wrist_cam_mass_and_jaw_cup_contact():
    model = build_pickup_model()
    assert abs(model.body_mass[model.body("camera_mount").id] - 0.030) < 1e-9
    data = mujoco.MjData(model)
    cup, jaw = model.body("throw_cup").id, model.body("moving_jaw_so101_v1").id
    pose = {1: 1381, 2: 2000, 3: 2900, 4: 1250, 5: 2048, 6: 3200}
    first = None
    for count in range(2300, 2000, -2):
        pose[6] = count
        data.qpos[:6] = counts_to_angles(pose, calibrated=True)
        data.qpos[6:9] = [0, 0, -1]
        mujoco.mj_forward(model, data)
        if any({model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]} == {cup, jaw} and c.dist < 0
               for c in data.contact[:data.ncon]):
            first = count
            break
    assert first is not None and abs(first - 2134) <= 20     # real 5a.1: 2134 (sim 2128)


def test_screen_known_poses():
    for p in HELD["poses"]:                                    # ran safely on the real arm, torque-held
        goal = {int(k): v for k, v in p["goal"].items()}
        assert screen_pose(goal, "transit")[0] == []
    scoop = {1: 1381, 2: 2412, 3: 2572, 4: 1490, 5: 2048, 6: 3200}
    assert screen_pose(scoop, "transit")[0]                   # at the table: never a transit pose
    deeper = {**scoop, 2: 2470}
    problems, _ = screen_pose(deeper, "pickup")
    assert any("into the table" in p for p in problems)
    assert screen_pose({**scoop, 6: 2100}, "pickup")[0]      # below the gripper floor
    assert screen_path([deeper], "pickup", start=scoop)


def _full_start(env, reset):
    """A reset with a full start (kind 0); the curriculum draws easy starts too."""
    for i in range(50):
        state, obs = reset(jax.random.PRNGKey(i), 1.0)
        if int(state.episode.kind) == 0:
            return state, obs
    raise AssertionError("no full start in 50 draws")


@pytest.mark.slow
def test_env_contract():
    from sim.pickup_env_mjx import PickupMJX
    env = PickupMJX(impl="jax")
    state, obs = _full_start(env, jax.jit(env.reset))
    assert obs.shape == (47,)
    assert not bool(env.goal_unsafe(state.episode.start))
    state, obs, reward, terminated, truncated, info = jax.jit(env.step)(state, jnp.zeros(6), jax.random.PRNGKey(1))
    assert not bool(terminated) and not bool(info["refused"])
    assert abs(float(state.data.xpos[env.ball_body][2]) - 0.02) < 0.002   # the ball rests on the table


@pytest.mark.slow
def test_env_success_and_upside_down():
    from mujoco import mjx
    from sim.pickup_env_mjx import CODE, PickupMJX
    env = PickupMJX(impl="jax")
    state, _ = _full_start(env, jax.jit(env.reset))
    d = state.data
    rot = d.xmat[env.cup_body]
    seat = d.xpos[env.cup_body] + rot @ env.rest
    qpos = d.qpos.at[env.ball_q:env.ball_q + 3].set(seat + jnp.array([0, 0, 0.002]))
    d = mjx.forward(env.episode_model(state.episode), d.replace(qpos=qpos, qvel=jnp.zeros_like(d.qvel)))
    # An upside-down cup with the ball at its seat point (in the cup's own frame) is not "in the cup": only the
    # tilt gate can reject this (an upside-down cup placed over a ball on the table).
    down = rot @ jnp.diag(jnp.array([1.0, -1.0, -1.0]))
    flipped = d.replace(xmat=d.xmat.at[env.cup_body].set(down),
                        xpos=d.xpos.at[env.ball_body].set(d.xpos[env.cup_body] + down @ env.rest))
    assert not bool(env.ball_in_cup(flipped)[0])
    assert bool(env.ball_in_cup(d.replace(xpos=d.xpos.at[env.ball_body].set(seat)))[0])
    state = state._replace(data=d)
    step = jax.jit(env.step)
    for i in range(12):                      # ball seated, cup level ~9 cm up, jaw goal 3200: success after 10 steps
        state, _, reward, terminated, _, info = step(state, jnp.zeros(6), jax.random.PRNGKey(i))
        if bool(terminated):
            break
    assert int(info["outcome"]) == CODE["success"]
