"""Step 4a: pan-to-aim geometry, the pinned pan observation and the bowl safety screen."""

import math

import mujoco
import numpy as np
import pytest

import config
from experiments.gpu.numpy_policy import NumpyPolicy
from experiments.throw.bowl_plan import (POLICY, BowlStepCheck, PinnedController, bowl_clearance_whole_arm,
                                         make_env)
from experiments.throw.rl_real_plan import Controller, ruler_x
from sim.arm import MODEL_PATH
from sim.throw_bowl import aim, bowl_xy_cm, pan_axis_behind_edge_cm, policy_target_cm
from sim.throw_frame import ruler_heading, to_ruler
from sim.throw_model import counts_to_angles


@pytest.fixture(scope="module")
def env():
    return make_env()


def test_pan_axis_is_2_6_cm_behind_the_edge():
    assert pan_axis_behind_edge_cm() == pytest.approx(2.616, abs=0.01)


@pytest.mark.parametrize("bowl", [(30.0, 15.0), (30.0, -15.0), (34.0, 0.0), (28.0, 14.0), (28.0, -14.0)])
def test_aimed_pan_points_the_arm_at_the_bowl(env, bowl):
    """In MuJoCo, at the aimed pan count the gripper lies on the line from the pan axis to the bowl
    (+Y = left needs FEWER pan counts)."""
    a = aim(*bowl)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:6] = counts_to_angles({**env.start, 1: a["pan_count"], 6: 3200}, calibrated=True)
    mujoco.mj_kinematics(model, data)
    axis = to_ruler(ruler_heading()[0])
    tip = to_ruler(data.xpos[model.body("gripper").id][:2]) - axis
    target = np.array([bowl[0] / 100 + config.THROW_F3_EDGE_X, bowl[1] / 100]) - axis
    error = math.degrees(math.atan2(tip[1], tip[0]) - math.atan2(target[1], target[0]))
    assert abs(error) < 0.25            # straight pan: the tip is 0.12 deg off the line already
    assert np.sign(a["pan_count"] - config.THROW_STRAIGHT_PAN_COUNT) == -np.sign(bowl[1]) or bowl[1] == 0


@pytest.mark.parametrize("line, angle", [(33.0, 0.0), (31.5, 25.0), (35.5, -27.0)])
def test_aim_and_bowl_xy_are_inverse(line, angle):
    x, y = bowl_xy_cm(line, angle)
    a = aim(x, y)
    assert a["line_cm"] == pytest.approx(line, abs=1e-9)
    assert a["angle_deg"] == pytest.approx(angle, abs=1e-9)


def test_policy_target_refuses_unreachable_distances():
    table = [(31.0, 32), (31.5, 32), (32.0, 33)]
    assert policy_target_cm(31.7, table) == 32
    assert policy_target_cm(31.8, table) == 33
    assert policy_target_cm(32.2, table) == 33
    with pytest.raises(ValueError):
        policy_target_cm(30.7, table)
    with pytest.raises(ValueError):
        policy_target_cm(32.3, table)


def test_pinned_controller_ignores_the_real_pan(env):
    """At a turned pan the pinned controller gives the straight-pan observation and action."""
    policy = NumpyPolicy(POLICY)
    plain, pinned = Controller(env, policy), PinnedController(env, policy)
    counts = dict(env.start)
    turned = {**counts, 1: counts[1] - 300}
    for c in (plain, pinned):
        c.reset(ruler_x(33))
    straight_obs = plain.observation(counts, [0, 0, 0])
    assert np.array_equal(pinned.observation(turned, [0, 0, 0]), straight_obs)
    assert not np.array_equal(plain.observation(turned, [0, 0, 0]), straight_obs)


def test_bowl_check_catches_a_low_arm_over_the_bowl(env):
    """A lowered arm with the bowl right under the gripper fails; the same pose with the bowl
    elsewhere is checked by the table rule only."""
    low = {**env.start, 2: env.start[2] + 900, 6: 3200}   # lift forward: gripper ~9 cm up, 13 cm out
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:6] = counts_to_angles(low, calibrated=True)
    mujoco.mj_kinematics(model, data)
    tip = to_ruler(data.xpos[model.body("gripper").id][:2])
    under = ((tip[0] - config.THROW_F3_EDGE_X) * 100, tip[1] * 100)
    height = data.xpos[model.body("gripper").id][2]
    assert height < config.THROW_BOWL_RIM_M + config.MIN_CLEARANCE_M, "test pose must be low"
    assert BowlStepCheck(env, under, env.start[1]).pose(low) in ("bowl_clearance", "clearance")
    assert bowl_clearance_whole_arm(low, under) < config.THROW_BOWL_RIM_M + config.MIN_CLEARANCE_M
    assert bowl_clearance_whole_arm(low, (under[0], under[1] + 40)) == math.inf
