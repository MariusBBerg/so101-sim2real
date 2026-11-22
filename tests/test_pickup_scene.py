"""sim/pickup_scene.py: the dual-camera renderer. Each test guards a failure seen while building it (2026-11-22)."""

import json
import math

import mujoco
import numpy as np
import pytest

from sim.pickup_model import pickup_spec
from sim.pickup_scene import BOWL_CLEAR_CM, PickupScene
from sim.throw_model import BALL_RADIUS, counts_to_angles
from sim.vision_scene import cm_to_world
from sim.wrist_camera import ball_visibility

SESSION = json.load(open("data/pickup_session1/20261122_094150/session.json"))


@pytest.fixture(scope="module")
def scene():
    return PickupScene(seed=2, c920_size=(320, 180), wrist_size=(320, 240))


def pregrasp_state(scene, mark):
    q = np.zeros(scene.nq_state)
    q[:6] = counts_to_angles({int(k): float(v) for k, v in mark["pregrasp"].items()}, calibrated=True)
    xy = cm_to_world(*mark["mark_cm"])
    q[scene.ball_q:scene.ball_q + 7] = [xy[0], xy[1], BALL_RADIUS, 1, 0, 0, 0]
    return q


def test_state_layout_matches_the_physics_model(scene):
    physics = pickup_spec(cup_collision="coarse").compile()
    for j in range(7):                                 # 6 arm joints + the ball's free joint
        assert scene.model.joint(j).name == physics.joint(j).name
        assert scene.model.jnt_qposadr[j] == physics.jnt_qposadr[j]
    assert scene.nq_state == physics.jnt_qposadr[6] + 7


def test_ball_visible_in_the_wrist_view_at_the_pregrasp(scene):
    """Near clip (was 14.8 cm: rig and ball clipped away) and the hidden housing (it covered the view)."""
    seg = mujoco.Renderer(scene.model, 240, 320)
    seg.enable_segmentation_rendering()
    for mark in SESSION["marks"][:2]:
        scene.set_state(pregrasp_state(scene, mark))
        shown, in_frame = ball_visibility(scene.model, scene.data, seg, scene.ball_geom, BALL_RADIUS)
        assert shown > 0.5 and in_frame > 0.5, mark["name"]
    seg.close()


def test_bowl_stays_clear_of_ball_gripper_and_wrist_camera(scene):
    """A first rule checked only the ball and put the wrist camera inside the bowl."""
    rng = np.random.default_rng(0)
    for k in range(25):
        scene.set_state(pregrasp_state(scene, SESSION["marks"][k % 3]))
        bowl = scene.randomize(rng)[0]
        if bowl is None:
            continue
        d = scene.data
        for xy in (d.qpos[scene.ball_q:scene.ball_q + 2], d.xpos[scene.gripper][:2], d.cam_xpos[scene.wrist_cam][:2]):
            x, y = scene._cm(xy)
            assert math.hypot(bowl[0] - x, bowl[1] - y) >= BOWL_CLEAR_CM - 1.0     # camera jitter: mm


def test_render_pair_shapes(scene):
    scene.set_state(pregrasp_state(scene, SESSION["marks"][0]))
    scene.randomize(np.random.default_rng(1))
    c920, wrist = scene.render_pair()
    assert c920.shape == (180, 320, 3) and wrist.shape == (240, 320, 3)
    assert wrist.std() > 5                             # not one flat colour (the camera inside the bowl was all red)
