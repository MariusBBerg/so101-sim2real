"""sim/pickup_cpu.py: the plant / encoder split the student's data relies on (user, 2026-11-22): render the PHYSICAL
qpos (hidden lift sag applied), feed the ENCODER angles (sag removed) to the student, so the student trains on the
real arm's camera-vs-encoder offset."""

import math

import mujoco
import numpy as np

from sim.pickup_cpu import PickupCPU
from sim.pickup_scene import PickupScene
from sim.throw_frame import ruler_heading
from sim.vision_scene import cm_to_world


def draw(lift_deg):
    pregrasp_19cm = np.array([1377, 2166, 2263, 2859, 1948, 2600], float)     # session 1's (19, 0) pre-grasp
    return {"start": pregrasp_19cm, "ball_xy": cm_to_world(19.0, 0.0), "lift_offset": math.radians(lift_deg), "jaw_friction": 1.0,
            "ball_slide": 0.6, "ball_roll": 1e-4, "joint_friction": np.ones(6), "acceleration": 1.0,
            "torque_scale": 1.0, "delay_ticks": 0, "ball_bias": np.zeros(2)}


def test_render_the_plant_and_give_the_student_the_encoders():
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    const = {"axis": np.asarray(axis, float), "rot": np.array([[c, s], [-s, c]]), "torque_max": 2.94}
    env = PickupCPU(const, cup="coarse")
    env.reset(draw(4.0), seed=0)
    scene = PickupScene(seed=0, c920_size=(160, 90), wrist_size=(160, 120))
    scene.set_state(env.data.qpos)                       # the physical plant
    cam_rendered = scene.data.cam_xpos[scene.wrist_cam].copy()
    enc = env.encoders()
    assert abs((env.data.qpos[1] - enc[1]) - math.radians(4.0)) < 0.002      # the encoders do not see the sag
    q_enc = env.data.qpos.copy()
    q_enc[:6] = enc
    scene.set_state(q_enc)                               # where the encoders say the arm is
    cam_from_encoders = scene.data.cam_xpos[scene.wrist_cam].copy()
    gap = np.linalg.norm(cam_rendered - cam_from_encoders)
    # 4 deg of lift sag at full reach: ~1.4 cm at the wrist camera (7.6 mm at the folded P2): the size of the
    # session-1 ball offset
    assert gap > 0.01, gap
