"""Step 5c.2: the dual-camera renderer for the visual pickup student (plans/step5_pickup.md). Rendering only.

PickupScene = Step 4b's VisionScene (C920 pose / FOV, table, colours, clutter, lights, bowl; sim/vision_scene.py)
built on the PICKUP model (sim/pickup_model.py: the real wrist camera, the cup), with simplified visual meshes
(sim/render_meshes.py: 2.1x fewer triangles, silhouettes unchanged, 1.55x faster with shadows), plus the wrist
camera (sim/wrist_camera.py: pose candidate + per-scene jitter, housing hidden in its view only).

The physics runs elsewhere (the pickup env / teacher); set_state() copies its qpos here (same layout: 6 arm joints +
the ball's free joint) and render_pair() returns (C920 RGB, wrist RGB). This model is never stepped, so the
simplified meshes cannot change any physics.

The wrist frame is the sim twin of the REAL frame AFTER undistortion (so101/cameras.load_undistortion: a centred
pinhole, fovy 43.1 deg at 640x480). Not here (image space, in the dataset code): the zip-tie heads (rigid to the
wrist camera, always in the same image region), glare blobs, sensor noise, blur, colour / exposure jitter.
"""

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

import config
from sim.pickup_model import pickup_spec
from sim.render_meshes import simplify_visual_meshes
from sim.throw_frame import to_ruler
from sim.vision_scene import BOWL_ANGLE_DEG, BOWL_LINE_CM, VisionScene
from sim.wrist_camera import HOUSING_GROUP, WRIST_CAMERA, hide_housing, set_wrist_camera

# Wrist camera randomization around WRIST_CAMERA (per randomize()): the hand-eye methods agree within ~1 mm / ~1 deg;
# the jitter is wider for the strap-on mount moving between sessions (user: +-3-5 mm, +-2-3 deg).
WRIST_POS_JITTER_M = 0.004
WRIST_ROT_JITTER_DEG = 3.0
WRIST_FOVY_JITTER_DEG = 1.0
BOWL_CLEAR_CM = 18.0               # the bowl is redrawn until its centre is this far (xy) from the ball, the gripper and
                                   # the wrist camera (bowl half-width ~6-7 cm; a first rule checked only the ball and
                                   # put the wrist camera inside the bowl, 2026-11-22)
BALL_GREY = (0.78, 1.0)            # the taped ball: near-white, slightly tinted
NEAR_CLIP_M, FAR_CLIP_M = 0.01, 50.0


class PickupScene(VisionScene):
    def __init__(self, seed=0, c920_size=(640, 360), wrist_size=(640, 480), wrist_camera=None, clutter=12):
        spec = pickup_spec(cup_collision="coarse")
        self.mesh_report = simplify_visual_meshes(spec)
        super().__init__(seed=seed, width=c920_size[0], height=c920_size[1], clutter=clutter, spec=spec)
        m = self.model
        # Clip planes in metres: MuJoCo scales them by the model's extent, which VisionScene's room makes ~15 m, so
        # the default near plane was 14.8 cm and clipped the whole rig and ball out of the wrist view (seen, 2026-11-22).
        m.vis.map.znear = NEAR_CLIP_M / m.stat.extent
        m.vis.map.zfar = FAR_CLIP_M / m.stat.extent
        self.wrist_nominal = dict(wrist_camera or WRIST_CAMERA)
        set_wrist_camera(m, self.wrist_nominal)
        self.wrist_option = hide_housing(m)            # the wrist camera does not see its own housing
        self.c920_option = mujoco.MjvOption()          # the C920 does (VisionScene randomizes how the mount looks)
        self.c920_option.geomgroup[HOUSING_GROUP] = 1
        self.wrist_cam = m.camera("wrist_cam").id
        self.wrist_renderer = mujoco.Renderer(m, wrist_size[1], wrist_size[0])
        self.ball_geom = m.geom("ball").id
        self.nq_state = self.ball_q + 7                # arm joints + the ball's free joint

    def set_state(self, qpos):
        """The physics state (qpos of sim/pickup_model, at least arm + ball) -> this scene."""
        d = self.data
        d.qpos[:self.nq_state] = np.asarray(qpos)[:self.nq_state]
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_camlight(self.model, d)

    def randomize(self, rng):
        """VisionScene's draw (C920, colours, table, clutter, lights; the bowl kept clear of the ball), then the wrist
        camera's jitter and the ball's colour. Call AFTER set_state(): the C920 draw keeps the arm in frame for the
        current pose. Returns VisionScene's (bowl cm or None, camera cm, look cm, roll, fov)."""
        m, d = self.model, self.data
        bowl, cam, look, roll, fov = super().randomize(rng)
        keep_clear = [self._cm(self.data.qpos[self.ball_q:self.ball_q + 2]), self._cm(d.xpos[self.gripper][:2]),
                      self._cm(d.cam_xpos[self.wrist_cam][:2])]
        while bowl is not None and min(math.hypot(bowl[0] - x, bowl[1] - y) for x, y in keep_clear) < BOWL_CLEAR_CM:
            line, angle = rng.uniform(*BOWL_LINE_CM), math.radians(rng.uniform(*BOWL_ANGLE_DEG))
            d_axis = 2.616                             # as VisionScene.randomize: the bowl line through the pan axis
            bowl = ((line + d_axis) * math.cos(angle) - d_axis, (line + d_axis) * math.sin(angle))
        self.place_bowl(bowl, rng.uniform(-45, 45), rng.uniform(1.5, 4.0))
        nominal = self.wrist_nominal
        rotation = R.from_rotvec(np.radians(rng.normal(size=3) * WRIST_ROT_JITTER_DEG / math.sqrt(3)))
        quat = (R.from_quat(np.roll(nominal["quat"], -1)) * rotation).as_quat()
        set_wrist_camera(m, {"pos": np.asarray(nominal["pos"]) + rng.normal(size=3) * WRIST_POS_JITTER_M / math.sqrt(3),
                             "quat": np.roll(quat, 1), "fovy": nominal["fovy"] + rng.uniform(-1, 1) * WRIST_FOVY_JITTER_DEG})
        grey = rng.uniform(*BALL_GREY)
        m.geom_rgba[self.ball_geom] = np.r_[np.clip(grey * (1 + rng.uniform(-0.04, 0.04, 3)), 0, 1), 1]
        m.geom_matid[self.ball_geom] = -1
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        return bowl, cam, look, roll, fov

    @staticmethod
    def _cm(world_xy):
        """World (x, y) m -> Step 4's cm frame (x from the base edge, y + = left)."""
        xy = to_ruler(np.asarray(world_xy, float))
        return (xy[0] - config.THROW_F3_EDGE_X) * 100, xy[1] * 100

    def render_pair(self):
        """(C920 RGB uint8, wrist RGB uint8) of the current state and draw."""
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.c920_option)
        c920 = self.renderer.render()
        self.wrist_renderer.update_scene(self.data, camera=self.wrist_cam, scene_option=self.wrist_option)
        return c920, self.wrist_renderer.render()
