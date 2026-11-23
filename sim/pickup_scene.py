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
from sim.pickup_model import ball_rest_in_cup, pickup_spec
from sim.throw_cup import CUP_BODY
from sim.render_meshes import simplify_visual_meshes
from sim.throw_frame import ruler_heading, to_ruler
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
# Step 6 wrist.pt v3 (LAB_NOTES Step 6, wrist v3): bright uniform panels behind the lift, as the real white monitor
# page and the bright beige wall that blinded wrist.pt v2 (sessions 1, 3, 5). Off unless bright_backdrop_p > 0.
BACKDROP_WALL_HALF = ((0.40, 0.90), (0.30, 0.60))       # half width, half height (m)
BACKDROP_SCREEN_HALF = ((0.22, 0.35), (0.13, 0.22))
BACKDROP_R_M = (0.40, 1.20)                             # distance from the pan axis
BACKDROP_Z_M = (0.05, 0.55)                             # centre height above the table
BACKDROP_EMISSION = (0.3, 1.6)                          # >~0.6 renders blown out, like the real page / wall
BACKDROP_TRIES = 30
BACKDROP_IN_VIEW_P = 0.7                                # the wall panel on the wrist camera's line of sight (behind
BACKDROP_VIEW_DIST_M = (0.25, 1.00)                     # the cup's seat), when the camera does not look steeply down


class PickupScene(VisionScene):
    def __init__(self, seed=0, c920_size=(640, 360), wrist_size=(640, 480), wrist_camera=None, clutter=12,
                 bright_backdrop_p=0.0):
        spec = pickup_spec(cup_collision="coarse")
        self.mesh_report = simplify_visual_meshes(spec)
        self.bright_backdrop_p = bright_backdrop_p
        for name in ("backdrop_wall", "backdrop_screen"):           # parked below the floor unless drawn
            spec.add_material(name=f"{name}_mat", rgba=[1, 1, 1, 1])
            body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -10])
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.5, 0.4], material=f"{name}_mat",
                          contype=0, conaffinity=0)
        super().__init__(seed=seed, width=c920_size[0], height=c920_size[1], clutter=clutter, spec=spec)
        m = self.model
        self._rest = ball_rest_in_cup()
        self.backdrops = [(m.body_mocapid[m.body(n).id], m.geom(n).id, m.material(f"{n}_mat").id, half)
                          for n, half in (("backdrop_wall", BACKDROP_WALL_HALF), ("backdrop_screen", BACKDROP_SCREEN_HALF))]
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
        self._place_backdrops(rng)
        return bowl, cam, look, roll, fov

    def _place_backdrops(self, rng):
        """With probability bright_backdrop_p: one or both bright uniform panels (beige / white, emissive) around the
        arm, facing the pan axis. A draw that would hide the arm from the C920 (the panel's centre in the C920 frame
        and nearer to the camera than the arm's base) is rejected, so the C920 labels stay valid."""
        m, d = self.model, self.data
        for mocap, geom, mat, _ in self.backdrops:
            d.mocap_pos[mocap] = [0, 0, -10]
        if self.bright_backdrop_p <= 0 or rng.random() >= self.bright_backdrop_p:
            mujoco.mj_kinematics(m, d)
            return
        axis = np.asarray(ruler_heading()[0], float)
        cam = d.cam_xpos[self.cam].copy()
        base_dist = float(np.linalg.norm(d.xpos[self.base_body] - cam))
        which = [0, 1] if rng.random() < 0.4 else [int(rng.integers(0, 2))]
        # The line from the wrist camera through the cup's seat point (where a seated ball sits; the same for an
        # empty cup, so empty-cup frames get the same backdrops as seated ones).
        w_pos = d.cam_xpos[self.wrist_cam].copy()
        cup = m.body(CUP_BODY).id
        seat = d.xpos[cup] + d.xmat[cup].reshape(3, 3) @ self._rest
        w_dir = (seat - w_pos) / max(np.linalg.norm(seat - w_pos), 1e-6)
        for i in which:
            mocap, geom, mat, (hw, hh) = self.backdrops[i]
            in_view = i == 0 and rng.random() < BACKDROP_IN_VIEW_P
            for _ in range(BACKDROP_TRIES):
                if in_view:                     # behind the cup, as the real monitor page / beige wall
                    # A vertical wall beyond the cup along the camera's horizontal heading, from table height up
                    # past the cup (the camera sits above the cup, so the seat ray itself points into the table).
                    h = np.r_[w_dir[:2], 0.0]
                    h /= max(np.linalg.norm(h), 1e-6)
                    side = np.r_[-h[1], h[0], 0.0]
                    centre = (seat + h * rng.uniform(*BACKDROP_VIEW_DIST_M) + side * rng.normal(0, 0.06))
                    centre[2] = max(seat[2] + rng.uniform(-0.05, 0.20), 0.05)
                    a = math.atan2(h[1], h[0]) + math.pi
                else:
                    a = rng.uniform(-math.pi, math.pi)
                    r = rng.uniform(*BACKDROP_R_M)
                    centre = np.r_[axis + r * np.array([math.cos(a), math.sin(a)]), rng.uniform(*BACKDROP_Z_M)]
                if not (self.in_frame(centre) and np.linalg.norm(centre - cam) < base_dist):
                    break
            else:
                continue
            m.geom_size[geom] = [0.004, rng.uniform(*hw), rng.uniform(*hh)]
            d.mocap_pos[mocap] = centre
            yaw = a + rng.uniform(-0.3, 0.3)                    # roughly facing the arm
            d.mocap_quat[mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            v = rng.uniform(0.85, 1.0)
            m.mat_rgba[mat] = [v, v * rng.uniform(0.90, 1.0), v * rng.uniform(0.78, 0.97), 1]   # white to beige
            m.mat_emission[mat] = rng.uniform(*BACKDROP_EMISSION)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)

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
