"""Dual-camera scene for the four fixed-topology Step 7 pickup objects."""

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim.multi_object_model import NAMES, TYPES, properties
from sim.pickup_model import ball_rest_in_cup, pickup_spec
from sim.pickup_scene import (
    BACKDROP_EMISSION,
    BACKDROP_SCREEN_HALF,
    BACKDROP_WALL_HALF,
    BOWL_CLEAR_CM,
    FAR_CLIP_M,
    NEAR_CLIP_M,
    WRIST_FOVY_JITTER_DEG,
    WRIST_POS_JITTER_M,
    WRIST_ROT_JITTER_DEG,
    PickupScene,
)
from sim.render_meshes import simplify_visual_meshes
from sim.throw_cup import CUP_BODY
from sim.vision_scene import VisionScene, _add_texture_material, _noise_texture, cm_to_world
from sim.wrist_camera import HOUSING_GROUP, WRIST_CAMERA, hide_housing, set_wrist_camera

PARKED_POS = (0.0, 0.0, -10.0)
PARKED_FREE_JOINT = (*PARKED_POS, 1.0, 0.0, 0.0, 0.0)
OBJECT_SURFACES = ("solid", "wood", "stripe", "checker")
CUP_CLEARANCE_M = 0.09
GEOM_TYPE = mujoco.mjtObj.mjOBJ_GEOM.value


def _add_object_materials(spec, rng):
    spec.add_material(name="object_solid")
    _add_texture_material(
        spec, "object_wood", _noise_texture(rng, 64, [0.84] * 3, [0.08] * 3, "wood"), [1, 1]
    )
    y, x = np.indices((64, 64))
    for name, pattern in (("stripe", y // 8 % 2), ("checker", (x // 16 + y // 16) % 2)):
        shade = 255 - pattern * int(rng.integers(45, 150))
        rgb = np.repeat(shade[:, :, None], 3, axis=2).astype(np.uint8)
        material = _add_texture_material(spec, f"object_{name}", rgb, [1, 1])
        material.texuniform = False


def _object_color(rng, surface):
    if surface == "wood":
        return rng.uniform(0.42, 0.95) * np.array([1.0, rng.uniform(0.62, 0.86), rng.uniform(0.34, 0.68)])
    palette = rng.integers(4)
    if palette == 0:  # near-white tape or plastic
        return rng.uniform(0.78, 1.0, 3)
    if palette == 1:  # dark matte
        return rng.uniform(0.025, 0.23, 3)
    if palette == 2:  # saturated colors, including primary colors
        rgb = rng.uniform(0.015, 0.40, 3)
        rgb[rng.integers(3)] = rng.uniform(0.72, 1.0)
        return rgb
    return rng.uniform(0.025, 1.0, 3)


class MultiObjectScene(PickupScene):
    """Render a copied MultiObjectMJX state at calibrated C920 and wrist camera poses."""

    def __init__(self, seed=0, c920_size=(640, 360), wrist_size=(640, 480), wrist_camera=None, clutter=12,
                 bright_backdrop_p=0.0):
        spec = pickup_spec(cup_collision="coarse")
        self.mesh_report = simplify_visual_meshes(spec)
        for name, geom_type in zip(NAMES[1:], TYPES[1:]):
            body = spec.worldbody.add_body(name=name, pos=PARKED_POS)
            body.add_freejoint(name=name)
            body.add_geom(name=name, type=geom_type, size=[0.014, 0.018, 0.014], contype=0, conaffinity=0)
        _add_object_materials(spec, np.random.default_rng(seed))
        for name in ("backdrop_wall", "backdrop_screen"):
            spec.add_material(name=f"{name}_mat", rgba=[1, 1, 1, 1])
            body = spec.worldbody.add_body(name=name, mocap=True, pos=PARKED_POS)
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.5, 0.4],
                          material=f"{name}_mat", contype=0, conaffinity=0)
        # Dark monitor / bookshelf / room-clutter panel behind lifted cups (models dark screens & desk clutter
        # seen directly behind the empty cup lip in real Step 6 frames without counting as a bright backdrop).
        dark_tex = _noise_texture(np.random.default_rng(seed + 7919), 64, [0.35, 0.35, 0.38], [0.22, 0.22, 0.22], "cloth")
        _add_texture_material(spec, "backdrop_dark_mat", dark_tex, [2, 2])
        dark_body = spec.worldbody.add_body(name="backdrop_dark", mocap=True, pos=PARKED_POS)
        dark_body.add_geom(name="backdrop_dark", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.28, 0.18],
                           material="backdrop_dark_mat", contype=0, conaffinity=0)

        width, height = c920_size
        VisionScene.__init__(self, seed=seed, width=width, height=height, clutter=clutter, spec=spec)
        m = self.model
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, wrist_size[0])
        m.vis.global_.offheight = max(m.vis.global_.offheight, wrist_size[1])
        self.object_qpos_adrs = np.array([m.jnt_qposadr[m.joint(name).id] for name in NAMES])
        self.object_geoms = np.array([m.geom(name).id for name in NAMES])
        self.object_materials = {surface: m.material(f"object_{surface}").id for surface in OBJECT_SURFACES}
        self.ball_geom = int(self.object_geoms[0])
        self.nq_state = m.nq
        self.active_shape_id = None
        self.object_radius = 0.0
        self.cup_body = m.body(CUP_BODY).id
        self._rest = ball_rest_in_cup()
        self.room_materials = [m.material(f"wall_tex{k}").id for k in range(4)]
        self.distractors = [
            (m.body_mocapid[m.body(name).id], m.geom(name).id)
            for name in (*self.clutter, *self.cables, "laptop")
        ]
        self.bright_backdrop_p = bright_backdrop_p
        self.bright_backdrop = False
        self.backdrops = [
            (m.body_mocapid[m.body(name).id], m.geom(name).id, m.material(f"{name}_mat").id, half)
            for name, half in (("backdrop_wall", BACKDROP_WALL_HALF), ("backdrop_screen", BACKDROP_SCREEN_HALF))
        ]
        self.dark_backdrop = (
            m.body_mocapid[m.body("backdrop_dark").id],
            m.geom("backdrop_dark").id,
            m.material("backdrop_dark_mat").id,
        )
        m.vis.map.znear = NEAR_CLIP_M / m.stat.extent
        m.vis.map.zfar = FAR_CLIP_M / m.stat.extent
        self.wrist_nominal = dict(wrist_camera or WRIST_CAMERA)
        set_wrist_camera(m, self.wrist_nominal)
        self.wrist_option = hide_housing(m)
        self.c920_option = mujoco.MjvOption()
        self.c920_option.geomgroup[HOUSING_GROUP] = 1
        self.wrist_cam = m.camera("wrist_cam").id
        self.wrist_renderer = mujoco.Renderer(m, wrist_size[1], wrist_size[0])
        self.set_state(m.qpos0, None, present=False)

    def close(self):
        self.wrist_renderer.close()
        self.renderer.close()

    def set_state(self, qpos, obj, present=True):
        """Copy the arm and selected free joint from a full MultiObjectMJX qpos."""
        m, d = self.model, self.data
        qpos = np.asarray(qpos).copy()
        self.active_shape_id = int(obj.shape_id) if present else None
        self.object_radius = float(obj.bounding_radius) if present else 0.0
        d.qpos[:6] = qpos[:6]
        for parked in self.object_qpos_adrs:
            d.qpos[parked:parked + 7] = PARKED_FREE_JOINT
        if present:
            shape = self.active_shape_id
            address = self.object_qpos_adrs[shape]
            geom = self.object_geoms[shape]
            size, _, _ = properties(obj)
            m.geom_size[geom] = np.asarray(size)
            m.geom_rbound[geom] = self.object_radius
            d.qpos[address:address + 7] = qpos[address:address + 7]
        self._update_pose()

    def _update_pose(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def randomize(self, rng, bright_backdrop=None):
        """Randomize appearance for the current pose, optionally forcing the backdrop draw."""
        m, d = self.model, self.data
        bowl, cam, look, roll, fov = VisionScene.randomize(self, rng)

        nominal = self.wrist_nominal
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rotation = Rotation.from_rotvec(axis * math.radians(rng.uniform(0, WRIST_ROT_JITTER_DEG)))
        quat = (Rotation.from_quat(np.roll(nominal["quat"], -1)) * rotation).as_quat()
        offset = rng.normal(size=3)
        offset *= WRIST_POS_JITTER_M * np.cbrt(rng.random()) / np.linalg.norm(offset)
        set_wrist_camera(m, {
            "pos": np.asarray(nominal["pos"]) + offset,
            "quat": np.roll(quat, 1),
            "fovy": nominal["fovy"] + rng.uniform(-WRIST_FOVY_JITTER_DEG, WRIST_FOVY_JITTER_DEG),
        })
        # Draw the same appearance variables for positives and negatives.
        surface = str(rng.choice(OBJECT_SURFACES, p=[0.65, 0.17, 0.09, 0.09]))
        rgb = _object_color(rng, surface)
        mat = self.object_materials[surface]
        m.mat_rgba[mat] = np.r_[rgb, 1]
        m.mat_specular[mat] = rng.uniform(0.02, 0.40)
        m.mat_shininess[mat] = rng.uniform(0.08, 0.55)
        if self.active_shape_id is not None:
            geom = self.object_geoms[self.active_shape_id]
            m.geom_rgba[geom] = [0.5, 0.5, 0.5, 1.0]  # MuJoCo's default RGBA delegates to the material
            m.geom_matid[geom] = mat
        m.mat_rgba[self.room_materials, :3] = rng.uniform(0.55, 1.0, (len(self.room_materials), 3))

        self._update_pose()
        cup = d.xpos[self.cup_body] + d.xmat[self.cup_body].reshape(3, 3) @ self._rest
        self._clear_distractors(cup)
        if bowl is not None:
            bowl_world = cm_to_world(*bowl)
            bowl_exclusion = (cup[:2], d.xpos[self.gripper, :2], d.cam_xpos[self.wrist_cam, :2])
            if any(np.linalg.norm(bowl_world - p) < BOWL_CLEAR_CM / 100 for p in bowl_exclusion):
                bowl = None
            if self.active_shape_id is not None:
                xyz = d.geom_xpos[self.object_geoms[self.active_shape_id]]
                if np.linalg.norm(bowl_world - xyz[:2]) < BOWL_CLEAR_CM / 100 + self.object_radius:
                    bowl = None
        self.place_bowl(bowl, rng.uniform(-45, 45), rng.uniform(1.5, 4.0))
        if bright_backdrop is None:
            bright_backdrop = rng.random() < self.bright_backdrop_p
        self.bright_backdrop = bool(bright_backdrop)
        self._place_bright_backdrop(rng, cup)
        self._place_dark_backdrop(rng, cup)
        self._update_pose()
        return bowl, cam, look, roll, fov

    def _clear_distractors(self, cup):
        m, d = self.model, self.data
        points = [(cup[:2], CUP_CLEARANCE_M)]
        if self.active_shape_id is not None:
            pos = d.geom_xpos[self.object_geoms[self.active_shape_id]]
            points.append((pos[:2], self.object_radius + 0.02))
        for mocap, geom in self.distractors:
            xy = d.mocap_pos[mocap, :2]
            if any(np.linalg.norm(xy - centre) < radius + m.geom_rbound[geom] for centre, radius in points):
                d.mocap_pos[mocap] = PARKED_POS

    def _place_bright_backdrop(self, rng, cup):
        """Place a wall or screen beyond the seat, along the wrist camera's heading."""
        m, d = self.model, self.data
        for mocap, _, _, _ in self.backdrops:
            d.mocap_pos[mocap] = PARKED_POS
        if not self.bright_backdrop:
            return
        eye = d.cam_xpos[self.wrist_cam]
        forward = -d.cam_xmat[self.wrist_cam].reshape(3, 3)[:, 2]
        heading = forward[:2] / max(np.linalg.norm(forward[:2]), 1e-8)
        side = np.array([-heading[1], heading[0]])
        screen = rng.random() < 0.4
        mocap, geom, mat, (hw, hh) = self.backdrops[int(screen)]
        half_height = rng.uniform(*hh)
        half_width = rng.uniform(*hw)
        thickness = 0.004
        # Aim through the wrist image centre, using the first position that
        # leaves all C920 sightlines to the robot and cup clear.
        protected = np.array([d.xpos[self.base_body], d.xpos[self.gripper], cup])
        camera = d.cam_xpos[self.cam]
        rays = protected - camera
        ray_dot = rays[:, :2] @ heading
        offset = rng.uniform(-0.06, 0.06)
        for distance in rng.uniform(0.57, 0.96, 12):
            centre = eye + forward * distance + np.r_[side * offset, 0.0]
            centre[2] = max(half_height, centre[2])
            delta = centre - camera
            t = np.divide(delta[:2] @ heading, ray_dot, out=np.full(3, np.inf), where=abs(ray_dot) > 1e-8)
            crossing = (t > 0) & (t < 1.05)
            hit = camera + t[crossing, None] * rays[crossing] - centre
            if not np.any((abs(hit[:, :2] @ side) < half_width + 0.07) & (abs(hit[:, 2]) < half_height + 0.07)):
                break
        else:
            self.bright_backdrop = False
            return
        d.mocap_pos[mocap] = centre
        yaw = math.atan2(heading[1], heading[0])
        d.mocap_quat[mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        m.geom_size[geom] = [thickness, half_width, half_height]
        white = rng.uniform(0.87, 1.0)
        tint = np.ones(3) if screen else np.array([1.0, rng.uniform(0.88, 0.99), rng.uniform(0.77, 0.96)])
        m.mat_rgba[mat] = np.r_[white * tint, 1]
        m.mat_emission[mat] = rng.uniform(*BACKDROP_EMISSION)

    def _place_dark_backdrop(self, rng, cup):
        """Optionally place a dark monitor / shelf panel behind the cup (lower/side if a bright backdrop is active)."""
        m, d = self.model, self.data
        mocap, geom, mat = self.dark_backdrop
        d.mocap_pos[mocap] = PARKED_POS
        if rng.random() >= 0.55:
            return
        eye = d.cam_xpos[self.wrist_cam]
        forward = -d.cam_xmat[self.wrist_cam].reshape(3, 3)[:, 2]
        if forward[2] < -0.55:  # looking steeply down at table
            return
        heading = forward[:2] / max(np.linalg.norm(forward[:2]), 1e-8)
        side = np.array([-heading[1], heading[0]])
        half_width = rng.uniform(0.14, 0.34)
        half_height = rng.uniform(0.08, 0.22)
        thickness = 0.006
        protected = np.array([d.xpos[self.base_body], d.xpos[self.gripper], cup])
        camera = d.cam_xpos[self.cam]
        rays = protected - camera
        ray_dot = rays[:, :2] @ heading
        # When a bright wall/screen is active, offset the dark monitor lower/sideways so the bright backdrop stays visible.
        lat = rng.uniform(-0.18, 0.18)
        z_bias = rng.uniform(-0.18, -0.04) if self.bright_backdrop else rng.uniform(-0.14, 0.12)
        for distance in rng.uniform(0.28, 0.54, 8):
            centre = eye + forward * distance + np.r_[side * lat, z_bias]
            centre[2] = max(half_height * 0.5, centre[2])
            delta = centre - camera
            t = np.divide(delta[:2] @ heading, ray_dot, out=np.full(3, np.inf), where=abs(ray_dot) > 1e-8)
            crossing = (t > 0) & (t < 1.05)
            hit = camera + t[crossing, None] * rays[crossing] - centre
            if not np.any((abs(hit[:, :2] @ side) < half_width + 0.07) & (abs(hit[:, 2]) < half_height + 0.07)):
                break
        else:
            return
        d.mocap_pos[mocap] = centre
        yaw = math.atan2(heading[1], heading[0]) + rng.uniform(-0.35, 0.35)
        d.mocap_quat[mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        m.geom_size[geom] = [thickness, half_width, half_height]
        # Dark monitor bezel/screen, brown bookshelf, or muted dark wall furniture.
        palette = int(rng.integers(3))
        if palette == 0:
            rgb = rng.uniform(0.02, 0.14, 3)  # black / dark charcoal monitor
        elif palette == 1:
            rgb = rng.uniform(0.12, 0.35) * np.array([1.0, rng.uniform(0.55, 0.80), rng.uniform(0.30, 0.55)])  # wood/shelf
        else:
            rgb = rng.uniform(0.06, 0.28, 3)  # dark room clutter
        m.mat_rgba[mat] = np.r_[rgb, 1]
        m.mat_emission[mat] = rng.uniform(0.0, 0.08)

    def wrist_backdrop_mask(self, segs_renderer):
        """Return the rendered wrist wall and screen pixels using a segmentation renderer."""
        segs_renderer.update_scene(self.data, camera=self.wrist_cam, scene_option=self.wrist_option)
        segs = segs_renderer.render()
        panels = [geom for _, geom, _, _ in self.backdrops]
        return np.isin(segs[:, :, 0], panels) & (segs[:, :, 1] == GEOM_TYPE)

    def object_visibility(self, segs_renderer, cam_name, active_shape_id):
        """Visible pixels / full silhouette pixels of the active geom, in [0, 1].

        The renderer must have segmentation enabled. The denominator includes
        the silhouette beyond the frame edges at the same projected pixel scale.
        """
        if active_shape_id is None or active_shape_id != self.active_shape_id:
            return 0.0
        geom = self.object_geoms[int(active_shape_id)]
        cam_id = self.model.camera(cam_name).id if isinstance(cam_name, str) else cam_name
        option = self.wrist_option if cam_id == self.wrist_cam else self.c920_option
        segs_renderer.update_scene(self.data, camera=cam_id, scene_option=option)
        visible = self._count_geom_pixels(segs_renderer, geom)
        if not visible:
            return 0.0

        # Draw just this geom to measure its actual rasterized silhouette. A
        # separate group mask preserves the full scene model and camera pose.
        groups = self.model.geom_group
        original = groups.copy()
        isolated = mujoco.MjvOption()
        isolated.geomgroup[:] = [1, 0, 0, 0, 0, 0]
        try:
            groups[:] = 1
            groups[geom] = 0
            segs_renderer.update_scene(self.data, camera=cam_id, scene_option=isolated)
            area = self._full_silhouette_area(segs_renderer, cam_id, geom)
        finally:
            groups[:] = original
            segs_renderer.update_scene(self.data, camera=cam_id, scene_option=option)
        return min(1.0, visible / area) if area else 0.0

    def _full_silhouette_area(self, renderer, cam_id, geom):
        d = self.data
        rotation = d.cam_xmat[cam_id].reshape(3, 3)
        x, y, z = (d.geom_xpos[geom] - d.cam_xpos[cam_id]) @ rotation
        radius = self.object_radius
        cameras = renderer.scene.camera
        left_eye = cameras[0]
        height = left_eye.frustum_top - left_eye.frustum_bottom
        width = height * renderer.width / renderer.height

        # Project a camera-aligned cube enclosing the primitive to find every
        # tile it can touch. The near plane bounds projections close to the lens.
        near = left_eye.frustum_near
        depths = np.maximum([-z - radius, -z + radius], near)
        plane_x = near * np.array([x - radius, x + radius])[:, None] / depths
        plane_y = near * np.array([y - radius, y + radius])[:, None] / depths
        left = left_eye.frustum_center - width / 2
        bottom = left_eye.frustum_bottom
        x_min, x_max = np.floor((np.array([plane_x.min(), plane_x.max()]) - left) / width).astype(int)
        y_min, y_max = np.floor((np.array([plane_y.min(), plane_y.max()]) - bottom) / height).astype(int)

        # Translate the frustum by whole viewport widths/heights. Each tile
        # samples distinct pixels on the original camera's projection grid.
        frusta = [(c.frustum_center, c.frustum_bottom, c.frustum_top) for c in cameras]
        area = 0
        for row in range(y_min, y_max + 1):
            for column in range(x_min, x_max + 1):
                for camera, (center, bottom, top) in zip(cameras, frusta):
                    camera.frustum_center = center + column * width
                    camera.frustum_bottom = bottom + row * height
                    camera.frustum_top = top + row * height
                area += self._count_geom_pixels(renderer, geom)
        return area

    @staticmethod
    def _count_geom_pixels(renderer, geom):
        segs = renderer.render()
        return int(np.count_nonzero((segs[:, :, 0] == geom) & (segs[:, :, 1] == GEOM_TYPE)))
