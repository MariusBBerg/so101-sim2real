"""Step 4b: rendered C920 views of the throw setup, for training a frame -> bowl (X, Y) model (plans/throw.md).

One VisionScene = one compiled MuJoCo model with its own procedural textures (table, floor, backdrop, clutter).
Per frame (sample) the cheap things are randomized without recompiling: camera pose and field of view, the bowl's
place and yaw, rice height, lights, colours, clutter places, arm joint jitter, ball in the cup or in the bowl.
Build several scenes with different seeds to vary the textures.

Frames: the ruler frame (sim/throw_frame.py): x m out from the sim origin (the base's front edge is at
config.THROW_F3_EDGE_X), y m (+ = the robot's left), z m above the table. Labels are in cm from the base edge, as
everywhere in Step 4.
The camera sits in front of the robot looking back at it (config.THROW_4B_CAMERA_NOMINAL).
The arm: always the throw's start pose (v7: pan straight, wrist 2800, gripper open), +-JOINT_JITTER_DEG.
The bowl: a tapered rounded square built from flat wall pieces (inner top 11.5 cm, rim 6.7 cm, thin wall), a rice
surface (beige, plastic sheen: the real rice is in a clear bag) 1.5-4 cm below the rim.
Visual only: nothing here is simulated in time; mj_kinematics places the bodies.
"""

import math

import cv2
import mujoco
import numpy as np

import config
from sim.throw_frame import ruler_heading
from sim.throw_model import BALL_RADIUS, counts_to_angles, throw_spec

JOINT_JITTER_DEG = 2.0
BOWL_SEGMENTS_PER_CORNER = 3
# Camera randomization around the nominal (59, 0, 50) cm, biased a little higher and further back (room to move the
# camera later). Neon first proposed x 49-79 / z 40-70, then called that too wide: this is the middle ground.
CAM_X_CM = (50.0, 72.0)       # from the base edge
CAM_Y_CM = (-12.0, 12.0)
CAM_Z_CM = (40.0, 62.0)
LOOK_X_CM = (8.0, 25.0)       # where the optical axis meets the table (nominal ~15.5 cm)
LOOK_Y_CM = (-6.0, 6.0)
ROLL_DEG = (-8.0, 8.0)        # v2 (Neon ablations, verified): wider, with the table yaw and edge-less tables
FOV_DIAG_DEG = (68.0, 82.0)   # v3 data: widened (Neon; free while re-rendering)
TABLE_YAW_DEG = (-25.0, 25.0)  # the real table need not be square to the ruler line (v2: was +-10, never applied)
EDGELESS_TABLE_P = 0.4        # v2: share of frames with a huge table (no edge in view): camera pose from the robot only
BOWL_SIZE_SCALE = (0.82, 1.18)  # v3 data (2026-11-21): per-scene bowl width and height scale, so the bowl's apparent
                                # size carries no distance information (the gate showed the model used it: a real bowl
                                # that looks ~12 % smaller was placed ~13 % too far; verified in sim)
MOUNT_HIDDEN_P = 0.5          # v2: the wrist-camera mount looks different on the real arm (verified: +0.9 cm y in sim)
MIN_VISIBLE = 0.15            # bowl rim points in the frame below this share: label "no bowl visible"
# Bowl places for training: wider than the throw band (Neon), and past the frame edge (partly visible bowls).
BOWL_LINE_CM = (20.0, 48.0)
BOWL_ANGLE_DEG = (-45.0, 45.0)


def ruler_to_world(x, y):
    """Ruler frame xy (m) -> sim world xy (m): the inverse of sim/throw_frame.to_ruler."""
    axis, heading = ruler_heading()
    c, s = math.cos(heading), math.sin(heading)
    p = np.array([x, y], float) - axis
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]]) + axis


def cm_to_world(x_cm, y_cm):
    return ruler_to_world(x_cm / 100 + config.THROW_F3_EDGE_X, y_cm / 100)


def look_at_quat(eye, target, roll_deg=0.0):
    """MuJoCo camera quaternion: the camera looks along its -z, +y up."""
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    r = math.radians(roll_deg)
    right, up = math.cos(r) * right + math.sin(r) * up, -math.sin(r) * right + math.cos(r) * up
    mat = np.column_stack([right, up, -forward])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.ravel())
    return quat


def fovy_from_diag(diag_deg, width, height):
    half = math.tan(math.radians(diag_deg) / 2) * height / math.hypot(width, height)
    return math.degrees(2 * math.atan(half))


def _noise_texture(rng, size, base, spread, kind):
    """size x size x 3 uint8: 'wood' (stripes + grain), 'blotch' (smooth noise), 'scratch' (fine lines)."""
    h = w = size
    # Periodic noise from a random 1/f spectrum: the texture tiles without seams (Neon: texrepeat seams).
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spectrum = (rng.normal(0, 1, (h, w)) + 1j * rng.normal(0, 1, (h, w))) / f ** rng.uniform(1.0, 1.6)
    spectrum[0, 0] = 0
    img = np.real(np.fft.ifft2(spectrum))
    img /= img.std() + 1e-9
    if kind == "wood":
        y = np.arange(h)[:, None]
        img = img * 0.4 + np.sin(2 * math.pi * y * int(rng.integers(8, 40)) / h + img * 2.0)
    elif kind == "scratch":                       # soft curved smudges and wipe marks, wrapped at the edges
        marks = np.zeros((h, w), float)
        for _ in range(int(rng.integers(20, 80))):
            r0, c0 = rng.uniform(0, h), rng.uniform(0, w)
            length, angle, bend = rng.integers(20, size // 2), rng.uniform(0, math.pi), rng.uniform(-0.02, 0.02)
            t = np.arange(length)
            a = angle + bend * t
            rr = (r0 + np.cumsum(np.sin(a))).astype(int) % h
            cc = (c0 + np.cumsum(np.cos(a))).astype(int) % w
            marks[rr, cc] += rng.uniform(1.5, 4)
        sigma = rng.uniform(0.7, 2.5)                   # Gaussian blur in frequency space: wraps at the edges
        img += np.real(np.fft.ifft2(np.fft.fft2(marks) * np.exp(-2 * (math.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))))
    img = (img - img.mean()) / (img.std() + 1e-9)
    rgb = np.asarray(base, float)[None, None, :] + img[..., None] * np.asarray(spread, float)[None, None, :]
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _add_texture_material(spec, name, rgb_image, repeat):
    tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=rgb_image.shape[1],
                           height=rgb_image.shape[0], nchannel=3)
    tex.data = rgb_image.tobytes()
    mat = spec.add_material(name=name, texrepeat=repeat, texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return mat


def _rounded_square(half, radius, corner_segments):
    """Closed polygon (n x 2) of a rounded square, counter-clockwise."""
    points = []
    for cx, cy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        centre = np.array([cx * (half - radius), cy * (half - radius)])
        for k in range(corner_segments + 1):
            a = math.radians(start + 90 * k / corner_segments)
            points.append(centre + radius * np.array([math.cos(a), math.sin(a)]))
    return np.array(points)


def _add_bowl(spec, top_inner=None, bottom_inner=0.09, height=None, wall=0.002, corner_radius=0.02):
    """Mocap body 'bowl' (origin = bottom centre) with flat wall pieces between the bottom and the top outline."""
    top_inner = top_inner or config.THROW_BOWL_INNER_M
    height = height or config.THROW_BOWL_RIM_M
    body = spec.worldbody.add_body(name="bowl", mocap=True)
    bottom = _rounded_square(bottom_inner / 2, corner_radius * bottom_inner / top_inner, BOWL_SEGMENTS_PER_CORNER)
    top = _rounded_square(top_inner / 2, corner_radius, BOWL_SEGMENTS_PER_CORNER)
    visual = dict(contype=0, conaffinity=0, group=1)
    for i in range(len(top)):
        j = (i + 1) % len(top)
        b0, b1 = np.r_[bottom[i], 0.0], np.r_[bottom[j], 0.0]
        t0, t1 = np.r_[top[i], height], np.r_[top[j], height]
        centre = (b0 + b1 + t0 + t1) / 4
        along = (t1 - t0 + b1 - b0) / 2
        up = (t0 + t1 - b0 - b1) / 2
        x_axis = along / np.linalg.norm(along)
        z_axis = up - np.dot(up, x_axis) * x_axis
        z_axis /= np.linalg.norm(z_axis)
        y_axis = np.cross(z_axis, x_axis)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([x_axis, y_axis, z_axis]).ravel())
        half_len = max(np.linalg.norm(t1 - t0), np.linalg.norm(b1 - b0)) / 2 + 0.001
        body.add_geom(name=f"bowl_wall_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre - y_axis * wall / 2,
                      quat=quat, size=[half_len, wall / 2, np.linalg.norm(up) / 2], material="bowl_mat", **visual)
    body.add_geom(name="bowl_floor", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, wall / 2],
                  size=[bottom_inner / 2, bottom_inner / 2, wall / 2], material="bowl_mat", **visual)
    # Rice surface, a rounded square like the bowl (two crossed boxes + four corner discs, sized per frame; Neon: a
    # square box's corners poked through the rounded walls).
    for name in ("rice_a", "rice_b"):
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.004], material="rice_tex", **visual)
    for k in range(4):
        body.add_geom(name=f"rice_c{k}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.01, 0.004, 0],
                      material="rice_tex", **visual)
    return dict(top_inner=top_inner, bottom_inner=bottom_inner, height=height, corner_radius=corner_radius)


class VisionScene:
    """One compiled scene with its own textures. sample(rng) -> (RGB image, label dict)."""

    def __init__(self, seed=0, width=640, height=360, clutter=12, spec=None):
        """spec: an uncompiled MjSpec with the arm, cup and ball to build the scene on (default: the throw model, as in
        Step 4b; sim/pickup_scene.py passes the pickup model with simplified meshes)."""
        rng = np.random.default_rng(seed)
        self.width, self.height = width, height
        spec = throw_spec(cup=True) if spec is None else spec
        spec.visual.global_.offwidth = max(width, 640)
        spec.visual.global_.offheight = max(height, 480)
        spec.visual.quality.shadowsize = 4096
        spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
        spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
        spec.geom("table").rgba = [0, 0, 0, 0]            # the physics plane: hidden, a box is the table
        world = spec.worldbody
        grey = rng.uniform(0.6, 0.9)
        table_mat = _add_texture_material(spec, "table_tex", _noise_texture(
            rng, 512, [grey] * 3, [rng.uniform(0.02, 0.08)] * 3, str(rng.choice(["blotch", "scratch", "wood"]))),
            [rng.uniform(1, 4)] * 2)
        # A mocap body: world-body geoms are not re-posed after compiling (bug found 2026-11-20: the table's
        # place and yaw never changed in the first dataset; only its size did).
        table_body = world.add_body(name="table_body", mocap=True)
        table_body.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1, 1, 0.015],
                            material=table_mat.name, contype=0, conaffinity=0)
        wood = rng.uniform(0.25, 0.6) * np.r_[1, rng.uniform(0.65, 0.85), rng.uniform(0.4, 0.65)]
        floor_base = wood if rng.random() < 0.7 else np.r_[[rng.uniform(0.2, 0.6)] * 3]
        floor_mat = _add_texture_material(spec, "floor_tex", _noise_texture(
            rng, 256, floor_base, floor_base * rng.uniform(0.1, 0.3), "wood"), [rng.uniform(1, 3)] * 2)
        world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], pos=[0, 0, -0.75],
                       material=floor_mat.name, contype=0, conaffinity=0)
        for k in range(4):                                  # walls of a room around everything
            muted = rng.uniform(0.3, 0.9) * (1 - rng.uniform(0, 0.3, 3))
            wall_mat = _add_texture_material(spec, f"wall_tex{k}", _noise_texture(
                rng, 128, muted, rng.uniform(0.02, 0.1, 3), "blotch"), [2, 2])
            a = k * math.pi / 2
            d = rng.uniform(1.2, 3.0)
            world.add_geom(name=f"room_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 5, 2],
                           pos=[d * math.cos(a), d * math.sin(a), 0.5], euler=[0, 0, a],
                           material=wall_mat.name, contype=0, conaffinity=0)
        self.clutter = []
        for k in range(clutter):                            # boxes, capsules ("cables", "people") placed per sample
            mat = _add_texture_material(spec, f"clutter_tex{k}", _noise_texture(
                rng, 64, _not_red(rng), rng.uniform(0, 0.2, 3), str(rng.choice(["blotch", "scratch"]))), [1, 1])
            body = world.add_body(name=f"clutter{k}", mocap=True)
            kind = mujoco.mjtGeom.mjGEOM_CAPSULE if k % 3 == 0 else mujoco.mjtGeom.mjGEOM_BOX
            body.add_geom(name=f"clutter{k}", type=kind, size=rng.uniform(0.01, 0.12, 3), material=mat.name,
                          contype=0, conaffinity=0)
            self.clutter.append(f"clutter{k}")
        self.cables = []
        for k in range(4):                                  # cables lying on the table (white/black/grey)
            shade = float(rng.choice([0.05, 0.5, 0.95]))
            body = world.add_body(name=f"cable{k}", mocap=True)
            body.add_geom(name=f"cable{k}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                          size=[rng.uniform(0.002, 0.004), rng.uniform(0.1, 0.4), 0], rgba=[shade, shade, shade, 1],
                          contype=0, conaffinity=0)
            self.cables.append(f"cable{k}")
        body = world.add_body(name="laptop", mocap=True)
        body.add_geom(name="laptop", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.16, 0.12, 0.008],
                      rgba=np.r_[[rng.uniform(0.6, 0.9)] * 3, 1], contype=0, conaffinity=0)
        rice = _add_texture_material(spec, "rice_tex", _noise_texture(rng, 128, [0.85] * 3, [0.12] * 3, "scratch"), [1, 1])
        rice.specular, rice.shininess = 0.6, 0.6
        bowl_mat = spec.add_material(name="bowl_mat", rgba=[0.95, 0.2, 0.12, 1], specular=0.5, shininess=0.5)
        top = config.THROW_BOWL_INNER_M * rng.uniform(*BOWL_SIZE_SCALE)
        self.bowl_shape = _add_bowl(spec, top_inner=top, bottom_inner=top * rng.uniform(0.72, 0.9),
                                    height=config.THROW_BOWL_RIM_M * rng.uniform(*BOWL_SIZE_SCALE),
                                    corner_radius=min(rng.uniform(0.015, 0.045), top / 2 - 0.005))
        world.add_light(name="key", type=mujoco.mjtLightType.mjLIGHT_SPOT, castshadow=True, pos=[0, 0, 1.5],
                        dir=[0, 0, -1], cutoff=60, exponent=1)
        world.add_light(name="fill", castshadow=False, pos=[0, 0, 2], dir=[0, 0, -1], diffuse=[0.2, 0.2, 0.2])
        world.add_camera(name="c920", pos=[0.6, 0, 0.5])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        m = self.model
        self.cam = m.camera("c920").id
        self.bowl_mocap = m.body_mocapid[m.body("bowl").id]
        self.rice_geoms = [m.geom(n).id for n in ("rice_a", "rice_b", "rice_c0", "rice_c1", "rice_c2", "rice_c3")]
        self.rice_mat, self.bowl_mat = m.material("rice_tex").id, m.material("bowl_mat").id
        self.cable_mocap = [m.body_mocapid[m.body(n).id] for n in self.cables]
        self.laptop_mocap = m.body_mocapid[m.body("laptop").id]
        self.base_body = m.body("base").id
        mount = m.body("camera_mount").id
        self.mount_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == mount and m.geom_group[g] <= 2]
        self.table_geom, self.table_mat = m.geom("table_top").id, m.material("table_tex").id
        self.table_mocap = m.body_mocapid[m.body("table_body").id]
        self.ball_q = m.jnt_qposadr[m.joint("ball").id]
        self.gripper = m.body("gripper").id
        self.clutter_mocap = [m.body_mocapid[m.body(n).id] for n in self.clutter]
        self.key, self.fill = m.light("key").id, m.light("fill").id
        self.arm_mats = [i for i in range(m.nmat) if m.mat(i).name.endswith("_material")]
        self.cup_geom = m.geom("throw_cup_visual").id if _has_geom(m, "throw_cup_visual") else None
        self.base_mat_rgba = m.mat_rgba.copy()
        self.start = {**_v7_start(), 6: 3200}
        self.ball_rest = _ball_rest_in_gripper()
        for mocap in self.clutter_mocap + self.cable_mocap + [self.laptop_mocap]:   # parked until sample()
            self.data.mocap_pos[mocap] = [0, 0, -10]
        self.nominal_lights()
        self.nominal_look()

    def set_table(self, back_cm, front_cm, left_cm, right_cm, yaw_deg=0.0):
        """Table top edges in the ruler frame (cm; x from the base edge, y + = left), turned by yaw_deg about its
        centre. Top at z = 0."""
        _, heading = ruler_heading()
        heading += math.radians(yaw_deg)
        x0, x1, y0, y1 = back_cm, front_cm, right_cm, left_cm
        m = self.model
        m.geom_size[self.table_geom] = [(x1 - x0) / 200, (y1 - y0) / 200, 0.015]
        # Turned about the base (ruler origin, at the base's front edge), not about the table's far-away centre: the
        # base must stay on the table (a turned-about-centre table put its back edge in front of the base).
        a = math.radians(yaw_deg)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cx, cy = cx * math.cos(a) - cy * math.sin(a), cx * math.sin(a) + cy * math.cos(a)
        self.data.mocap_pos[self.table_mocap] = np.r_[cm_to_world(cx, cy), -0.015]
        self.data.mocap_quat[self.table_mocap] = [math.cos(heading / 2), 0, 0, math.sin(heading / 2)]

    def nominal_look(self):
        """The real setup's look (snapshots 2026-11-20): grey arm and cup, dark blue-grey table ending just behind
        the base and ~36 cm to the robot's left, beige rice."""
        m = self.model
        m.mat_rgba[:] = self.base_mat_rgba
        for i in self.arm_mats:
            if self.base_mat_rgba[i, 0] > 0.5:
                m.mat_rgba[i] = [0.72, 0.72, 0.72, 1]
        if self.cup_geom is not None:
            m.geom_rgba[self.cup_geom] = [0.65, 0.65, 0.65, 1]
        m.mat_rgba[self.table_mat] = [0.32, 0.36, 0.45, 1]
        m.mat_rgba[self.rice_mat] = [1.0, 0.93, 0.8, 1]
        m.mat_rgba[self.bowl_mat] = [0.95, 0.2, 0.12, 1]
        self.set_table(-6, 150, 36, -120)

    def nominal_lights(self):
        """A plain setup for comparisons: key light high, front-left of the robot (as the real frames' shadows)."""
        m = self.model
        key_dir = np.r_[-0.3, -0.5, -1.0]
        m.light_pos[self.key] = -key_dir / np.linalg.norm(key_dir) * 1.8
        m.light_dir[self.key] = key_dir / np.linalg.norm(key_dir)
        m.light_diffuse[self.key] = [0.9, 0.85, 0.75]
        m.light_ambient[self.key] = [0.15, 0.15, 0.15]
        m.light_diffuse[self.fill] = [0.25, 0.25, 0.25]

    def set_camera(self, cam_cm, look_cm, roll_deg, fov_diag_deg):
        """cam_cm: (x, y, z) cm (x from the base edge); look_cm: (x, y) cm on the table."""
        eye = np.r_[cm_to_world(cam_cm[0], cam_cm[1]), cam_cm[2] / 100]
        target = np.r_[cm_to_world(look_cm[0], look_cm[1]), 0.0]
        m = self.model
        m.cam_pos[self.cam] = eye
        m.cam_quat[self.cam] = look_at_quat(eye, target, roll_deg)
        m.cam_fovy[self.cam] = fovy_from_diag(fov_diag_deg, self.width, self.height)

    def nominal_camera(self):
        c = config.THROW_4B_CAMERA_NOMINAL
        look_x = c["x_cm"] - c["z_cm"] / math.tan(math.radians(c["pitch_down_deg"]))
        self.set_camera((c["x_cm"], c["y_cm"], c["z_cm"]), (look_x, c["y_cm"]), c["roll_deg"], c["fov_diag_deg"])

    def place(self, bowl_cm, bowl_yaw_deg=0.0, rice_below_rim_cm=3.2, ball="cup", jitter_deg=None, rng=None):
        """Arm at the start pose (+ jitter), the bowl at bowl_cm (None = no bowl), the ball 'cup', 'bowl' or None."""
        m, d = self.model, self.data
        angles = counts_to_angles(self.start, calibrated=True)
        if jitter_deg:
            angles[:5] += np.radians(rng.uniform(-jitter_deg, jitter_deg, 5))
        d.qpos[:6] = angles
        z = self.place_bowl(bowl_cm, bowl_yaw_deg, rice_below_rim_cm)
        d.qpos[self.ball_q:self.ball_q + 3] = [0, 0, -5]
        mujoco.mj_kinematics(m, d)
        if ball == "cup":
            rot = d.xmat[self.gripper].reshape(3, 3)
            d.qpos[self.ball_q:self.ball_q + 3] = d.xpos[self.gripper] + rot @ self.ball_rest
        elif ball == "bowl" and bowl_cm is not None:
            jitter = rng.uniform(-3, 3, 2) if rng is not None else np.zeros(2)   # cm, anywhere in the rice
            d.qpos[self.ball_q:self.ball_q + 3] = np.r_[cm_to_world(bowl_cm[0] + jitter[0], bowl_cm[1] + jitter[1]),
                                                        z + BALL_RADIUS * 0.6]
        d.qpos[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)    # cameras and lights are placed here, not in mj_kinematics

    def place_bowl(self, bowl_cm, bowl_yaw_deg=0.0, rice_below_rim_cm=3.2):
        """The bowl at bowl_cm (None = parked out of sight) and its rice surface. Returns the rice top's height (m,
        in the bowl's frame). No random draws."""
        m, d = self.model, self.data
        _, heading = ruler_heading()
        if bowl_cm is None:
            d.mocap_pos[self.bowl_mocap] = [0, 0, -5]
        else:
            d.mocap_pos[self.bowl_mocap] = np.r_[cm_to_world(*bowl_cm), 0.0]
            yaw = heading + math.radians(bowl_yaw_deg)
            d.mocap_quat[self.bowl_mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        shape = self.bowl_shape
        z = shape["height"] - rice_below_rim_cm / 100
        half = (shape["bottom_inner"] + (shape["top_inner"] - shape["bottom_inner"]) * z / shape["height"]) / 2
        half *= 0.97
        r = shape["corner_radius"] * 2 * half / shape["top_inner"]
        a, b, *corners = self.rice_geoms
        m.geom_pos[a] = m.geom_pos[b] = [0, 0, z - 0.004]
        m.geom_size[a] = [half, half - r, 0.004]
        m.geom_size[b] = [half - r, half, 0.004]
        for g, (sx, sy) in zip(corners, ((1, 1), (-1, 1), (-1, -1), (1, -1))):
            m.geom_pos[g] = [sx * (half - r), sy * (half - r), z - 0.004]
            m.geom_size[g] = [r, 0.004, 0]
        return z

    def render(self):
        self.renderer.update_scene(self.data, camera=self.cam)
        return self.renderer.render()

    def sample(self, rng):
        """One randomized frame. Returns (RGB uint8 image, label: bowl (x, y) cm or None, and the draw)."""
        bowl, cam, look, roll, fov = self.randomize(rng)
        ball = rng.choice(["cup", "bowl", None], p=[0.5, 0.2, 0.3])
        self.place(bowl, rng.uniform(-45, 45), rng.uniform(1.5, 4.0), ball, JOINT_JITTER_DEG, rng)
        visible = self.bowl_visible_share(bowl) if bowl is not None else 0.0
        image = self.render()
        label = bowl if visible >= MIN_VISIBLE else None    # a bowl (almost) out of the frame is "no bowl visible"
        return image, {"bowl_cm": label, "bowl_placed_cm": bowl, "visible_share": visible,
                       "base_in_frame": self.in_frame(self.data.xpos[self.base_body]),
                       "camera_cm": cam, "look_cm": look, "roll_deg": roll, "fov_diag_deg": fov}

    def randomize(self, rng):
        """Draw the C920 camera (base and gripper in frame, for the arm's CURRENT pose), the bowl's place, colours,
        the table, clutter, cables, laptop and lights. Returns (bowl cm or None, camera cm, look cm, roll, fov).
        The arm, ball and bowl are placed separately (place(), or sim/pickup_scene.py)."""
        m, d = self.model, self.data
        while True:            # the photo rule: the robot's base is always in the frame (redraw the camera if not)
            cam = (rng.uniform(*CAM_X_CM), rng.uniform(*CAM_Y_CM), rng.uniform(*CAM_Z_CM))
            look = (rng.uniform(*LOOK_X_CM), rng.uniform(*LOOK_Y_CM))
            roll, fov = rng.uniform(*ROLL_DEG), rng.uniform(*FOV_DIAG_DEG)
            self.set_camera(cam, look, roll, fov)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            if self.in_frame(d.xpos[self.base_body]) and self.in_frame(d.xpos[self.gripper]):
                break
        bowl = None
        if rng.random() > 0.05:                            # 5 % frames without a bowl
            line, angle = rng.uniform(*BOWL_LINE_CM), math.radians(rng.uniform(*BOWL_ANGLE_DEG))
            d_axis = 2.616
            bowl = ((line + d_axis) * math.cos(angle) - d_axis, (line + d_axis) * math.sin(angle))
        # Colours: bowl red-orange, rice beige/white, arm light grey/white/yellow, cup grey/any.
        m.mat_rgba[:] = self.base_mat_rgba
        m.mat_rgba[self.bowl_mat] = np.r_[rng.uniform(0.75, 1.0), rng.uniform(0.05, 0.4), rng.uniform(0.0, 0.3), 1]
        m.mat_specular[self.bowl_mat], m.mat_shininess[self.bowl_mat] = rng.uniform(0.1, 1.0), rng.uniform(0.1, 0.9)
        m.mat_specular[self.table_mat], m.mat_shininess[self.table_mat] = rng.uniform(0.0, 0.8), rng.uniform(0.1, 0.9)
        m.mat_rgba[self.rice_mat] = np.r_[rng.uniform(0.75, 1.0) * np.r_[1, rng.uniform(0.85, 1), rng.uniform(0.7, 0.95)], 1]
        m.mat_rgba[self.table_mat] = np.r_[_not_red(rng), 1]
        if rng.random() < EDGELESS_TABLE_P:
            self.set_table(-200, 200, 200, -200, rng.uniform(*TABLE_YAW_DEG))     # no edge in view
        else:
            self.set_table(rng.uniform(-15, -8), rng.uniform(cam[0] - 10, 160), rng.uniform(25, 80),
                           rng.uniform(-120, -25), rng.uniform(*TABLE_YAW_DEG))
        arm = rng.uniform(0.55, 0.95) * np.r_[1, 1, 1] + rng.uniform(-0.05, 0.05, 3)
        for i in self.arm_mats:
            if self.base_mat_rgba[i, 0] > 0.5:               # the printed parts (yellow in the CAD model)
                m.mat_rgba[i] = np.r_[np.clip(arm, 0, 1), 1]
        if self.cup_geom is not None:
            m.geom_rgba[self.cup_geom] = np.r_[rng.uniform(0.25, 0.85) * np.r_[1, 1, 1], 1]   # v2: darker range
        m.geom_matid[self.mount_geoms] = -1                 # v2: colour set per frame (the mount's material is shared)
        if rng.random() < MOUNT_HIDDEN_P:
            m.geom_rgba[self.mount_geoms] = [0, 0, 0, 0]
        else:
            m.geom_rgba[self.mount_geoms] = np.r_[[rng.uniform(0.15, 0.8)] * 3, 1]
        for k, mocap in enumerate(self.clutter_mocap):     # on the floor, in the room, or on the table's edges
            where = rng.random()
            if where < 0.4:
                xy = (rng.uniform(-80, -18), rng.uniform(-80, 80))           # behind the robot (people, chairs)
                z = rng.uniform(-0.6, 0.5)
            elif where < 0.7:
                xy = (rng.uniform(-10, 70), rng.choice([-1, 1]) * rng.uniform(55, 90))  # beside the band, clear of bowls
                z = rng.uniform(-0.6, 0.1)
            else:                                                   # far away, never between camera and band
                a, r = rng.uniform(0, 2 * math.pi), rng.uniform(110, 200)
                xy = (r * math.cos(a), r * math.sin(a))
                z = rng.uniform(-0.7, 0.8)
            d.mocap_pos[mocap] = np.r_[cm_to_world(*xy), z]
            q = rng.normal(0, 1, 4)
            d.mocap_quat[mocap] = q / np.linalg.norm(q)
        for mocap in self.cable_mocap:                     # on the table, never over the bowl or the base
            while True:
                xy = np.r_[rng.uniform(-5, 60), rng.uniform(-60, 60)]
                if (bowl is None or np.hypot(*(xy - bowl)) > 14) and np.hypot(*xy) > 15:
                    break
            yaw = rng.uniform(0, math.pi)
            d.mocap_pos[mocap] = np.r_[cm_to_world(*xy), 0.003]
            d.mocap_quat[mocap] = [math.cos(yaw / 2) * 2 ** -0.5, math.sin(yaw / 2) * 2 ** -0.5,
                                   math.cos(yaw / 2) * 2 ** -0.5, -math.sin(yaw / 2) * 2 ** -0.5]  # lying flat
        side = rng.choice([-1, 1])
        d.mocap_pos[self.laptop_mocap] = (np.r_[cm_to_world(rng.uniform(0, 40), side * rng.uniform(55, 75)), 0.008]
                                          if rng.random() < 0.5 else [0, 0, -10])
        key_dir = np.r_[rng.uniform(-1, 1, 2), -rng.uniform(0.4, 1.5)]
        m.light_pos[self.key] = -key_dir / np.linalg.norm(key_dir) * rng.uniform(1.0, 2.5)
        m.light_dir[self.key] = key_dir / np.linalg.norm(key_dir)
        m.light_diffuse[self.key] = rng.uniform(0.4, 1.2) * np.r_[1, rng.uniform(0.85, 1), rng.uniform(0.7, 1)]
        m.light_ambient[self.key] = rng.uniform(0.0, 0.3, 3)
        m.light_diffuse[self.fill] = rng.uniform(0.0, 0.4, 3)
        return bowl, cam, look, roll, fov

    def project(self, world_points):
        """Pixel (u, v) of world points (n x 3) in the C920 render, and whether each is in front of the camera."""
        d, m = self.data, self.model
        rot = d.cam_xmat[self.cam].reshape(3, 3)
        local = (np.atleast_2d(world_points) - d.cam_xpos[self.cam]) @ rot      # camera frame: looks along -z
        f = self.height / 2 / math.tan(math.radians(m.cam_fovy[self.cam]) / 2)
        depth = -local[:, 2]
        safe = np.where(depth > 1e-6, depth, 1e-6)
        u = self.width / 2 + f * local[:, 0] / safe
        v = self.height / 2 - f * local[:, 1] / safe
        return np.column_stack([u, v]), depth > 0

    def in_frame(self, world_point):
        uv, front = self.project(world_point)
        return bool(front[0] and 0 <= uv[0, 0] < self.width and 0 <= uv[0, 1] < self.height)

    def bowl_visible_share(self, bowl_cm):
        """Share of 16 points on the bowl's rim (top outline) that fall inside the frame."""
        _, heading = ruler_heading()
        outline = _rounded_square(self.bowl_shape["top_inner"] / 2, self.bowl_shape["corner_radius"], 3)
        c, s_ = math.cos(heading), math.sin(heading)
        centre = cm_to_world(*bowl_cm)
        points = np.column_stack([centre[0] + c * outline[:, 0] - s_ * outline[:, 1],
                                  centre[1] + s_ * outline[:, 0] + c * outline[:, 1],
                                  np.full(len(outline), self.bowl_shape["height"])])
        uv, front = self.project(points)
        inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
        return float(inside.mean())


def _not_red(rng):
    """A random table colour whose hue stays away from the bowl's red/orange (hue 0.12-0.9), any value and
    saturation."""
    hsv = np.array([[[rng.uniform(0.12, 0.9) * 179, rng.uniform(0, 0.8) * 255, rng.uniform(0.15, 1.0) * 255]]],
                   np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0] / 255.0


def _has_geom(model, name):
    try:
        model.geom(name)
        return True
    except KeyError:
        return False


def _v7_start():
    from sim.throw_env import v7_start
    return v7_start()


def _ball_rest_in_gripper():
    """The seated ball's centre in the gripper body's frame, from the throw env's seated state (v7 start)."""
    from sim.throw_env import ThrowEnv, v7_start
    env = ThrowEnv(seat="cup", randomize=False, cup_collision="fine", start=v7_start())
    env.reset()
    d, sim = env.data, env.sim
    g = env.model.body("gripper").id
    return d.xmat[g].reshape(3, 3).T @ (d.xpos[sim.ball_body] - d.xpos[g])
