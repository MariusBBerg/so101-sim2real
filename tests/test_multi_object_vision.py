"""Step 7 paired rendering, camera effects, model interfaces and training smoke tests."""

import hashlib
import math
import time
from pathlib import Path

import cv2
import jax
import mujoco
import numpy as np
import pytest
import torch
from mujoco import mjx

from sim.auto_exposure import augment_wrist_general, diagnose_auto_exposure, simulate_auto_exposure
from sim.multi_object_model import NAMES, SHAPES, build_model, make_object
from sim.multi_object_scene import MultiObjectScene
from sim.multi_object_vision import (
    EXTENT_SCALE_M,
    GRID_H,
    GRID_W,
    OBS_DIM,
    WRIST_H,
    WRIST_SCALE_M,
    WRIST_W,
    C920ObjectEstimator,
    C920ObjectHead,
    MultiObjectActorInputs,
    WristObjectEstimator,
    WristObjectNet,
    actor_obs_jax,
    c920_object_input,
    wrist_object_to_m,
)
from sim.pickup_model import ball_rest_in_cup, build_pickup_model
from sim.pickup_rl import ActorInputs
from sim.throw_cup import CUP_BODY
from sim.throw_frame import ruler_heading
from sim.throw_model import counts_to_angles
from sim.vision_scene import cm_to_world

PREGRASP = (1377, 2166, 2263, 2859, 1948, 2600)
LIFTED = (1381, 1168, 2507, 2800, 2048, 2650)
WRIST_CKPT = Path(__file__).resolve().parents[1] / "policies" / "pickup_vision" / "wrist.pt"
GEOM_ID = int(mujoco.mjtObj.mjOBJ_GEOM)


def encoder_radians(counts):
    return counts_to_angles(dict(enumerate(counts, 1)), calibrated=True)


@pytest.fixture(scope="module")
def scene():
    renderer = MultiObjectScene(seed=12, c920_size=(224, 126), wrist_size=(160, 120), clutter=0, bright_backdrop_p=1)
    try:
        yield renderer
    finally:
        renderer.close()


def wrist_segments(scene, renderer):
    renderer.update_scene(scene.data, camera="wrist_cam", scene_option=scene.wrist_option)
    return renderer.render()


def test_dual_render_matches_object_plant_and_hides_inactive_shapes(scene):
    plant = build_model()
    pose = plant.qpos0.copy()
    pose[:6] = encoder_radians(PREGRASP)
    qpos_addresses = [plant.jnt_qposadr[plant.joint(name).id] for name in NAMES]
    np.testing.assert_array_equal(scene.object_qpos_adrs, qpos_addresses)
    with mujoco.Renderer(scene.model, 120, 160) as segs:
        segs.enable_segmentation_rendering()
        for shape_id, name in enumerate(NAMES):
            obj = make_object(shape_id, 0.031, 1.0 if shape_id == 0 else 1.35, 0.018)
            # Supply in-frame positions for inactive bodies too. The renderer must hide them.
            for i, address in enumerate(qpos_addresses):
                xy = cm_to_world(19.0, 0.0 if i == shape_id else 1.2 + i * 0.3)
                pose[address:address + 7] = [*xy, float(obj.z0), 1, 0, 0, 0]
            scene.set_state(pose, obj)
            scene.randomize(np.random.default_rng(43 + shape_id), bright_backdrop=False)
            geom = scene.model.geom(name).id
            assert scene.model.geom_type[geom] == plant.geom_type[plant.geom(name).id]
            x, y, z = np.asarray(obj.extents_xyz)
            sizes = ((x / 2, 0, 0), (x / 2, y / 2, z / 2), (x / 2, z / 2, 0), (x / 2, (z - x) / 2, 0))
            np.testing.assert_allclose(scene.model.geom_size[geom], sizes[shape_id], atol=1e-7)

            segmentation = wrist_segments(scene, segs)
            ids = segmentation[..., 0][segmentation[..., 1] == GEOM_ID]
            assert geom in ids, SHAPES[shape_id]
            visibility = scene.object_visibility(segs, "wrist_cam", shape_id)
            assert 0.5 < visibility <= 1.0, SHAPES[shape_id]
            for other_shape, other_geom in enumerate(scene.object_geoms):
                if other_shape != shape_id:
                    assert other_geom not in ids
                    assert scene.object_visibility(segs, "wrist_cam", other_shape) == 0.0

            c920, wrist = scene.render_pair()
            assert c920.shape == (126, 224, 3) and wrist.shape == (120, 160, 3)
            assert c920.dtype == wrist.dtype == np.uint8
            assert c920.std() > 5 and wrist.std() > 5


def test_bright_backdrop_in_an_empty_lift_view(scene):
    pose = scene.model.qpos0.copy()
    pose[:6] = encoder_radians(LIFTED)
    scene.set_state(pose, None, present=False)
    scene.randomize(np.random.default_rng(0))
    assert scene.bright_backdrop
    with mujoco.Renderer(scene.model, 120, 160) as segs:
        segs.enable_segmentation_rendering()
        segmentation = wrist_segments(scene, segs)
        ids = segmentation[..., 0]
        panel_geoms = [scene.model.geom(name).id for name in ("backdrop_wall", "backdrop_screen")]
        mask = np.isin(ids, panel_geoms) & (segmentation[..., 1] == GEOM_ID)
        assert mask.mean() > 0.15
        assert not np.isin(ids[segmentation[..., 1] == GEOM_ID], scene.object_geoms).any()
        assert all(scene.object_visibility(segs, "wrist_cam", i) == 0 for i in range(len(SHAPES)))
    _, wrist = scene.render_pair()
    assert np.median(wrist[mask]) > 220
    assert wrist.std() > 5


def test_visibility_counts_cropping_at_the_image_edge(scene):
    pose = scene.model.qpos0.copy()
    pose[:6] = encoder_radians(LIFTED)
    scene.set_state(pose, None, present=False)
    scene.randomize(np.random.default_rng(0), bright_backdrop=False)
    camera = scene.wrist_cam
    centre = scene.data.cam_xpos[camera].copy()
    rotation = scene.data.cam_xmat[camera].reshape(3, 3).copy()
    depth = 0.30
    edge = depth * math.tan(math.radians(scene.model.cam_fovy[camera]) / 2) * 160 / 120
    obj = make_object(0, 0.031, 1.0, 0.018)
    address = scene.object_qpos_adrs[0]
    visibility = []
    with mujoco.Renderer(scene.model, 120, 160) as segs:
        segs.enable_segmentation_rendering()
        for x in (0.0, edge, edge * 1.5):
            xyz = centre + rotation @ [x, 0.0, -depth]
            pose[address:address + 7] = [*xyz, 1, 0, 0, 0]
            scene.set_state(pose, obj)
            visibility.append(scene.object_visibility(segs, "wrist_cam", 0))
    full, half, offscreen = visibility
    assert full > 0.95
    assert half == pytest.approx(0.50, abs=0.07)
    assert offscreen == 0.0


def test_auto_exposure_darkens_white_foreground_and_handles_empty_frames(tmp_path):
    foreground = np.zeros((120, 160), bool)
    foreground[48:72, 66:94] = True
    panel = np.zeros_like(foreground)
    panel[:94] = True
    panel[42:78, 60:100] = False
    normal = np.full((*foreground.shape, 3), 140, np.uint8)
    normal[foreground] = 230
    bright = normal.copy()
    bright[panel] = [252, 247, 239]
    empty = bright.copy()
    empty[foreground] = 140

    corrected = simulate_auto_exposure(normal, np.random.default_rng(21), target_luma=0.24)
    backlit = simulate_auto_exposure(
        bright, np.random.default_rng(21), backdrop_mask=panel, target_luma=0.24,
    )
    inferred = simulate_auto_exposure(
        bright, np.random.default_rng(21), bright_backdrop=True, target_luma=0.24,
    )
    np.testing.assert_array_equal(backlit, inferred)
    luma = np.array([0.2126, 0.7152, 0.0722])
    normal_fg, backlit_fg = ((image[foreground] @ luma).mean() / 255 for image in (corrected, backlit))
    print(f"Foreground luma: {normal_fg:.3f} -> {backlit_fg:.3f}")
    assert 0.35 <= backlit_fg <= 0.65
    assert normal_fg - backlit_fg > 0.20
    assert np.all(backlit[panel] == 255, axis=1).mean() > 0.9

    for effect in (simulate_auto_exposure, augment_wrist_general):
        for frame in (bright, empty):
            before = frame.copy()
            augmented = effect(frame, np.random.default_rng(22), bright_backdrop=True, backdrop_mask=panel)
            assert augmented.shape == frame.shape and augmented.dtype == np.uint8
            assert np.isfinite(augmented).all() and augmented.std() > 0
            np.testing.assert_array_equal(frame, before)

    path = tmp_path / "wrist_diagnostic.png"
    assert cv2.imwrite(str(path), cv2.cvtColor(backlit, cv2.COLOR_RGB2BGR))
    saved = path.read_bytes()
    stats = diagnose_auto_exposure([backlit], real_dir=tmp_path)
    assert stats["simulated"]["frames"] == stats["real"]["frames"] == 1
    for field in ("srgb_luma_p05_p50_p95", "srgb_contrast_p95_minus_p05", "white_clip_fraction"):
        np.testing.assert_array_equal(stats["simulated"][field], stats["real"][field])
    assert path.read_bytes() == saved


def test_wrist_object_outputs_and_cpu_estimator_latency(tmp_path):
    net = WristObjectNet().eval()
    with torch.inference_mode():
        out = net(torch.rand(2, 3, WRIST_H, WRIST_W))
    assert out.shape == (2, 7) and torch.isfinite(out).all()
    rel_m, extents_m, p = wrist_object_to_m(out)
    assert rel_m.shape == extents_m.shape == (2, 3)
    assert (extents_m > 0).all()
    assert p.shape == (2,) and ((p >= 0) & (p <= 1)).all()

    checkpoint = tmp_path / "wrist_obj.pt"
    torch.save({"model": net.state_dict()}, checkpoint)
    estimate = WristObjectEstimator(checkpoint)
    frame = np.random.default_rng(8).integers(0, 256, size=(WRIST_H, WRIST_W, 3), dtype=np.uint8)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for _ in range(12):
            estimate(frame)
        samples = []
        for _ in range(40):
            start = time.perf_counter()
            rel, extents, probability = estimate(frame)
            samples.append((time.perf_counter() - start) * 1000)
    finally:
        torch.set_num_threads(previous_threads)

    median_ms, p95_ms = np.percentile(samples, [50, 95])
    print(f"Wrist CPU inference median {median_ms:.2f} ms, p95 {p95_ms:.2f} ms")
    assert median_ms < 5, f"Wrist estimator median CPU latency {median_ms:.2f} ms"
    assert rel.shape == extents.shape == (3,)
    assert np.all(extents > 0) and 0 <= probability <= 1
    rel_bgr, extents_bgr, p_bgr = estimate(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), order="bgr")
    np.testing.assert_allclose(rel_bgr, rel, atol=1e-6)
    np.testing.assert_allclose(extents_bgr, extents, atol=1e-6)
    assert p_bgr == pytest.approx(probability, abs=1e-6)


def test_wrist_warmstart_copies_shared_layers_only():
    if not WRIST_CKPT.exists():
        pytest.skip("Step 5 wrist checkpoint unavailable")
    checksum = hashlib.sha256(WRIST_CKPT.read_bytes()).digest()
    wrist = WristObjectNet()
    unshared = {
        name: value.clone() for name, value in wrist.state_dict().items() if not name.startswith("conv.")
    }
    wrist.load_wrist_ball_init(WRIST_CKPT)
    shared = torch.load(WRIST_CKPT, map_location="cpu", weights_only=True)["model"]
    for name, value in wrist.state_dict().items():
        expected = unshared[name] if name in unshared else shared[name]
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
    assert hashlib.sha256(WRIST_CKPT.read_bytes()).digest() == checksum


def test_c920_head_and_estimator(tmp_path, monkeypatch):
    head = C920ObjectHead().eval()
    tokens = torch.rand(2, GRID_H, GRID_W, 384)
    with torch.inference_mode():
        out = head(tokens)
        torch.testing.assert_close(out, head(tokens.flatten(1, 2)))
    assert out.shape == (2, 7) and torch.isfinite(out).all()
    assert (out[:, 3] > 0).all()

    class FixedTokens:
        def forward_features(self, image):
            assert image.shape == (1, 3, GRID_H * 14, GRID_W * 14)
            return {"x_norm_patchtokens": tokens[:1].flatten(1, 2)}

    monkeypatch.setattr("sim.multi_object_vision.load_dino_backbone", lambda device: FixedTokens())
    checkpoint = tmp_path / "c920_obj.pt"
    torch.save({"head": head.state_dict()}, checkpoint)
    estimate = C920ObjectEstimator(checkpoint, device="cpu")
    rgb = np.zeros((120, 160, 3), np.uint8)
    result = estimate(rgb)
    expected = out[0]
    assert result["obj_cm"] == pytest.approx(tuple(expected[:2].tolist()), abs=1e-6)
    assert result["bowl_cm"] == pytest.approx(tuple(expected[4:6].tolist()), abs=1e-6)
    assert result["obj_diam_cm"] == pytest.approx(expected[3].item())
    assert result["obj_vis"] == pytest.approx(expected[2].sigmoid().item())
    assert result["bowl_vis"] == pytest.approx(expected[6].sigmoid().item())


def test_actor_input_parity_through_encoder_fk():
    model = build_pickup_model()
    mx = mjx.put_model(model)
    data0 = mjx.make_data(mx)
    cup = model.body(CUP_BODY).id
    rest = np.asarray(ball_rest_in_cup())
    numpy_obs = MultiObjectActorInputs(model, rest)
    pickup_obs = ActorInputs(model, rest)
    jax_obs = jax.jit(actor_obs_jax)

    @jax.jit
    def encoder_fk(enc):
        kin = mjx.kinematics(mx, data0.replace(qpos=data0.qpos.at[:6].set(enc)))
        rotation = kin.xmat[cup]
        return kin.xpos[cup] + rotation @ rest, rotation

    goal = np.asarray(LIFTED, np.float32)
    q_goal = encoder_radians(goal)
    qvel = np.linspace(-0.2, 0.2, 6)
    rel = np.array([0.052, -0.015, 0.024])
    extents = np.array([0.022, 0.022, 0.035])
    p = 0.83
    overhead = {"obj_cm": (19.2, -5.0), "obj_vis": 0.86}
    np.testing.assert_allclose(c920_object_input(overhead, 0), [0.1, -0.25, 0.86, 1.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(c920_object_input(overhead, 4), [0.1, -0.25, 0.86, 0.0, 4 / 30], atol=1e-7)
    np.testing.assert_array_equal(c920_object_input(None, 0), [0, 0, 0, 0, 1])
    for enc, c920 in (
        (encoder_radians(PREGRASP), c920_object_input(overhead, 4)),
        (q_goal + np.linspace(-0.01, 0.01, 6), c920_object_input(None, 0)),
    ):
        seat, rotation = encoder_fk(enc)
        args = (rel, extents, p, c920, enc, qvel, goal)
        obs = numpy_obs(*args)
        observed_jax = jax_obs(*args, seat, rotation, q_goal)
        assert obs.shape == observed_jax.shape == (OBS_DIM,) == (45,)
        assert obs.dtype == observed_jax.dtype == np.float32
        np.testing.assert_allclose(observed_jax, obs, atol=1e-5, rtol=0)
        np.testing.assert_allclose(obs[:7], np.r_[rel / WRIST_SCALE_M, extents / EXTENT_SCALE_M, p], atol=1e-7)
        np.testing.assert_array_equal(obs[7:12], c920)
        np.testing.assert_array_equal(obs[12:], pickup_obs(rel, p, c920, enc, qvel, goal)[9:])

    # A float32 policy trace must leave the shared ruler origin available at
    # native precision for the throw simulator's millimetre-scale clearances.
    axis, _ = ruler_heading()
    with jax.enable_x64():
        np.testing.assert_array_equal(jax.numpy.asarray(axis), axis)


def test_tiny_render_then_train(tmp_path):
    from experiments.multi_obj.render_perception_data import generate
    from experiments.multi_obj.train_wrist_obj import train

    data_dir = tmp_path / "paired"
    splits = {"train": [41000], "val": [51000]}
    generate(data_dir, splits=splits, frames_per_shard=4, workers=1)
    for split, (seed,) in splits.items():
        with np.load(data_dir / split / f"shard_{seed}.npz") as shard:
            present = shard["present"].astype(bool)
            assert present.shape == (4,) and present.any() and not present.all()
            assert np.isin(shard["shape_id"][present], np.arange(len(SHAPES))).all()
            assert np.all(shard["shape_id"][~present] == -1)
            assert (shard["extents_m"][present] > 0).all()
            assert np.isfinite(shard["obj_cup_m"][present]).all()
            assert np.all((shard["panel_fraction"] >= 0) & (shard["panel_fraction"] <= 1))
            for pair in np.unique(shard["pair_id"]):
                rows = shard["pair_id"] == pair
                assert present[rows].sum() == 1 and rows.sum() == 2
                for label in ("lifted", "bright_backdrop", "augmentation_seed"):
                    assert np.unique(shard[label][rows]).size == 1
            for camera, shape in (("wrist", (WRIST_H, WRIST_W, 3)), ("c920", (GRID_H * 14, GRID_W * 14, 3))):
                jpg = shard[f"{camera}_jpeg"]
                offsets = shard[f"{camera}_offsets"]
                assert len(offsets) == len(present) + 1 and offsets[0] == 0 and offsets[-1] == jpg.size
                for start, stop in zip(offsets[:-1], offsets[1:]):
                    assert cv2.imdecode(jpg[start:stop], cv2.IMREAD_COLOR).shape == shape

    checkpoint = tmp_path / "wrist_obj.pt"
    history = train(data_dir, checkpoint, epochs=1, batch_size=4, device="cpu", workers=0)
    assert len(history) == 1
    result = history[0]
    assert np.isfinite(result["val_loss"])
    assert result["empty_bright_cup_count"] > 0
    assert 0 <= result["empty_bright_cup_fp_rate"] <= 1
    assert set(result["per_group"]) == {*SHAPES, "empty_cup", "empty_table"}
    estimate = WristObjectEstimator(checkpoint)
    rel, extents, p = estimate(np.zeros((WRIST_H, WRIST_W, 3), np.uint8))
    assert np.isfinite(rel).all() and (extents > 0).all() and 0 <= p <= 1
