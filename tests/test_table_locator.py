"""sim/table_locator.py on synthetic C920 frames (no camera)."""

import numpy as np
import pytest

from sim.table_locator import (
    TableLocator, apply_homography, consistent, fit_homography, leave_one_out_cm, parallax_correct,
    sphere_footprint_diameter_cm, table_plane_point,
)

W, H_PX = 640, 360
CAMERA_CM = (59.0, 0.0, 50.0)
BEHIND = 9.0
# A plausible perspective homography pixel -> cm (the camera looks back at the robot: image top = far from camera).
H_TRUE = np.array([[0.0, -0.11, 52.0], [-0.12, 0.0, 38.0], [0.0, -0.0006, 1.0]])


def to_px(cm):
    return apply_homography(np.linalg.inv(H_TRUE), cm)


def table(seed=0, gain=1.0):
    rng = np.random.default_rng(seed)
    base = np.full((H_PX, W, 3), (150, 160, 170), np.float64) + rng.normal(0, 2.0, (H_PX, W, 3))
    return np.clip(base * gain, 0, 255).astype(np.uint8)


def draw_disc(frame, centre_cm, radius_cm, colour):
    """Paint the table-plane disc (every pixel whose cm position is inside it)."""
    u, v = np.meshgrid(np.arange(W), np.arange(H_PX))
    cm = apply_homography(H_TRUE, np.c_[u.ravel(), v.ravel()]).reshape(H_PX, W, 2)
    inside = np.hypot(cm[..., 0] - centre_cm[0], cm[..., 1] - centre_cm[1]) <= radius_cm
    frame[inside] = colour
    return frame


def locator(**kw):
    loc = TableLocator(H_TRUE, (W, H_PX), CAMERA_CM, (10.0, 25.0), 35.0, BEHIND, **kw)
    loc.set_reference([table(s) for s in range(3)])
    return loc


def test_homography_fit_recovers_known_points():
    cm = np.array([[12, 0], [20, 8], [22, -10], [15, 12], [18, -5], [25, 3]], float)
    H, res = fit_homography(to_px(cm), cm)
    assert res.max() < 1e-4
    np.testing.assert_allclose(apply_homography(H, to_px([[17.0, 2.0]])), [[17.0, 2.0]], atol=1e-4)


def test_empty_desk_and_exposure_shift_find_nothing():
    loc = locator()
    assert not loc.locate(table(9))["found"]
    assert not loc.locate(table(10, gain=1.15))["found"]        # auto-exposure brightening: matched out


@pytest.mark.parametrize("centre", [(19.0, 0.0), (18.0, 6.0), (22.0, -8.0)])
def test_flat_disc_centre_within_2_mm(centre):
    loc = locator(centroid_height_frac=0.0)                      # flat: no parallax
    fix = loc.locate(draw_disc(table(5), centre, 1.6, (40, 60, 200)))
    assert fix["found"] and fix["n_blobs"] == 1
    assert np.hypot(fix["x_cm"] - centre[0], fix["y_cm"] - centre[1]) < 0.2
    assert abs(fix["diam_cm"] - 3.2) < 0.3


def test_cast_shadow_does_not_pull_the_centre():
    loc = locator(centroid_height_frac=0.0)
    frame = table(6)
    frame = draw_disc(frame, (17.0, -2.5), 2.0, (90, 96, 102))   # same hue, ~60 % lightness: a shadow
    frame = draw_disc(frame, (17.0, 0.0), 1.6, (40, 60, 200))
    fix = loc.locate(frame)
    assert fix["found"]
    assert np.hypot(fix["x_cm"] - 17.0, fix["y_cm"] - 0.0) < 0.25


def test_object_outside_zone_is_ignored():
    loc = locator()
    assert not loc.locate(draw_disc(table(7), (35.0, 0.0), 1.6, (40, 60, 200)))["found"]


def test_parallax_moves_points_towards_the_camera():
    seen = np.array([20.0, 5.0])
    true = parallax_correct(seen, CAMERA_CM, 2.0)
    assert true[0] > seen[0]                                     # camera at x = 59: towards it
    np.testing.assert_allclose(parallax_correct(seen, CAMERA_CM, 0.0), seen)
    # Re-project the corrected point at 2 cm height back onto the table: it lands on `seen`.
    cx, cy, cz = CAMERA_CM
    k = cz / (cz - 2.0)
    np.testing.assert_allclose([cx + (true[0] - cx) * k, cy + (true[1] - cy) * k], seen)


def test_consistent_rejects_merged_or_jumping_blobs():
    fix = {"found": True, "x_cm": 18.0, "y_cm": 0.0, "area_px": 100, "touches_zone_edge": False}
    assert consistent(fix, (17.0, 0.5), 100)
    assert not consistent({**fix, "area_px": 400}, (17.0, 0.5), 100)          # merged with the arm
    assert not consistent({**fix, "x_cm": 24.0}, (17.0, 0.5), 100)            # jumped
    assert not consistent({**fix, "touches_zone_edge": True}, (17.0, 0.5), 100)
    assert not consistent({"found": False}, (17.0, 0.5), 100)


def test_calibration_mode_gives_pixel_centroids_that_fit_the_homography():
    cal = TableLocator.for_calibration((W, H_PX))
    cal.set_reference([table(s) for s in range(3)])
    cm = [(20.0, 0.0), (20.0, 6.0), (22.0, -8.0), (24.0, 4.0), (23.0, -3.0), (21.5, 8.0)]   # inside the frame
    px = []
    for c in cm:
        fix = cal.locate(draw_disc(table(20), c, 1.5, (40, 60, 200)))
        assert fix["found"] and fix["n_blobs"] == 1 and not fix["touches_zone_edge"]
        px.append(fix["centroid_px"])
    H, res = fit_homography(px, cm)
    assert res.max() < 0.05
    loc = TableLocator(H, (W, H_PX), CAMERA_CM, (10.0, 25.0), 35.0, BEHIND, centroid_height_frac=0.0)
    loc.set_reference([table(s) for s in range(3)])
    fix = loc.locate(draw_disc(table(21), (19.5, 2.0), 1.6, (40, 60, 200)))
    assert np.hypot(fix["x_cm"] - 19.5, fix["y_cm"] - 2.0) < 0.1


BALL_SPOTS_CM = np.array([[12, 0], [14, 9], [14, -9], [18, 3], [18, -12], [20, 12], [22, -4], [24, 6], [16, -3],
                          [23, -11]], float)


def test_table_plane_point_inverts_parallax_correct():
    p = np.array([17.0, -6.0])
    np.testing.assert_allclose(parallax_correct(table_plane_point(p, CAMERA_CM, 2.0), CAMERA_CM, 2.0), p, atol=1e-9)


def test_ball_calibration_recovers_the_table_homography():
    """The ball's image centre is the projection of a point 2 cm up. Targets pushed down to the table along the ray
    give the TABLE homography exactly (no noise); a flat point anywhere in the zone then maps correctly."""
    seen = np.array([table_plane_point(p, CAMERA_CM, 2.0) for p in BALL_SPOTS_CM])
    H, res = fit_homography(to_px(seen), seen)
    assert res.max() < 1e-4
    np.testing.assert_allclose(apply_homography(H, to_px([[21.0, -7.0]])), [[21.0, -7.0]], atol=1e-4)
    # Without the push-down (the ball's own x, y as targets) the map is off by the parallax, ~1.5 cm here.
    H_naive, _ = fit_homography(to_px(seen), BALL_SPOTS_CM)
    assert np.linalg.norm(apply_homography(H_naive, to_px([[21.0, -7.0]]))[0] - [21.0, -7.0]) > 0.3


def test_leave_one_out_shows_target_noise_that_fit_residuals_hide():
    rng = np.random.default_rng(0)
    noisy = BALL_SPOTS_CM + rng.normal(0, 0.7, BALL_SPOTS_CM.shape)       # ~1 cm median radial, as c920.pt
    _, res = fit_homography(to_px(BALL_SPOTS_CM), noisy)
    loo = leave_one_out_cm(to_px(BALL_SPOTS_CM), noisy)
    assert np.median(loo) > np.median(res)
    assert np.allclose(leave_one_out_cm(to_px(BALL_SPOTS_CM), BALL_SPOTS_CM), 0, atol=1e-4)


def test_sphere_footprint_matches_the_tangent_cone_straight_below_and_grows_obliquely():
    r, cz = 2.0, 50.0
    below = sphere_footprint_diameter_cm((0.0, 0.0), (0.0, 0.0, cz), r)
    exact = 2 * r * cz / np.sqrt((cz - r) ** 2 - r ** 2)       # the tangent cone's circle on the table
    assert abs(below - exact) < 0.01
    oblique = sphere_footprint_diameter_cm((15.0, 0.0), CAMERA_CM, r)
    assert below < oblique < 2 * r * 1.6
