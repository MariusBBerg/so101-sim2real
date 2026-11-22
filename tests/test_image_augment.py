"""sim/image_augment.py: shapes, determinism, and the zip ties in their measured region."""

import numpy as np

import sim.image_augment as A


def test_shape_dtype_and_determinism():
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    for fn in (A.augment_wrist, A.augment_c920):
        a, b = fn(img, np.random.default_rng(5)), fn(img, np.random.default_rng(5))
        assert a.shape == img.shape and a.dtype == np.uint8
        assert np.array_equal(a, b)


def test_zip_ties_drawn_in_the_measured_region(monkeypatch):
    monkeypatch.setattr(A, "ZIP_P", 1.0)
    monkeypatch.setattr(A, "GLARE_P", 0.0)
    black = np.zeros((480, 640, 3), np.uint8)
    hits = np.zeros((480, 640), bool)
    for seed in range(20):
        out = A.augment_wrist(black, np.random.default_rng(seed))
        hits |= out.mean(axis=2) > 60
    ys, xs = np.nonzero(hits)
    assert len(xs) > 500
    assert xs.max() < 320 and ys.min() > 200          # left-lower region only (heads + the strap down-left)
