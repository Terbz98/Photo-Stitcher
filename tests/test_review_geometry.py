"""Reproduction tests for defects found by the adversarial review of homography/warp/blend."""
import numpy as np
import pytest

from blend import blend_feather, blend_overwrite, gain_for
from homography import apply_h, dlt, ransac
from warp import canvas_for, warp_to_canvas

H_TRUE = np.array([[1.1, 0.05, 30.0], [-0.04, 0.95, -12.0], [1e-4, -2e-4, 1.0]])


def test_canvas_for_rejects_horizon_crossing_a_large_image():
    H = np.array([[1, 0, 0], [0, 1, 0], [-0.002, 0, 1.0]])
    with pytest.raises(ValueError):
        canvas_for([(500, 1000)], [H])


def test_canvas_for_rejects_singular_homography():
    with pytest.raises(ValueError):
        canvas_for([(500, 1000)], [np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1.0]])])


def test_canvas_for_rejects_mismatched_argument_lengths():
    with pytest.raises(ValueError):
        canvas_for([(100, 200), (100, 200)], [np.eye(3)])


def test_canvas_for_rejects_canvas_larger_than_16_megapixels():
    big = np.array([[1, 0, 5000.0], [0, 1, 4000.0], [0, 0, 1]])
    with pytest.raises(ValueError, match='too large'):
        canvas_for([(100, 200), (100, 200)], [np.eye(3), big])


def test_warp_to_canvas_raises_value_error_for_singular_map(rng):
    with pytest.raises(ValueError):
        warp_to_canvas(rng.random((10, 10, 3)), np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1.0]]), (10, 10))


@pytest.mark.parametrize('conf', [1.0, 1.5, 0.0, -1.0])
def test_ransac_does_not_raise_for_out_of_range_confidence(conf, rng):
    src = rng.uniform(0, 600, (40, 2))
    H, inl, _ = ransac(src, apply_h(H_TRUE, src), conf=conf)
    assert H is not None and inl.all()


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_ransac_ignores_non_finite_correspondences(bad, rng):
    src = rng.uniform(0, 600, (40, 2))
    dst = apply_h(H_TRUE, src)
    src[3, 0] = bad
    dst[7, 1] = bad
    H, inl, _ = ransac(src, dst)
    assert H is not None and np.all(np.isfinite(H))
    assert not inl[3] and not inl[7] and inl.sum() == 38


def test_ransac_accepts_lists(rng):
    src = rng.uniform(0, 600, (20, 2))
    H, inl, _ = ransac(src.tolist(), apply_h(H_TRUE, src).tolist())
    assert H is not None and inl.all()


def test_ransac_mask_matches_inliers_of_returned_homography(rng):
    src = rng.uniform(0, 600, (150, 2))
    dst = apply_h(H_TRUE, src) + rng.normal(0, 1.2, (150, 2))
    dst[:60] = rng.uniform(0, 600, (60, 2))
    H, inl, _ = ransac(src, dst, thresh=3.0, seed=1)
    err = np.sqrt(((apply_h(H, src) - dst) ** 2).sum(axis=1))
    assert np.array_equal(inl, err < 3.0)


def test_dlt_rejects_fewer_than_four_points():
    p = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    with pytest.raises(ValueError):
        dlt(p, p)


def test_dlt_handles_thousands_of_points_without_large_allocation(rng):
    src = rng.uniform(0, 2000, (6000, 2))
    assert np.allclose(dlt(src, apply_h(H_TRUE, src)), H_TRUE, atol=1e-7)


def test_gain_is_one_when_both_overlaps_are_black():
    m = np.ones((40, 40), dtype=bool)
    assert gain_for(np.zeros((40, 40, 3)), m, np.zeros((40, 40, 3)), m) == 1.0


def test_gain_is_finite_when_overlap_contains_nan():
    m = np.ones((40, 40), dtype=bool)
    img = np.full((40, 40, 3), 0.5)
    img[0, 0] = np.nan
    assert np.isfinite(gain_for(np.full((40, 40, 3), 0.5), m, img, m))


def test_feather_blend_does_not_darken_pixels_with_tiny_weight():
    img = np.full((4, 4, 3), 0.8)
    out = blend_feather([img], [np.full((4, 4), 1e-9)])
    assert np.allclose(out, 0.8)


def test_overwrite_blend_accepts_integer_masks(rng):
    a, b = rng.random((6, 6, 3)), rng.random((6, 6, 3))
    ma = np.ones((6, 6), dtype=int)
    mb = np.zeros((6, 6), dtype=int)
    mb[:, 3:] = 1
    out = blend_overwrite([a, b], [ma, mb])
    assert np.array_equal(out[:, :3], a[:, :3]) and np.array_equal(out[:, 3:], b[:, 3:])
