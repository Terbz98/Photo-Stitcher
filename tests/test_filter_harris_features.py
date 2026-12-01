import numpy as np
import pytest

from features import describe, match
from harris import detect_corners, harris_response, max_filter
from imfilter import filter_reflect, gaussian_1d, gaussian_blur, my_imfilter, to_gray


def test_my_imfilter_identity_kernel_returns_image(rng):
    img = rng.random((9, 11, 3))
    k = np.zeros((3, 3))
    k[1, 1] = 1
    assert np.allclose(my_imfilter(img, k), img)


def test_my_imfilter_is_correlation_not_convolution():
    img = np.zeros((5, 5))
    img[2, 2] = 1.0
    k = np.arange(9.0).reshape(3, 3)
    assert np.allclose(my_imfilter(img, k)[1:4, 1:4], k[::-1, ::-1])


def test_my_imfilter_rejects_even_kernel(rng):
    with pytest.raises(ValueError):
        my_imfilter(rng.random((5, 5)), np.ones((2, 2)))


def test_filter_reflect_keeps_constant_image_constant_at_borders():
    img = np.full((12, 15), 0.37)
    assert np.allclose(filter_reflect(img, np.ones((5, 5)) / 25.0), 0.37, atol=1e-12)


def test_filter_reflect_keeps_shape_for_gray_and_colour(rng):
    assert filter_reflect(rng.random((12, 15)), np.ones((3, 5)) / 15).shape == (12, 15)
    assert filter_reflect(rng.random((12, 15, 3)), np.ones((5, 3)) / 15).shape == (12, 15, 3)


def test_gaussian_kernel_sums_to_one_and_is_symmetric():
    g = gaussian_1d(2.5)
    assert g.sum() == pytest.approx(1.0) and np.allclose(g, g[::-1]) and g.size % 2 == 1


def test_gaussian_blur_preserves_constant_image_exactly():
    img = np.full((30, 40), 0.6)
    assert np.abs(gaussian_blur(img, 2.0) - 0.6).max() < 1e-12


def test_gaussian_blur_matches_2d_kernel_filtering(rng):
    img = rng.random((25, 31))
    g = gaussian_1d(1.5)
    assert np.allclose(gaussian_blur(img, 1.5), filter_reflect(img, np.outer(g, g)))


def test_to_gray_of_white_is_one_and_passes_2d_through(rng):
    assert np.allclose(to_gray(np.ones((4, 4, 3))), 1.0)
    g = rng.random((4, 4))
    assert np.array_equal(to_gray(g), g)


def test_max_filter_matches_brute_force(rng):
    R = rng.random((17, 23))
    r = 3
    P = np.pad(R, r, constant_values=-np.inf)
    brute = np.array([[P[i:i + 2 * r + 1, j:j + 2 * r + 1].max() for j in range(23)] for i in range(17)])
    assert np.array_equal(max_filter(R, r), brute)


def test_harris_response_is_positive_at_corner_negative_on_edge_zero_on_flat():
    img = np.zeros((60, 60))
    img[30:, 30:] = 1.0
    R = harris_response(img, sigma=2.0)
    assert R[30, 30] > 0 and R[45, 30] < 0 and abs(R[10, 10]) < 1e-12


def test_detect_corners_finds_the_corners_of_a_square():
    img = np.zeros((120, 120))
    img[40:80, 40:80] = 1.0
    pts, _ = detect_corners(img, n_max=10, border=10)
    expected = np.array([[39.5, 39.5], [79.5, 39.5], [39.5, 79.5], [79.5, 79.5]])
    assert len(pts) == 4
    for e in expected:
        assert np.abs(pts - e).max(axis=1).min() < 1.5


def test_detect_corners_returns_strongest_first_and_respects_n_max(textured):
    pts, s = detect_corners(to_gray(textured), n_max=15)
    assert len(pts) == 15 and np.all(np.diff(s) <= 0)


def test_detect_corners_keeps_points_away_from_border(textured):
    h, w = textured.shape[:2]
    pts, _ = detect_corners(to_gray(textured), border=25)
    assert pts[:, 0].min() >= 24.5 and pts[:, 0].max() <= w - 25.5
    assert pts[:, 1].min() >= 24.5 and pts[:, 1].max() <= h - 25.5


def test_detect_corners_points_are_separated_by_nms_radius(textured):
    pts, _ = detect_corners(to_gray(textured), r=6)
    d = np.abs(pts[:, None, :] - pts[None, :, :]).max(axis=2)
    d[np.arange(len(pts)), np.arange(len(pts))] = np.inf
    assert d.min() >= 5.0          # 6 px grid separation minus two half-pixel refinements


@pytest.mark.parametrize('img', [np.full((80, 80), 0.5), np.zeros((80, 80)), np.zeros((30, 30)),
                                 np.zeros((5, 5)), np.linspace(0, 1, 80)[None, :].repeat(80, 0)])
def test_detect_corners_returns_empty_for_images_without_corners(img):
    pts, s = detect_corners(img)
    assert pts.shape == (0, 2) and s.shape == (0,)


def test_describe_returns_zero_mean_unit_variance_descriptors(textured):
    g = to_gray(textured)
    pts, _ = detect_corners(g)
    d = describe(g, pts)
    assert d.shape == (len(pts), 64)
    assert np.abs(d.mean(axis=1)).max() < 1e-9 and np.allclose(d.std(axis=1), 1.0, atol=1e-6)


def test_describe_handles_no_points_and_flat_patches():
    g = np.full((100, 100), 0.4)
    assert describe(g, np.zeros((0, 2))).shape == (0, 64)
    assert np.all(np.isfinite(describe(g, np.array([[50.0, 50.0]]))))


def test_describe_is_invariant_to_gain_and_offset(textured):
    g = to_gray(textured)
    pts, _ = detect_corners(g, n_max=20)
    assert np.allclose(describe(g, pts), describe(0.5 * g + 0.2, pts), atol=1e-6)


def test_match_pairs_identical_descriptor_sets_one_to_one(rng):
    d = rng.normal(size=(40, 64))
    m = match(d, d[::-1].copy())
    assert len(m) == 40 and np.array_equal(m[:, 1], 39 - m[:, 0])


def test_match_uses_each_index_at_most_once(rng):
    da = rng.normal(size=(50, 64))
    db = np.vstack([da[:20] + rng.normal(scale=0.05, size=(20, 64)), rng.normal(size=(30, 64))])
    m = match(da, db)
    assert len(set(m[:, 0])) == len(m) and len(set(m[:, 1])) == len(m)
    assert len(m) >= 18 and np.all(m[:, 0] == m[:, 1])


def test_match_rejects_ambiguous_matches(rng):
    base = rng.normal(size=(1, 64))
    twins = base + rng.normal(scale=0.05, size=(2, 64))              # two equally good candidates
    db = np.vstack([twins, rng.normal(size=(5, 64))])
    da = np.vstack([base, rng.normal(size=(1, 64)) * 50])
    assert 0 not in match(da, db)[:, 0]


@pytest.mark.parametrize('na,nb', [(0, 0), (0, 5), (5, 0), (1, 5), (5, 1)])
def test_match_returns_empty_for_too_few_descriptors(na, nb, rng):
    m = match(rng.normal(size=(na, 64)), rng.normal(size=(nb, 64)))
    assert m.shape == (0, 2) and np.issubdtype(m.dtype, np.integer)
