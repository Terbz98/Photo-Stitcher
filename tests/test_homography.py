import numpy as np
import pytest

from homography import apply_h, dlt, ransac

H_TRUE = np.array([[1.1, 0.05, 30.0], [-0.04, 0.95, -12.0], [1e-4, -2e-4, 1.0]])


def test_apply_h_identity_returns_same_points(rng):
    pts = rng.uniform(0, 500, (10, 2))
    assert np.allclose(apply_h(np.eye(3), pts), pts)


def test_apply_h_accepts_zero_points():
    assert apply_h(H_TRUE, np.zeros((0, 2))).shape == (0, 2)


def test_dlt_recovers_exact_homography_from_four_points():
    src = np.array([[0, 0], [400, 10], [390, 300], [5, 310]], dtype=float)
    H = dlt(src, apply_h(H_TRUE, src))
    assert np.allclose(H, H_TRUE, atol=1e-8)


def test_dlt_recovers_homography_from_many_points(rng):
    src = rng.uniform(0, 3000, (50, 2))
    H = dlt(src, apply_h(H_TRUE, src))
    assert np.allclose(H, H_TRUE, atol=1e-8)


def test_dlt_result_is_normalized_to_h22_equal_one(rng):
    src = rng.uniform(0, 500, (8, 2))
    assert dlt(src, apply_h(3.7 * H_TRUE, src))[2, 2] == pytest.approx(1.0)


def test_ransac_recovers_homography_with_70_percent_outliers(rng):
    src = rng.uniform(0, 600, (200, 2))
    dst = apply_h(H_TRUE, src) + rng.normal(0, 0.3, (200, 2))
    out = rng.random(200) < 0.7
    dst[out] = rng.uniform(0, 600, (int(out.sum()), 2))
    H, inl, iters = ransac(src, dst, thresh=3.0, seed=0)
    assert H is not None
    corners = np.array([[0, 0], [600, 0], [600, 600], [0, 600]], dtype=float)
    assert np.abs(apply_h(H, corners) - apply_h(H_TRUE, corners)).max() < 2.0
    assert inl[~out].mean() > 0.95
    assert iters <= 2000


def test_ransac_is_deterministic_for_a_seed(rng):
    src = rng.uniform(0, 600, (80, 2))
    dst = apply_h(H_TRUE, src)
    dst[:30] = rng.uniform(0, 600, (30, 2))
    H1, i1, n1 = ransac(src, dst, seed=3)
    H2, i2, n2 = ransac(src, dst, seed=3)
    assert np.array_equal(H1, H2) and np.array_equal(i1, i2) and n1 == n2


@pytest.mark.parametrize('n', [0, 1, 3])
def test_ransac_returns_none_for_fewer_than_four_points(n, rng):
    pts = rng.uniform(0, 100, (n, 2))
    H, inl, _ = ransac(pts, pts)
    assert H is None and inl.shape == (n,) and not inl.any()


def test_ransac_returns_none_for_collinear_points():
    src = np.stack([np.arange(20.0) * 10, np.arange(20.0) * 5], axis=1)
    H, inl, iters = ransac(src, src + 3.0, max_iters=200)
    assert H is None and iters <= 200


def test_ransac_returns_none_for_identical_points():
    src = np.full((30, 2), 7.0)
    H, inl, iters = ransac(src, src, max_iters=200)
    assert H is None and iters <= 200


def test_ransac_does_not_report_a_model_for_random_matches(rng):
    src = rng.uniform(0, 600, (60, 2))
    dst = rng.uniform(0, 600, (60, 2))
    H, inl, iters = ransac(src, dst, thresh=3.0, max_iters=300)
    assert iters <= 300
    assert inl.sum() < 12


def test_ransac_output_is_finite_when_a_model_is_returned(rng):
    src = rng.uniform(0, 600, (40, 2))
    H, inl, _ = ransac(src, apply_h(H_TRUE, src))
    assert np.all(np.isfinite(H)) and inl.all()


# --- cross-model review 2026-11-25 ---

def test_ransac_stop_uses_without_replacement_sampling_probability():
    src = np.array([(100, 100), (20, 100), (180, 100), (100, 20), (100, 180),
                    (14, 37), (61, 151), (138, 60), (193, 137), (40, 84)], dtype=float)
    dst = np.vstack([src[:5] + [20, 12], [(156, 189), (111, 46), (21, 161), (72, 34), (196, 192)]])
    H, mask, _ = ransac(src, dst, thresh=0.01, seed=0)
    assert H is not None and mask.sum() == 5
    assert mask[:5].all()
