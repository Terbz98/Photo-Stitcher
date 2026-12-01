import numpy as np
import pytest

from blend import blend_feather, blend_overwrite, gain_for
from warp import bilinear, border_weight, canvas_for, warp_to_canvas


def test_bilinear_returns_exact_values_at_integer_coordinates(rng):
    img = rng.random((7, 9))
    ys, xs = np.mgrid[0:7, 0:9].astype(float)
    out, valid = bilinear(img, xs, ys)
    assert np.allclose(out, img) and valid.all()


def test_bilinear_interpolates_midpoint_of_four_pixels():
    img = np.array([[0.0, 1.0], [2.0, 3.0]])
    out, valid = bilinear(img, np.array([0.5]), np.array([0.5]))
    assert out[0] == pytest.approx(1.5) and valid[0]


def test_bilinear_is_correct_on_last_row_and_column(rng):
    img = rng.random((5, 6, 3))
    out, valid = bilinear(img, np.array([5.0, 5.0, 2.5]), np.array([4.0, 1.5, 4.0]))
    assert valid.all()
    assert np.allclose(out[0], img[4, 5])
    assert np.allclose(out[1], 0.5 * (img[1, 5] + img[2, 5]))
    assert np.allclose(out[2], 0.5 * (img[4, 2] + img[4, 3]))


def test_bilinear_marks_outside_coordinates_invalid():
    img = np.ones((4, 4))
    _, valid = bilinear(img, np.array([-0.01, 3.01, 1.0, 1.0]), np.array([1.0, 1.0, -0.01, 3.01]))
    assert not valid.any()


def test_bilinear_handles_nan_and_inf_coordinates_without_error():
    img = np.ones((4, 4, 3))
    out, valid = bilinear(img, np.array([np.nan, np.inf, -np.inf, 1.0]), np.array([1.0, 1.0, np.nan, 1.0]))
    assert list(valid) == [False, False, False, True]
    assert np.all(np.isfinite(out))


def test_canvas_for_two_translated_images_has_union_size():
    T, size = canvas_for([(100, 200), (100, 200)],
                         [np.eye(3), np.array([[1, 0, 150.0], [0, 1, -20.0], [0, 0, 1]])])
    assert size == (120, 350)
    assert np.allclose(T, [[1, 0, 0], [0, 1, 20], [0, 0, 1]])


def test_canvas_for_rejects_degenerate_homography():
    bad = np.array([[1, 0, 0], [0, 1, 0], [-0.02, 0, 1.0]])      # horizon crosses the image
    with pytest.raises(ValueError):
        canvas_for([(100, 200), (100, 200)], [np.eye(3), bad])


def test_canvas_for_rejects_non_finite_homography():
    with pytest.raises(ValueError):
        canvas_for([(100, 200)], [np.full((3, 3), np.nan)])


def test_warp_with_identity_reproduces_image(rng):
    img = rng.random((20, 30, 3))
    out, valid = warp_to_canvas(img, np.eye(3), (20, 30))
    assert np.allclose(out, img) and valid.all()


def test_warp_with_integer_translation_shifts_image(rng):
    img = rng.random((20, 30, 3))
    M = np.array([[1, 0, 5.0], [0, 1, 3.0], [0, 0, 1]])
    out, valid = warp_to_canvas(img, M, (30, 40))
    assert np.allclose(out[3:23, 5:35], img)
    assert valid[3:23, 5:35].all() and valid.sum() == 20 * 30
    assert np.all(out[~valid] == 0)


def test_warp_does_not_modify_input(rng):
    img = rng.random((20, 30, 3))
    copy = img.copy()
    warp_to_canvas(img, np.array([[1.1, 0.1, 2], [0, 0.9, 1], [1e-4, 0, 1.0]]), (40, 50))
    assert np.array_equal(img, copy)


def test_warp_output_has_no_nan_for_projective_map_with_horizon_in_canvas(rng):
    img = rng.random((50, 50, 3))
    M = np.array([[1, 0, 0], [0, 1, 0], [0.015, 0, 1.0]])
    out, valid = warp_to_canvas(img, M, (60, 200))
    assert np.all(np.isfinite(out)) and np.all(out[~valid] == 0)


def test_warp_roundtrip_through_homography_and_back_matches_source(rng):
    y, x = np.mgrid[0:80, 0:100]
    img = np.stack([np.sin(x / 9.0) * np.cos(y / 7.0) * 0.5 + 0.5] * 3, axis=2)   # smooth
    M = np.array([[0.98, 0.05, 6.0], [-0.04, 1.01, 4.0], [1e-4, -5e-5, 1.0]])
    fwd, _ = warp_to_canvas(img, M, (100, 120))
    back, valid = warp_to_canvas(fwd, np.linalg.inv(M), (80, 100))
    inner = valid[10:-10, 10:-10]
    assert inner.mean() > 0.9
    assert np.abs(back[10:-10, 10:-10][inner] - img[10:-10, 10:-10][inner]).max() < 0.02


def test_border_weight_is_positive_and_peaks_at_one():
    w = border_weight(31, 40)
    assert w.shape == (31, 40) and w.min() > 0 and w.max() == pytest.approx(1.0)
    assert w[15, 20] == w.max() and w[0, 0] == w.min()


def test_gain_recovers_known_brightness_ratio(rng):
    ref = rng.random((40, 40, 3))
    m = np.ones((40, 40), dtype=bool)
    assert gain_for(ref, m, ref * 0.8, m) == pytest.approx(1.25, rel=1e-6)


def test_gain_is_one_when_overlap_is_too_small(rng):
    ref = rng.random((40, 40, 3))
    a = np.zeros((40, 40), dtype=bool)
    a[:5, :5] = True
    assert gain_for(ref, a, ref * 0.5, a) == 1.0


def test_gain_is_clipped_and_finite_for_black_image():
    m = np.ones((40, 40), dtype=bool)
    g = gain_for(np.ones((40, 40, 3)), m, np.zeros((40, 40, 3)), m)
    assert np.isfinite(g) and g == 2.0


def test_feather_blend_of_identical_images_returns_that_image(rng):
    img = rng.random((20, 30, 3))
    w = border_weight(20, 30)
    assert np.allclose(blend_feather([img, img], [w, 0.3 * w]), img)


def test_feather_blend_is_zero_where_no_image_covers_and_has_no_nan(rng):
    img = rng.random((20, 30, 3))
    w = np.zeros((20, 30))
    w[:, :10] = 1.0
    out = blend_feather([img, img], [w, w])
    assert np.all(np.isfinite(out)) and np.all(out[:, 10:] == 0)
    assert np.allclose(out[:, :10], img[:, :10])


def test_feather_blend_stays_within_input_range(rng):
    a, b = rng.random((20, 30, 3)), rng.random((20, 30, 3))
    out = blend_feather([a, b], [rng.random((20, 30)), rng.random((20, 30))])
    assert out.min() >= min(a.min(), b.min()) - 1e-12 and out.max() <= max(a.max(), b.max()) + 1e-12


def test_blends_do_not_modify_inputs(rng):
    a, b = rng.random((20, 30, 3)), rng.random((20, 30, 3))
    a0, b0 = a.copy(), b.copy()
    m = np.ones((20, 30), dtype=bool)
    blend_overwrite([a, b], [m, m])
    blend_feather([a, b], [m.astype(float), m.astype(float)])
    assert np.array_equal(a, a0) and np.array_equal(b, b0)


def test_overwrite_blend_later_image_wins_in_overlap(rng):
    a, b = rng.random((20, 30, 3)), rng.random((20, 30, 3))
    ma = np.ones((20, 30), dtype=bool)
    mb = np.zeros((20, 30), dtype=bool)
    mb[:, 15:] = True
    out = blend_overwrite([a, b], [ma, mb])
    assert np.array_equal(out[:, :15], a[:, :15]) and np.array_equal(out[:, 15:], b[:, 15:])


# --- cross-model review 2026-11-25 ---

def test_warp_treats_projectively_equal_tiny_h_like_identity():
    img = np.ones((240, 300, 3))
    M = 1e-13 * np.eye(3)
    _, size = canvas_for([img.shape[:2]], [M])
    assert size == (240, 300)
    _, valid = warp_to_canvas(img, M, size)
    assert valid.all()


def test_exact_integer_translation_gives_exact_canvas_and_full_validity():
    from homography import dlt
    h, w = 240, 300
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
    M = dlt(corners, corners + [100, 0])
    img = np.ones((h, w, 3))
    T, size = canvas_for([(h, w), (h, w)], [np.eye(3), M])
    assert size == (240, 400)
    _, valid = warp_to_canvas(img, T @ M, size)
    assert valid.sum() == h * w


def test_blend_pyramid_clamps_explicit_levels_like_the_default(monkeypatch):
    import blend
    seen = []
    orig = blend._gauss_pyr
    monkeypatch.setattr(blend, '_gauss_pyr', lambda x, n: seen.append(n) or orig(x, n))
    img = np.random.default_rng(0).random((256, 256, 3))
    blend.blend_pyramid([img], [np.ones((256, 256))], levels=99)
    assert set(seen) == {blend.default_levels(256, 256)} == {6}
