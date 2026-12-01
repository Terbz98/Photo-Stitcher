from pathlib import Path

import numpy as np
import pytest

from blend import blend_pyramid, default_levels
from imfilter import to_gray
from metrics import seam_step
from stitch import compose_many, load

TOL = 1e-9


def shift(dx, dy=0.0):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


def two_views(textured, gain_b=1.0, cut=170, start=90):
    """Canvas-sized images (zero outside footprint) and hard-edged weights for two overlapping crops."""
    h, w = textured.shape[:2]
    a = np.zeros_like(textured)
    b = np.zeros_like(textured)
    a[:, :cut] = textured[:, :cut]
    b[:, start:] = textured[:, start:] * gain_b
    wa = np.zeros((h, w))
    wb = np.zeros((h, w))
    wa[:, :cut] = np.minimum(np.arange(cut), np.arange(cut)[::-1])[None, :] + 1.0
    wb[:, start:] = np.minimum(np.arange(w - start), np.arange(w - start)[::-1])[None, :] + 1.0
    return [a, b], [wa, wb]


# --- default_levels -------------------------------------------------------------------------

@pytest.mark.parametrize('shape, expected', [((200, 260), 5), ((10, 10), 1), ((15, 400), 1),
                                              ((16, 400), 2), ((2000, 3000), 6), ((97, 131), 4)])
def test_default_levels_keeps_coarsest_level_at_least_8px_and_caps_at_6(shape, expected):
    assert default_levels(*shape) == expected


# --- exactness properties -------------------------------------------------------------------

def test_identical_images_with_partial_random_weights_return_the_image(textured, rng):
    h, w = textured.shape[:2]
    weights = [rng.random((h, w)) + 0.1 for _ in range(3)]
    weights[0][:, 150:] = 0.0
    weights[1][:60] = 0.0
    weights[2][:, :40] = 0.0
    union = np.any([wt > 0 for wt in weights], axis=0)
    out = blend_pyramid([textured, textured, textured], weights)
    assert np.abs(out - textured)[union].max() < TOL


def test_single_image_returns_itself_inside_footprint_and_zero_outside(textured):
    h, w = textured.shape[:2]
    wt = np.zeros((h, w))
    wt[20:150, 30:200] = 1.0
    img = textured * (wt > 0)[..., None]
    out = blend_pyramid([img], [wt])
    assert np.abs(out - img)[wt > 0].max() < TOL
    assert np.all(out[wt == 0] == 0.0)


def test_pixels_covered_by_no_image_are_exactly_zero(textured):
    imgs, wts = two_views(textured, cut=100, start=140)
    out = blend_pyramid(imgs, wts)
    gap = (wts[0] == 0) & (wts[1] == 0)
    assert gap.any()
    assert np.all(out[gap] == 0.0)


def test_black_outside_each_footprint_does_not_bleed_into_the_overlap():
    h, w = 80, 120
    imgs = [np.zeros((h, w, 3)), np.zeros((h, w, 3))]
    imgs[0][:, :80] = 0.8
    imgs[1][:, 40:] = 0.8
    wts = [np.zeros((h, w)), np.zeros((h, w))]
    wts[0][:, :80] = 1.0
    wts[1][:, 40:] = 1.0
    out = blend_pyramid(imgs, wts)
    assert np.abs(out - 0.8).max() < TOL


def test_output_stays_within_input_range_over_covered_area(textured):
    imgs, wts = two_views(textured, gain_b=1.3)
    out = blend_pyramid(imgs, wts)
    covered = (wts[0] > 0) | (wts[1] > 0)
    vals = np.concatenate([im[wt > 0] for im, wt in zip(imgs, wts)])
    assert out[covered].min() >= vals.min() - TOL
    assert out[covered].max() <= vals.max() + TOL


@pytest.mark.parametrize('shape', [(97, 131), (33, 65), (200, 261)])
def test_odd_and_non_power_of_two_sizes_work(shape, rng):
    h, w = shape
    img = rng.random((h, w, 3))
    wts = [np.zeros((h, w)), np.zeros((h, w))]
    wts[0][:, :w * 2 // 3] = 1.0
    wts[1][:, w // 3:] = 1.0
    out = blend_pyramid([img, img], wts)
    assert out.shape == (h, w, 3)
    assert np.all(np.isfinite(out))
    assert np.abs(out - img).max() < TOL


def test_levels_1_equals_the_winner_mask_hard_composite(textured, rng):
    imgs, _ = two_views(textured, gain_b=0.7)
    h, w = textured.shape[:2]
    wts = [rng.random((h, w)) * (np.arange(w) < 170)[None, :],
           rng.random((h, w)) * (np.arange(w) >= 90)[None, :]]
    out = blend_pyramid(imgs, wts, levels=1)
    win = np.argmax(np.stack(wts), axis=0)
    covered = np.stack(wts).max(axis=0) > 0
    expected = np.where((win == 0)[..., None], imgs[0], imgs[1]) * covered[..., None]
    assert np.abs(out - expected).max() < TOL


def test_equal_weights_go_to_the_lowest_list_index(rng):
    a, b = rng.random((16, 16, 3)), rng.random((16, 16, 3))
    one = np.ones((16, 16))
    out = blend_pyramid([a, b], [one, one], levels=1)
    assert np.abs(out - a).max() < TOL


def test_levels_larger_than_the_image_fits_are_clamped(rng):
    img = rng.random((20, 20, 3))
    out = blend_pyramid([img], [np.ones((20, 20))], levels=40)
    assert np.abs(out - img).max() < TOL


def test_inputs_are_not_modified(textured):
    imgs, wts = two_views(textured, gain_b=1.2)
    imgs_copy = [im.copy() for im in imgs]
    wts_copy = [wt.copy() for wt in wts]
    blend_pyramid(imgs, wts)
    for before, after in zip(imgs_copy + wts_copy, imgs + wts):
        assert np.array_equal(before, after)


def test_accepts_read_only_inputs(textured):
    imgs, wts = two_views(textured)
    for arr in imgs + wts:
        arr.flags.writeable = False
    assert np.all(np.isfinite(blend_pyramid(imgs, wts)))


def test_integer_weights_and_float32_images_are_accepted(textured):
    imgs, wts = two_views(textured)
    out = blend_pyramid([im.astype(np.float32) for im in imgs], [wt.astype(np.int64) for wt in wts])
    assert out.dtype == np.float64 and np.all(np.isfinite(out))


# --- validation -----------------------------------------------------------------------------

def _ok(h=12, w=14):
    return [np.ones((h, w, 3))], [np.ones((h, w))]


def test_empty_list_raises():
    with pytest.raises(ValueError, match='at least one image'):
        blend_pyramid([], [])


def test_length_mismatch_raises():
    imgs, wts = _ok()
    with pytest.raises(ValueError, match='one weight map per image'):
        blend_pyramid(imgs * 2, wts)


def test_image_shape_mismatch_raises():
    imgs, wts = _ok()
    with pytest.raises(ValueError, match='same shape'):
        blend_pyramid(imgs + [np.ones((12, 15, 3))], wts * 2)


def test_weight_shape_mismatch_raises():
    imgs, wts = _ok()
    with pytest.raises(ValueError, match='weight 0 must have shape'):
        blend_pyramid(imgs, [np.ones((12, 15))])


def test_gray_image_raises():
    with pytest.raises(ValueError, match='H x W x C'):
        blend_pyramid([np.ones((12, 14))], [np.ones((12, 14))])


def test_negative_weight_raises():
    imgs, wts = _ok()
    wts[0][3, 3] = -0.1
    with pytest.raises(ValueError, match='negative'):
        blend_pyramid(imgs, wts)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_non_finite_weight_raises(bad):
    imgs, wts = _ok()
    wts[0][3, 3] = bad
    with pytest.raises(ValueError, match='finite'):
        blend_pyramid(imgs, wts)


def test_non_finite_image_raises():
    imgs, wts = _ok()
    imgs[0][2, 2, 1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        blend_pyramid(imgs, wts)


@pytest.mark.parametrize('bad', [0, -1, 2.0, '3', True, np.nan])
def test_bad_levels_raises(bad):
    imgs, wts = _ok()
    with pytest.raises(ValueError, match='levels'):
        blend_pyramid(imgs, wts, levels=bad)


# --- compose_many integration ---------------------------------------------------------------

def test_compose_many_pyramid_matches_feather_canvas_and_stays_in_range(textured):
    a, b = textured[:, :170], textured[:, 90:] * 0.8
    Hs = [np.eye(3), shift(90.0, 1.5)]
    feather, info_f = compose_many([a, b], Hs, 'feather', False)
    pyr, info_p = compose_many([a, b], Hs, 'pyramid', False)
    assert pyr.shape == feather.shape
    assert info_p['canvas'] == info_f['canvas']
    assert np.all(np.isfinite(pyr))
    assert pyr.min() >= 0.0 and pyr.max() <= 1.0


def test_compose_many_pyramid_reproduces_the_scene_from_translated_crops(textured):
    starts = [0, 55, 110]
    imgs = [textured[:, s:s + 150].copy() for s in starts]
    pano, _ = compose_many(imgs, [shift(-55.0), np.eye(3), shift(55.0)], 'pyramid', True)
    assert pano.shape == (200, 260, 3)
    assert np.abs(pano - textured).max() < 1e-9


def test_compose_many_still_rejects_unknown_mode(textured):
    with pytest.raises(ValueError, match='unknown blend mode'):
        compose_many([textured], [np.eye(3)], 'median')


# --- seam on the gain-change test -----------------------------------------------------------

def gain_scene():
    scene = load(Path(__file__).resolve().parent.parent / 'data' / 'base' / 'sea.jpg',
                 width=800)[120:420, 100:700] * 0.7
    a, b = scene[:, :360].copy(), scene[:, 240:].copy() * 1.3
    return scene, [a, b], [np.eye(3), shift(240.0)]


def test_pyramid_seam_is_far_smaller_than_overwrite_on_the_gain_change_pair():
    # Measured (sea.jpg crop, 120 px overlap, gain 1.3): overwrite 0.099, feather 0.0032, pyramid 0.0024.
    # Pyramid vs feather is scene dependent (0.8x to 1.1x over other crops/overlaps), so only the
    # comparison with overwrite is asserted.
    scene, imgs, Hs = gain_scene()
    steps = {m: seam_step(compose_many(imgs, Hs, m, False)[0], scene, 230, 370)
             for m in ('overwrite', 'feather', 'pyramid')}
    print('seam steps', steps)
    assert steps['pyramid'] < 0.1 * steps['overwrite']


def test_pyramid_keeps_detail_where_feather_ghosts_under_misregistration():
    from blend import blend_feather
    img = load(Path(__file__).resolve().parents[1] / 'data' / 'base' / 'sea.jpg', 600)[:300, :600]
    h, w = img.shape[:2]
    a, b = np.zeros_like(img), np.zeros_like(img)
    a[:, :360] = img[:, :360]
    b[:, 240:] = np.roll(img, 4, axis=1)[:, 240:]          # B is registered 4 px off
    x = np.arange(w, dtype=np.float64)
    wa = np.tile(np.where(x < 240, 1.0, np.clip((360 - x) / 120, 0, 1)), (h, 1))
    wb = np.tile(np.where(x >= 360, 1.0, np.clip((x - 240) / 120, 0, 1)), (h, 1))

    def detail(im):
        return np.abs(np.diff(to_gray(im[:, 250:350]), axis=1)).mean()

    ref = detail(img)
    feather = detail(blend_feather([a, b], [wa, wb]))
    pyramid = detail(blend_pyramid([a, b], [wa, wb]))
    # measured 2026-11-18: ref 0.0185, feather 0.0150 (averaged ghosts), pyramid 0.0188
    assert feather < 0.9 * ref
    assert abs(pyramid - ref) < 0.05 * ref
