import numpy as np
import pytest

from stitch import compose, compose_many


def shift(dx, dy=0.0):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


@pytest.fixture
def wide(textured):
    """200 x 520 texture: the fixture and its mirror, side by side."""
    return np.concatenate([textured, textured[:, ::-1]], axis=1)


def crops(src, starts, width):
    return [src[:, x:x + width].copy() for x in starts]


@pytest.mark.parametrize('mode', ['feather', 'overwrite'])
@pytest.mark.parametrize('gain', [True, False])
def test_two_images_equal_compose(textured, mode, gain):
    a, b = textured[:, :170], textured[:, 90:] * 0.8
    H = shift(90.0, 1.5)
    ref, ref_info = compose(a, b, H, mode, gain)
    out, info = compose_many([a, b], [np.eye(3), H], mode, gain)
    assert out.shape == ref.shape
    assert np.abs(out - ref).max() <= 1e-12
    assert info['gains'][0] == 1.0
    assert info['gains'][1] == pytest.approx(ref_info['gain'], abs=1e-12)
    assert info['canvas'] == ref_info['canvas']
    assert info['reference'] == 0
    assert info['compose_s'] >= 0


def test_compose_many_with_reference_second_equals_swapped_compose(textured):
    a, b = textured[:, :170], textured[:, 90:]
    H = shift(-90.0)                       # maps a into b's frame
    ref, _ = compose(b, a, H, 'feather', True)
    out, info = compose_many([a, b], [H, np.eye(3)], 'feather', True)
    assert info['reference'] == 1
    assert out.shape == ref.shape
    assert np.abs(out - ref).max() < 1e-12


@pytest.mark.parametrize('mode', ['feather', 'overwrite'])
@pytest.mark.parametrize('ref_idx', [0, 1, 2])
def test_three_translated_crops_reproduce_the_union(wide, mode, ref_idx):
    starts = [0, 55, 110]
    imgs = crops(wide[:, :260], starts, 150)
    Hs = [shift(s - starts[ref_idx]) for s in starts]
    Hs[ref_idx] = np.eye(3)
    pano, info = compose_many(imgs, Hs, mode, True)
    assert pano.shape == (200, 260, 3)
    assert info['reference'] == ref_idx
    assert np.abs(pano - wide[:, :260]).max() < 1e-9


def test_gain_chain_recovers_known_gains_without_direct_overlap(wide):
    imgs = crops(wide, [0, 150, 300], 200)          # crops 0 and 2 do not overlap
    imgs[1] = imgs[1] * 0.8
    imgs[2] = imgs[2] * 0.64
    Hs = [np.eye(3), shift(150.0), shift(300.0)]
    pano, info = compose_many(imgs, Hs, 'feather', True)
    assert info['gains'] == pytest.approx([1.0, 1.25, 1.5625], abs=1e-9)
    assert np.abs(pano - wide[:, :500]).max() < 1e-9


def test_gain_off_leaves_gains_at_one(wide):
    imgs = crops(wide, [0, 150, 300], 200)
    imgs[1] = imgs[1] * 0.8
    _, info = compose_many(imgs, [np.eye(3), shift(150.0), shift(300.0)], 'overwrite', False)
    assert info['gains'] == [1.0, 1.0, 1.0]


def test_chain_order_follows_overlap_not_list_order(wide):
    imgs = crops(wide, [0, 150, 300], 200)
    imgs[1] = imgs[1] * 0.8
    imgs[2] = imgs[2] * 0.64
    Hs = [np.eye(3), shift(300.0), shift(150.0)]    # listed far image before the middle one
    imgs[1], imgs[2] = imgs[2], imgs[1]
    _, info = compose_many(imgs, Hs, 'overwrite', True)
    assert info['gains'] == pytest.approx([1.0, 1.5625, 1.25], abs=1e-9)


def test_inputs_are_not_modified(wide):
    imgs = crops(wide, [0, 150, 300], 200)
    imgs[1] = imgs[1] * 0.8
    Hs = [np.eye(3), shift(150.0), shift(300.0)]
    img_copies = [im.copy() for im in imgs]
    h_copies = [H.copy() for H in Hs]
    compose_many(imgs, Hs, 'feather', True)
    for im, c in zip(imgs, img_copies):
        assert np.array_equal(im, c)
    for H, c in zip(Hs, h_copies):
        assert np.array_equal(H, c)


def test_output_in_unit_range(wide):
    imgs = crops(wide, [0, 150, 300], 200)
    imgs[1] = imgs[1] * 0.5
    pano, _ = compose_many(imgs, [np.eye(3), shift(150.0), shift(300.0)])
    assert pano.min() >= 0 and pano.max() <= 1 and np.all(np.isfinite(pano))


def test_single_image_is_returned_unchanged(textured):
    pano, info = compose_many([textured], [np.eye(3)])
    assert np.abs(pano - textured).max() < 1e-12
    assert info['gains'] == [1.0]


def test_rejects_mismatched_lengths(textured):
    with pytest.raises(ValueError, match='one homography per image'):
        compose_many([textured, textured], [np.eye(3)])


def test_rejects_empty_list():
    with pytest.raises(ValueError, match='at least one image'):
        compose_many([], [])


def test_rejects_when_no_reference_has_identity(textured):
    with pytest.raises(ValueError, match='identity'):
        compose_many([textured, textured], [shift(1.0), shift(5.0)])


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_rejects_non_finite_homography(textured, bad):
    H = shift(10.0)
    H[0, 2] = bad
    with pytest.raises(ValueError, match='finite'):
        compose_many([textured, textured], [np.eye(3), H])


def test_rejects_wrong_homography_shape(textured):
    with pytest.raises(ValueError, match='3x3'):
        compose_many([textured, textured], [np.eye(3), np.eye(2)])


def test_rejects_unknown_mode(textured):
    with pytest.raises(ValueError, match='unknown blend mode'):
        compose_many([textured], [np.eye(3)], mode='pyramidd')


def test_canvas_guard_still_applies(textured):
    with pytest.raises(ValueError, match='too large'):
        compose_many([textured, textured], [np.eye(3), shift(20000.0, 20000.0)])
