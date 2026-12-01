from pathlib import Path

import numpy as np
import pytest

from eval_m1 import corner_error
from stitch import compose_many, estimate_chain, estimate_pair, load
from synth import make_chain
from warp import warp_to_canvas

BASE = Path(__file__).resolve().parent.parent / 'data' / 'base'
SIZE = (300, 400)


@pytest.fixture(scope='module')
def sea():
    return load(BASE / 'sea.jpg', width=0)


def chain_error(imgs, Hs, H_true):
    return float(np.mean([corner_error(H, T, im.shape) for im, H, T in zip(imgs, Hs, H_true)]))


# make_chain

@pytest.mark.parametrize('n', [2, 3, 4, 5])
def test_make_chain_centre_is_identity_and_shifts_are_even(sea, n):
    imgs, Hs = make_chain(sea, n, size=SIZE, overlap=0.5, noise=0.0)
    c = n // 2
    assert len(imgs) == len(Hs) == n
    assert all(im.shape == (*SIZE, 3) for im in imgs)
    assert np.allclose(Hs[c], np.eye(3))
    step = round(SIZE[1] * 0.5)
    for i, H in enumerate(Hs):
        assert np.allclose(H, [[1, 0, (i - c) * step], [0, 1, 0], [0, 0, 1]], atol=1e-9)


def test_make_chain_true_homographies_reproduce_the_centre_view(sea):
    imgs, Hs = make_chain(sea, 3, size=SIZE, overlap=0.4, rot_deg=4, scale=1.05, noise=0.0, seed=2)
    centre = imgs[1]
    for i in (0, 2):
        out, valid = warp_to_canvas(imgs[i], Hs[i], centre.shape[:2])
        assert valid.mean() > 0.2
        assert np.abs(out - centre)[valid].mean() < 0.02


def test_make_chain_applies_gain_cumulatively_from_the_centre(sea):
    imgs, _ = make_chain(sea, 3, size=SIZE, gain=1.2, noise=0.0)
    flat, _ = make_chain(sea, 3, size=SIZE, gain=1.0, noise=0.0)
    assert np.allclose(imgs[1], flat[1])
    assert imgs[2].mean() > flat[2].mean() * 1.1
    assert imgs[0].mean() < flat[0].mean() * 0.95


def test_make_chain_is_deterministic_and_rejects_oversized_requests(sea):
    a, _ = make_chain(sea, 3, size=SIZE, jitter=5, seed=3)
    b, _ = make_chain(sea, 3, size=SIZE, jitter=5, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    with pytest.raises(ValueError):
        make_chain(sea, 8, size=SIZE)
    with pytest.raises(ValueError):
        make_chain(sea, 1, size=SIZE)


# estimate_chain

CASES = [
    ('shift 35%', dict(overlap=0.35)),
    ('shift 30%', dict(overlap=0.30)),
    ('shift 40%', dict(overlap=0.40)),
    ('rotation 5 deg/pair', dict(overlap=0.40, rot_deg=5)),
    ('gain 1.2/image', dict(overlap=0.40, gain=1.2, noise=0.02)),
]


@pytest.mark.parametrize('n', [3, 4])
@pytest.mark.parametrize('name,kw', CASES, ids=[c[0] for c in CASES])
def test_chain_corner_error_below_5_px(sea, n, name, kw):
    imgs, H_true = make_chain(sea, n, size=SIZE, seed=1, **kw)
    Hs = estimate_chain(imgs)
    assert len(Hs) == n
    assert np.allclose(Hs[n // 2], np.eye(3))
    err = chain_error(imgs, Hs, H_true)
    print('CHAIN n=%d %-20s %.3f px' % (n, name, err))
    assert err < 5.0


def test_chain_output_feeds_compose_many(sea):
    imgs, _ = make_chain(sea, 3, size=SIZE, overlap=0.4, seed=1)
    pano, info = compose_many(imgs, estimate_chain(imgs))
    assert info['reference'] == 1
    assert pano.shape[1] > imgs[0].shape[1] * 2 and pano.shape[0] >= imgs[0].shape[0]
    assert np.isfinite(pano).all()


def test_two_images_reduce_to_the_pairwise_result(sea):
    imgs, _ = make_chain(sea, 2, size=SIZE, overlap=0.4, rot_deg=3, seed=1)
    Hs = estimate_chain(imgs, seed=0)
    H_ab, _, _ = estimate_pair(imgs[0], imgs[1], seed=0)
    assert np.allclose(Hs[1], np.eye(3))
    expected = np.linalg.inv(H_ab)
    assert np.abs(Hs[0] - expected / expected[2, 2]).max() < 1e-9


def test_single_image_is_identity(sea):
    assert np.allclose(estimate_chain([sea[:300, :400]])[0], np.eye(3))


def test_empty_input_rejected():
    with pytest.raises(ValueError, match='at least one image'):
        estimate_chain([])


def test_chain_does_not_modify_inputs(sea):
    imgs, _ = make_chain(sea, 3, size=SIZE, overlap=0.4, seed=1)
    before = [im.copy() for im in imgs]
    estimate_chain(imgs)
    assert all(np.array_equal(a, b) for a, b in zip(imgs, before))


@pytest.mark.parametrize('bad,pair', [(0, (0, 1)), (2, (1, 2))])
def test_failing_pair_is_named(sea, bad, pair):
    imgs, _ = make_chain(sea, 3, size=SIZE, overlap=0.4, seed=1)
    other = load(BASE / 'lab7.jpg', width=0)[:300, :400]
    imgs[bad] = other
    with pytest.raises(ValueError) as e:
        estimate_chain(imgs)
    assert 'pair (%d, %d)' % pair in str(e.value)
    assert 'inliers' in str(e.value)


def test_non_overlapping_pair_is_named(sea):
    imgs, _ = make_chain(sea, 4, size=SIZE, overlap=0.4, seed=1)
    # shift view 3 far away: take a crop from the left edge of the base, no overlap with view 2
    imgs[3] = sea[500:800, :400].copy()
    with pytest.raises(ValueError, match=r'pair \(2, 3\)'):
        estimate_chain(imgs)


# --- cross-model review 2026-11-25 ---

def test_chain_homographies_rejects_a_singular_link_naming_its_pair():
    from stitch import ChainError, chain_homographies
    with pytest.raises(ChainError) as e:
        chain_homographies([np.eye(3), np.diag([0.0, 1.0, 1.0])])
    assert e.value.pair == (1, 2) and e.value.index == 2
