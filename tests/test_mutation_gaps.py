"""Tests added after a mutation check showed behaviours no test was guarding."""
import numpy as np
import pytest

from features import match
from stitch import compose, estimate_pair, load
from synth import make_pair
from warp import canvas_for, warp_to_canvas
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / 'data' / 'base'


def test_canvas_for_accepts_large_translation():
    far = np.array([[1, 0, 3000.0], [0, 1, 0], [0, 0, 1]])
    T, size = canvas_for([(100, 200), (100, 200)], [np.eye(3), far])
    assert size == (100, 3200)


def test_warp_accepts_large_translation(rng):
    img = rng.random((10, 12, 3))
    out, valid = warp_to_canvas(img, np.array([[1, 0, 3000.0], [0, 1, 0], [0, 0, 1]]), (10, 3012))
    assert valid.sum() == 120 and np.allclose(out[:, 3000:], img)


def test_canvas_size_limit_is_enforced_with_its_own_message():
    far = np.array([[1, 0, 5000.0], [0, 1, 4000.0], [0, 0, 1]])
    with pytest.raises(ValueError, match='too large'):
        canvas_for([(100, 200), (100, 200)], [np.eye(3), far])


def test_match_keeps_only_mutual_nearest_neighbours(rng):
    x = rng.normal(size=(1, 64))
    da = np.vstack([x + 0.01 * rng.normal(size=(1, 64)), x + 0.02 * rng.normal(size=(1, 64))])
    db = np.vstack([x, 30 * rng.normal(size=(3, 64))])
    m = match(da, db)
    assert len(m) == 1 and tuple(m[0]) == (0, 0)


def test_estimate_pair_rejects_alignment_with_fewer_than_12_inliers():
    base = load(BASE / 'lab7.jpg', width=0)
    a, b, _ = make_pair(base, size=(260, 330), rot_deg=15, seed=0)
    H, _, info = estimate_pair(a, b)
    assert 4 <= info['inliers'] < 12
    assert H is None


def test_compose_applies_the_gain_to_the_second_image():
    base = load(BASE / 'lab7.jpg', width=0)
    a, b, H_true = make_pair(base, size=(260, 330), jitter=5, gain=1.0, noise=0.0, seed=2)
    reference, _ = compose(a, b, H_true, mode='overwrite', gain=False)
    corrected, info = compose(a, b * 0.7, H_true, mode='overwrite', gain=True)
    uncorrected, _ = compose(a, b * 0.7, H_true, mode='overwrite', gain=False)
    assert info['gain'] == pytest.approx(1 / 0.7, rel=0.02)
    assert np.abs(corrected - reference).mean() < 0.01
    assert np.abs(uncorrected - reference).mean() > 5 * np.abs(corrected - reference).mean()
