"""Reproduction tests for defects found by the adversarial review of imfilter/harris/features/stitch."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from harris import detect_corners, max_filter
from imfilter import gaussian_1d, gaussian_blur, to_gray
from stitch import compose, load, plausible_h, save

CODE = Path(__file__).resolve().parent.parent / 'code'


@pytest.mark.parametrize('sigma', [0, -1, 1e-200, np.nan, np.inf])
def test_gaussian_rejects_invalid_sigma_with_clear_error(sigma):
    with pytest.raises(ValueError, match='sigma'):
        gaussian_1d(sigma)
    with pytest.raises(ValueError, match='sigma'):
        gaussian_blur(np.ones((10, 10)), sigma)


def test_max_filter_accepts_integer_arrays():
    R = np.arange(30).reshape(5, 6)
    assert np.array_equal(max_filter(R, 1), max_filter(R.astype(float), 1))


def test_detect_corners_with_zero_border_still_finds_corners(textured):
    pts, _ = detect_corners(to_gray(textured), border=0)
    h, w = textured.shape[:2]
    assert len(pts) > 20
    assert pts.min() >= 0.5 and pts[:, 0].max() <= w - 1.5 and pts[:, 1].max() <= h - 1.5


def test_plausible_h_accepts_small_motion_and_rejects_wild_ones():
    shape = (300, 400)
    assert plausible_h(np.array([[1.02, 0.03, 150.0], [-0.03, 0.98, 5.0], [1e-5, 0, 1.0]]), shape)
    assert not plausible_h(np.diag([7.5, 7.5, 1.0]), shape)                       # huge zoom
    assert not plausible_h(np.diag([0.1, 0.1, 1.0]), shape)                       # collapse
    assert not plausible_h(np.array([[-1, 0, 400.0], [0, 1, 0], [0, 0, 1]]), shape)   # mirror
    assert not plausible_h(np.array([[1, 0, 0], [0, 1, 0], [-0.005, 0, 1.0]]), shape)  # horizon in image
    assert not plausible_h(np.full((3, 3), np.nan), shape)


def test_compose_rejects_unknown_blend_mode(rng):
    a = rng.random((30, 40, 3))
    with pytest.raises(ValueError, match='blend'):
        compose(a, a, np.eye(3), mode='pyramidd')


@pytest.mark.skipif(sys.platform == 'win32', reason='chmod cannot make a folder read-only on Windows')
def test_save_raises_when_the_file_cannot_be_written(tmp_path, rng):
    ro = tmp_path / 'ro'
    ro.mkdir()
    os.chmod(ro, 0o500)
    try:
        with pytest.raises(OSError):
            save(ro / 'x.jpg', rng.random((10, 10, 3)))
    finally:
        os.chmod(ro, 0o700)


def test_load_and_save_work_with_non_ascii_paths(tmp_path, rng):
    p = tmp_path / '實驗 données' / 'ö.png'
    img = (rng.random((20, 30, 3)) * 255).round() / 255
    save(p, img)
    assert np.allclose(load(p), img, atol=1 / 255)


@pytest.mark.parametrize('width', [0, -5])
def test_load_treats_non_positive_width_as_no_resize(width, tmp_path, rng):
    save(tmp_path / 'a.png', rng.random((20, 30, 3)))
    assert load(tmp_path / 'a.png', width=width).shape == (20, 30, 3)


@pytest.mark.skipif(sys.platform == 'win32', reason='chmod cannot make a folder read-only on Windows')
def test_cli_exits_cleanly_when_output_cannot_be_written(tmp_path):
    base = Path(__file__).resolve().parent.parent / 'data' / 'synth' / 'lab7'
    ro = tmp_path / 'ro'
    ro.mkdir()
    os.chmod(ro, 0o500)
    try:
        r = subprocess.run([sys.executable, str(CODE / 'stitch.py'), str(base / 'a.jpg'), str(base / 'b.jpg'),
                            '--out', str(ro)], capture_output=True, text=True)
    finally:
        os.chmod(ro, 0o700)
    assert r.returncode != 0 and 'Traceback' not in r.stderr and 'FAILED' in r.stderr


# --- cross-model review 2026-11-25 ---

def test_match_accepts_a_single_query_descriptor():
    from features import match
    out = match(np.zeros((1, 64)), np.array([np.zeros(64), np.ones(64)]))
    assert out.tolist() == [[0, 0]]


def test_cli_failure_message_is_one_line_even_with_newline_in_filename(tmp_path):
    r = subprocess.run([sys.executable, str(CODE / 'stitch.py'), 'missing\nfile', 'other.png',
                        '--out', str(tmp_path / 'out')], capture_output=True, text=True)
    assert r.returncode == 1
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith('FAILED: ')
