"""Reproduction tests for defects found by the second adversarial review cycle."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from harris import detect_corners
from homography import ransac
from stitch import load, plausible_h, save
from warp import canvas_for

CODE = Path(__file__).resolve().parent.parent / 'code'
SYNTH = Path(__file__).resolve().parent.parent / 'data' / 'synth' / 'lab7'


def test_ransac_does_not_overflow_when_inlier_ratio_is_tiny(rng):
    src = rng.uniform(0, 1000, (60000, 2))
    dst = rng.uniform(0, 1000, (60000, 2))
    H, inl, iters = ransac(src, dst, thresh=1e-3, max_iters=50)
    assert iters <= 50 and inl.shape == (60000,)


def test_load_raises_value_error_for_empty_file(tmp_path):
    (tmp_path / 'empty.jpg').write_bytes(b'')
    with pytest.raises(ValueError):
        load(tmp_path / 'empty.jpg')


def test_load_raises_value_error_for_non_image_file(tmp_path):
    (tmp_path / 'text.jpg').write_text('not an image')
    with pytest.raises(ValueError):
        load(tmp_path / 'text.jpg')


def test_load_keeps_at_least_one_row_when_downscaling_a_thin_image(tmp_path):
    cv2.imwrite(str(tmp_path / 'thin.png'), np.full((1, 1600, 3), 128, np.uint8))
    assert load(tmp_path / 'thin.png', width=800).shape == (1, 800, 3)


@pytest.mark.parametrize('name', ['noext', 'a.xyz'])
def test_save_raises_os_error_for_unsupported_extension(name, tmp_path, rng):
    with pytest.raises(OSError):
        save(tmp_path / name, rng.random((8, 8, 3)))


def test_horizon_check_is_invariant_to_the_scale_of_h():
    shapes = [(100, 100)]
    T1, s1 = canvas_for(shapes, [np.eye(3)])
    T2, s2 = canvas_for(shapes, [1e-10 * np.eye(3)])
    assert s1 == s2 and np.allclose(T1, T2)
    assert plausible_h(1e-10 * np.eye(3), (100, 100)) and plausible_h(-3.0 * np.eye(3), (100, 100))


def test_detect_corners_respects_border_after_subpixel_refinement():
    for seed in range(40):
        g = np.random.default_rng(seed).random((90, 110))
        pts, _ = detect_corners(g, border=20, n_max=500)
        assert len(pts) > 0
        assert pts[:, 0].min() >= 20 and pts[:, 0].max() <= 110 - 1 - 20
        assert pts[:, 1].min() >= 20 and pts[:, 1].max() <= 90 - 1 - 20


@pytest.mark.parametrize('n_max', [0, -1])
def test_detect_corners_returns_nothing_for_non_positive_n_max(n_max, rng):
    pts, s = detect_corners(rng.random((90, 110)), n_max=n_max)
    assert pts.shape == (0, 2) and s.shape == (0,)


def run_cli(*args):
    return subprocess.run([sys.executable, str(CODE / 'stitch.py'), *map(str, args)], capture_output=True, text=True)


def test_cli_fails_cleanly_for_empty_input_file(tmp_path):
    (tmp_path / 'empty.jpg').write_bytes(b'')
    r = run_cli(tmp_path / 'empty.jpg', SYNTH / 'b.jpg', '--out', tmp_path / 'out')
    assert r.returncode != 0 and 'FAILED' in r.stderr and 'Traceback' not in r.stderr


def test_cli_leaves_no_panorama_when_a_later_output_cannot_be_written(tmp_path):
    out = tmp_path / 'out'
    (out / 'pair_metrics.json').mkdir(parents=True)          # a directory where the metrics file goes
    r = run_cli(SYNTH / 'a.jpg', SYNTH / 'b.jpg', '--out', out)
    assert r.returncode != 0 and 'FAILED' in r.stderr and 'Traceback' not in r.stderr
    assert not (out / 'pair_pano.jpg').exists() and not (out / 'pair_matches.png').exists()


def test_cli_removes_stale_outputs_of_an_earlier_run_when_it_fails(tmp_path):
    out = tmp_path / 'out'
    assert run_cli(SYNTH / 'a.jpg', SYNTH / 'b.jpg', '--out', out).returncode == 0
    assert (out / 'pair_pano.jpg').exists()
    flat = tmp_path / 'flat.png'
    cv2.imwrite(str(flat), np.full((120, 160, 3), 128, np.uint8))
    assert run_cli(flat, flat, '--out', out).returncode != 0
    assert not (out / 'pair_pano.jpg').exists() and not (out / 'pair_metrics.json').exists()
