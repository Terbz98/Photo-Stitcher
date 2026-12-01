from pathlib import Path

import numpy as np
import pytest

from cylinder import focal_from_fov, to_cylinder
from stitch import estimate_chain, load
from synth import make_rotation_views
from homography import apply_h
from warp import bilinear

BASE = Path(__file__).resolve().parent.parent / 'data' / 'base' / 'sea.jpg'
SIZE = (300, 400)
FOV = 65.0
STEP = 35.0


@pytest.fixture(scope='module')
def sea():
    return load(BASE, width=0)


@pytest.fixture(scope='module')
def views(sea):
    f = focal_from_fov(SIZE[1], FOV)
    imgs, x0s, y0 = make_rotation_views(sea, f, 4, STEP, SIZE, noise=0.0)
    return f, imgs, x0s, y0


# --- focal_from_fov ----------------------------------------------------------------------------

def test_focal_for_90_degrees_is_half_the_width():
    assert focal_from_fov(400, 90.0) == pytest.approx(200.0)


@pytest.mark.parametrize('fov', [0.0, -10.0, 180.0, 200.0, float('nan')])
def test_focal_rejects_fov_outside_0_180(fov):
    with pytest.raises(ValueError):
        focal_from_fov(400, fov)


# --- to_cylinder -------------------------------------------------------------------------------

def test_cropped_cylinder_is_fully_valid_and_narrower_than_the_image(textured):
    f = focal_from_fov(textured.shape[1], 70.0)
    cyl, mask = to_cylinder(textured, f)
    assert mask.all()
    assert cyl.shape[2] == 3
    assert cyl.shape[0] < textured.shape[0] and cyl.shape[1] < textured.shape[1]


def test_uncropped_cylinder_keeps_full_height_with_invalid_corners(textured):
    f = focal_from_fov(textured.shape[1], 70.0)
    cyl, mask = to_cylinder(textured, f, crop=False)
    assert cyl.shape[0] == textured.shape[0]
    assert not mask[0, 0] and not mask[-1, -1] and mask[mask.shape[0] // 2].all()
    assert np.all(cyl[~mask] == 0.0)


@pytest.mark.parametrize('crop', [True, False])
def test_very_long_focal_length_is_nearly_the_identity(textured, crop):
    cyl, mask = to_cylinder(textured, 1e7, crop=crop)
    assert cyl.shape == textured.shape and mask.all()
    assert np.abs(cyl - textured).max() < 1e-3


def test_centre_column_is_unchanged_for_odd_sizes(textured):
    img = textured[:199, :259]
    cyl, mask = to_cylinder(img, 150.0, crop=False)
    assert cyl.shape[0] == 199 and cyl.shape[1] % 2 == 1
    assert np.abs(cyl[:, cyl.shape[1] // 2] - img[:, 129]).max() < 1e-12


def test_rotation_views_on_the_cylinder_are_translated_crops_of_the_scene(sea, views):
    f, imgs, x0s, y0 = views
    for img, x0 in zip(imgs, x0s):
        cyl, _ = to_cylinder(img, f)
        hc, wc = cyl.shape[:2]
        ys, xs = np.mgrid[0:hc, 0:wc]
        cx, cy = (wc - 1) / 2.0, (hc - 1) / 2.0
        truth, ok = bilinear(sea, x0 + xs - cx, y0 + ys - cy)
        assert ok.all()
        assert np.abs(cyl - truth).mean() < 0.002          # 1% focal error: up to 0.0031


def test_inputs_are_not_modified(textured):
    before = textured.copy()
    to_cylinder(textured, 200.0)
    assert np.array_equal(textured, before)


@pytest.mark.parametrize('f', [0.0, -5.0, float('nan'), float('inf')])
def test_invalid_focal_length_raises(textured, f):
    with pytest.raises(ValueError):
        to_cylinder(textured, f)


@pytest.mark.parametrize('shape', [(200, 260), (199, 259), (200, 259), (199, 260)])
def test_output_keeps_the_input_parity_and_is_centred(shape, rng):
    img = rng.random(shape + (3,))
    for crop in (True, False):
        cyl, _ = to_cylinder(img, 180.0, crop=crop)
        assert cyl.shape[0] % 2 == shape[0] % 2 and cyl.shape[1] % 2 == shape[1] % 2


def test_grey_image_is_accepted(textured):
    cyl, mask = to_cylinder(textured[..., 0], 200.0)
    assert cyl.ndim == 2 and cyl.shape == mask.shape


# --- end to end: neighbours on the cylinder differ by a translation of f * yaw step -------------

def test_chain_on_cylinders_recovers_the_yaw_step_as_a_translation(views):
    f, imgs, x0s, _ = views
    cyls = [to_cylinder(im, f)[0] for im in imgs]
    Hs = estimate_chain(cyls)
    ref = len(cyls) // 2
    c = np.array([[(cyls[0].shape[1] - 1) / 2.0, (cyls[0].shape[0] - 1) / 2.0]])
    for i, H in enumerate(Hs):
        dx, dy = (apply_h(H, c) - c)[0]
        assert dx == pytest.approx(x0s[i] - x0s[ref], abs=1.0)
        assert abs(dy) < 1.0
        assert np.abs(H[:2, :2] - np.eye(2)).max() < 0.02


# --- CLI --fov ---------------------------------------------------------------------------------

import json
import subprocess
import sys

from stitch import save

CODE = Path(__file__).resolve().parent.parent / 'code'


def run_cli(*args):
    return subprocess.run([sys.executable, str(CODE / 'stitch.py'), *map(str, args)], capture_output=True, text=True)


@pytest.fixture(scope='module')
def view_files(views, tmp_path_factory):
    d = tmp_path_factory.mktemp('rot')
    paths = []
    for i, im in enumerate(views[1]):
        p = d / ('v%d.png' % i)
        save(p, im)
        paths.append(p)
    return paths


def test_cli_fov_stitches_a_wide_turn_that_the_planar_model_cannot(view_files, tmp_path, views):
    planar = run_cli(*view_files, '--out', tmp_path, '--name', 'p')
    assert planar.returncode == 1 and planar.stderr.startswith('FAILED:')
    r = run_cli(*view_files, '--out', tmp_path, '--name', 'c', '--fov', FOV)
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path / 'c_metrics.json').read_text())
    assert m['cylinder']['fov_deg'] == FOV and m['cylinder']['focal_px'] == pytest.approx(views[0])
    assert (tmp_path / 'c_pano.jpg').is_file()


def test_cli_without_fov_records_no_cylinder(view_files, tmp_path):
    r = run_cli(*view_files[1:3], '--out', tmp_path, '--name', 'two')
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / 'two_metrics.json').read_text())['cylinder'] is None


def test_cli_rejects_a_fov_too_wide_for_the_cylinder(view_files, tmp_path):
    r = run_cli(*view_files[:2], '--out', tmp_path, '--name', 'wide', '--fov', '150')
    assert r.returncode == 1 and 'too wide' in r.stderr


@pytest.mark.parametrize('fov', ['0', '180', 'nan', '-30'])
def test_cli_rejects_bad_fov_cleanly(view_files, tmp_path, fov):
    r = run_cli(*view_files[:2], '--out', tmp_path, '--name', 'bad', '--fov', fov)
    assert r.returncode == 1 and r.stderr.startswith('FAILED:') and 'field of view' in r.stderr
    assert not list(tmp_path.glob('bad_*'))


# --- cross-model review 2026-11-25 ---

def test_crop_keeps_only_columns_whose_ray_hits_the_source():
    cyl, mask = to_cylinder(np.ones((300, 400)), 116.62754583356177, crop=True)
    assert mask.all() and cyl.shape[1] % 2 == 0 and cyl.shape[0] % 2 == 0
    assert cyl.shape[1] >= 242


def test_crop_rows_follow_the_outermost_retained_column():
    img = np.ones((300, 400))
    cyl, mask = to_cylinder(img, 123.0, crop=True)
    _, full = to_cylinder(img, 123.0, crop=False)
    assert mask.all() and cyl.shape[0] % 2 == 0
    assert cyl.shape[0] == int(full.all(axis=1).sum()) == 158
