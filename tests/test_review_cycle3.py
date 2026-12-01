"""Reproduction tests for defects found by the third adversarial review cycle."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import stitch
from blend import blend_feather, blend_overwrite
from stitch import (chain_homographies, compose_many, estimate_chain, failure_reason, find_reference,
                    load)
from synth import make_chain

CODE = Path(__file__).resolve().parent.parent / 'code'
BASE = Path(__file__).resolve().parent.parent / 'data' / 'base'
FAIL_MARK = 'FAILED: '


def write(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)[..., ::-1])


def run_cli(*args, cwd=None):
    return subprocess.run([sys.executable, str(CODE / 'stitch.py'), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd)


def shift(dx, dy=0.0):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


@pytest.fixture(scope='module')
def chain3():
    sea = load(BASE / 'sea.jpg', width=0)
    imgs, _ = make_chain(sea, 3, size=(300, 400), overlap=0.4, seed=1)
    return imgs


# 1. an input that is also an output of the run must not be deleted

def test_cli_input_that_is_an_output_fails_cleanly_and_is_kept(chain3, tmp_path):
    write(tmp_path / 'out2' / 'pair_pano.jpg', chain3[0])
    write(tmp_path / 'in' / 'c4.png', chain3[1])
    before = (tmp_path / 'out2' / 'pair_pano.jpg').read_bytes()
    r = run_cli(tmp_path / 'out2' / 'pair_pano.jpg', tmp_path / 'in' / 'c4.png',
                '--out', tmp_path / 'out2', '--name', 'pair')
    assert r.returncode == 1 and 'Traceback' not in r.stderr and r.stdout == ''
    assert r.stderr.strip() == '%sinput %s is also an output of this run' % (
        FAIL_MARK, tmp_path / 'out2' / 'pair_pano.jpg')
    assert (tmp_path / 'out2' / 'pair_pano.jpg').read_bytes() == before


def test_cli_input_that_is_an_output_is_found_through_relative_paths_and_symlinks(chain3, tmp_path):
    write(tmp_path / 'out2' / 'p_pano.jpg', chain3[0])
    write(tmp_path / 'in' / 'a.png', chain3[1])
    write(tmp_path / 'in' / 'b.png', chain3[2])
    (tmp_path / 'link.png').symlink_to(tmp_path / 'out2' / 'p_matches.png')
    write(tmp_path / 'out2' / 'p_matches.png', chain3[2])
    r = run_cli('in/a.png', 'in/b.png', 'in/../out2/p_pano.jpg', '--out', 'out2/.', '--name', 'p',
                cwd=tmp_path)
    assert r.returncode == 1 and 'is also an output of this run' in r.stderr
    assert (tmp_path / 'out2' / 'p_pano.jpg').is_file() and (tmp_path / 'out2' / 'p_matches.png').is_file()
    r = run_cli('in/a.png', 'link.png', '--out', 'out2', '--name', 'p', cwd=tmp_path)
    assert r.returncode == 1 and 'link.png is also an output of this run' in r.stderr
    assert (tmp_path / 'out2' / 'p_matches.png').is_file()


def test_cli_stale_outputs_are_still_removed_when_no_input_is_an_output(chain3, tmp_path):
    out = tmp_path / 'out'
    for n in ('t_pano.jpg', 't_matches.png', 't_metrics.json'):
        (out).mkdir(exist_ok=True)
        (out / n).write_text('stale')
    flat = np.full((100, 120, 3), 0.5)
    write(tmp_path / 'in' / 'f.png', flat)
    r = run_cli(tmp_path / 'in' / 'f.png', tmp_path / 'in' / 'f.png', '--out', out, '--name', 't')
    assert r.returncode == 1 and r.stderr.startswith(FAIL_MARK)
    assert list(out.iterdir()) == []


# 2. two-image failure mirrors the N-image message

def test_cli_two_image_failure_names_pair_and_files_and_prints_nothing_on_stdout(tmp_path):
    a, b = BASE / 'lab7.jpg', BASE / 'sea.jpg'
    r = run_cli(a, b, '--out', tmp_path / 'out', '--width', 400)
    lines = r.stderr.strip().splitlines()
    assert r.returncode == 1 and r.stdout == '' and len(lines) == 1 and 'Traceback' not in r.stderr
    assert lines[0].startswith('FAILED: pair (0, 1) %s -> %s: ' % (a, b))
    assert 'inliers' in lines[0]
    assert not (tmp_path / 'out').exists() or list((tmp_path / 'out').iterdir()) == []


# 3+4. compose_many, blend_feather, blend_overwrite validate their input

def good(n=2):
    r = np.random.default_rng(3)
    return [r.random((20, 30, 3)) for _ in range(n)], [np.eye(3), shift(10.0)][:n]


def nan_img():
    im = np.full((20, 30, 3), 0.5)
    im[3, 4, 1] = np.nan
    return im


def inf_img():
    im = np.full((20, 30, 3), 0.5)
    im[3, 4, 1] = np.inf
    return im


BAD_IMAGES = [
    ('nan', nan_img(), 'finite'),
    ('inf', inf_img(), 'finite'),
    ('uint8', (np.full((20, 30, 3), 128)).astype(np.uint8), 'float'),
    ('int', np.full((20, 30, 3), 1), 'float'),
    ('range_high', np.full((20, 30, 3), 255.0), r'\[0, 1\]'),
    ('range_low', np.full((20, 30, 3), -0.5), r'\[0, 1\]'),
    ('2d', np.full((20, 30), 0.5), 'H x W x 3'),
    ('1ch', np.full((20, 30, 1), 0.5), 'H x W x 3'),
    ('4ch', np.full((20, 30, 4), 0.5), 'H x W x 3'),
    ('none', None, 'array'),
    ('list', [[0.5]], 'array'),
    ('zero_rows', np.zeros((0, 30, 3)), 'empty'),
    ('zero_cols', np.zeros((20, 0, 3)), 'empty'),
]


@pytest.mark.parametrize('mode', ['feather', 'overwrite', 'pyramid'])
@pytest.mark.parametrize('name,bad,word', BAD_IMAGES, ids=[b[0] for b in BAD_IMAGES])
@pytest.mark.parametrize('idx', [0, 1])
def test_compose_many_rejects_bad_image_and_names_its_index(mode, name, bad, word, idx):
    imgs, Hs = good()
    imgs[idx] = bad
    with pytest.raises(ValueError, match=word) as e:
        compose_many(imgs, Hs, mode)
    assert 'image %d' % idx in str(e.value)


def test_compose_many_accepts_values_within_tolerance_of_the_unit_range():
    imgs, Hs = good()
    imgs[0] = np.clip(imgs[0], 0, 1) * (1 + 1e-9)
    imgs[1] = imgs[1] - 1e-9
    pano, _ = compose_many(imgs, Hs)
    assert np.isfinite(pano).all()


def test_compose_many_accepts_float32_images():
    imgs, Hs = good()
    pano, _ = compose_many([im.astype(np.float32) for im in imgs], Hs)
    assert np.isfinite(pano).all()


def test_compose_many_rejects_mixed_channels_and_names_the_odd_image():
    imgs, Hs = good(3)
    imgs[2] = imgs[2][..., :1]
    with pytest.raises(ValueError, match='image 2'):
        compose_many(imgs, Hs + [shift(20.0)], 'feather')


@pytest.mark.parametrize('imgs,Hs', [
    ([], []),
    (None, []),
    ([np.full((20, 30, 3), 0.5)], [np.eye(3), np.eye(3)]),
    ([np.full((20, 30, 3), 0.5)] * 2, [np.eye(3)]),
])
def test_compose_many_rejects_empty_none_and_length_mismatch(imgs, Hs):
    with pytest.raises(ValueError):
        compose_many(imgs, Hs)


def test_compose_many_rejects_non_sequence_homographies():
    imgs, _ = good()
    with pytest.raises(ValueError):
        compose_many(imgs, None)


@pytest.mark.parametrize('fn', [blend_feather, blend_overwrite])
@pytest.mark.parametrize('name,bad,word', [b for b in BAD_IMAGES if b[0] not in ('uint8', 'int', 'range_high', 'range_low')],
                         ids=[b[0] for b in BAD_IMAGES if b[0] not in ('uint8', 'int', 'range_high', 'range_low')])
def test_blend_functions_reject_bad_images_and_name_the_index(fn, name, bad, word):
    imgs = [np.full((20, 30, 3), 0.5), np.full((20, 30, 3), 0.5)]
    imgs[1] = bad
    wts = [np.ones((20, 30))] * 2
    with pytest.raises(ValueError) as e:
        fn(imgs, wts)
    assert 'image 1' in str(e.value)


@pytest.mark.parametrize('fn', [blend_feather, blend_overwrite])
def test_blend_functions_reject_empty_and_mismatched_lists(fn):
    one = [np.full((20, 30, 3), 0.5)]
    with pytest.raises(ValueError):
        fn([], [])
    with pytest.raises(ValueError):
        fn(None, [])
    with pytest.raises(ValueError):
        fn(one * 2, [np.ones((20, 30))])
    with pytest.raises(ValueError):
        fn(one, [np.ones((20, 30))] * 2)


@pytest.mark.parametrize('fn', [blend_feather, blend_overwrite])
def test_blend_functions_reject_mixed_shapes(fn):
    imgs = [np.full((20, 30, 3), 0.5), np.full((20, 30, 1), 0.5)]
    with pytest.raises(ValueError, match='image 1'):
        fn(imgs, [np.ones((20, 30))] * 2)


@pytest.mark.parametrize('fn,bad', [(blend_feather, np.nan), (blend_feather, np.inf), (blend_feather, -1.0),
                                    (blend_overwrite, np.nan), (blend_overwrite, np.inf)],
                         ids=['feather-nan', 'feather-inf', 'feather-negative', 'overwrite-nan', 'overwrite-inf'])
def test_blend_functions_reject_bad_weights_and_name_the_index(fn, bad):
    imgs = [np.full((20, 30, 3), 0.5)] * 2
    w = np.ones((20, 30))
    w2 = w.copy()
    w2[5, 5] = bad
    with pytest.raises(ValueError, match='(weight|mask) 1'):
        fn(imgs, [w, w2])


@pytest.mark.parametrize('fn', [blend_feather, blend_overwrite])
def test_blend_functions_reject_weight_of_wrong_shape_and_none(fn):
    imgs = [np.full((20, 30, 3), 0.5)] * 2
    with pytest.raises(ValueError, match='1'):
        fn(imgs, [np.ones((20, 30)), np.ones((20, 29))])
    with pytest.raises(ValueError, match='1'):
        fn(imgs, [np.ones((20, 30)), None])


# 5. find_reference tolerance is relative

@pytest.mark.parametrize('off', [2e-12, 9e-13])
def test_find_reference_tolerates_rounding_noise_next_to_large_translations(off):
    ref = np.eye(3)
    ref[0, 2] = off
    ref[1, 2] = -off
    assert find_reference([shift(12000.0), ref, shift(-12000.0)]) == 1


def test_find_reference_tolerates_noise_after_a_large_translation_round_trip():
    T = shift(12000.0, -7000.0)
    ref = T @ np.linalg.inv(T)
    assert find_reference([T, ref]) == 1


def test_find_reference_scale_free_and_still_rejects_real_offsets():
    assert find_reference([shift(5.0), 7.0 * np.eye(3)]) == 1
    assert find_reference([shift(5.0), -2.0 * np.eye(3)]) == 1
    with pytest.raises(ValueError, match='identity'):
        find_reference([shift(1e-3), shift(5.0)])
    with pytest.raises(ValueError, match='identity'):
        find_reference([np.zeros((3, 3)), shift(5.0)])
    tiny = np.eye(3)
    tiny[2, 2] = 1e-20                       # H[2,2] tiny relative to the other entries
    with pytest.raises(ValueError, match='identity'):
        find_reference([tiny])


def test_find_reference_first_identity_wins():
    near = np.eye(3)
    near[0, 2] = 1e-13
    assert find_reference([shift(3.0), near, np.eye(3)]) == 1
    assert find_reference([np.eye(3), np.eye(3)]) == 0
    assert 'first' in find_reference.__doc__


def test_compose_many_accepts_reference_with_rounding_noise():
    imgs, _ = good()
    ref = np.eye(3)
    ref[0, 2] = 2e-12
    pano, info = compose_many(imgs, [ref, shift(10.0)], 'overwrite')
    assert info['reference'] == 0 and np.isfinite(pano).all()


# 6. chain_homographies guards H / H[2, 2]

def tiny_h(v=1e-20):
    H = np.eye(3)
    H[2, 2] = v
    return H


@pytest.mark.parametrize('v', [1e-20, 0.0, np.nan, np.inf])
def test_chain_homographies_rejects_tiny_or_non_finite_h22_and_names_the_index(v):
    with pytest.raises(ValueError) as e:
        chain_homographies([shift(5.0), tiny_h(v)])      # 3 images, reference 1; image 2 is bad
    assert 'chain index 2' in str(e.value) and 'pair (1, 2)' in str(e.value)


def test_chain_homographies_rejects_bad_h_on_the_left_side_too():
    with pytest.raises(ValueError) as e:
        chain_homographies([np.array([[1, 0, 0], [0, 1, 0], [0, 0, np.nan]]), shift(5.0)])
    assert 'chain index 0' in str(e.value) and 'pair (0, 1)' in str(e.value)


def test_chain_homographies_singular_left_neighbour_is_named():
    with pytest.raises(ValueError) as e:
        chain_homographies([np.zeros((3, 3)), shift(5.0)])
    assert 'chain index 0' in str(e.value)


def test_chain_homographies_still_normalises_good_chains():
    Hs = chain_homographies([2.0 * shift(-5.0), 3.0 * shift(7.0)])
    assert np.allclose(Hs[1], np.eye(3)) and np.allclose(Hs[2], shift(7.0))
    assert np.allclose(Hs[0], shift(5.0))


def fake_pair(bad_H):
    def fake(img_a, img_b, **kw):
        return bad_H, {'pa': np.zeros((0, 2)), 'pb': np.zeros((0, 2)), 'inliers': np.zeros(0, bool)}, \
            {'inliers': 99, 'matches': 99}
    return fake


def test_estimate_chain_reports_degenerate_chain_as_failed_pair(monkeypatch):
    monkeypatch.setattr(stitch, 'estimate_pair', fake_pair(tiny_h()))
    imgs = [np.full((50, 60, 3), 0.5)] * 3
    with pytest.raises(ValueError, match=r'pair \(\d, \d\)') as e:
        estimate_chain(imgs)
    assert 'chain index' in str(e.value)


def test_cli_degenerate_chain_is_a_failed_line_naming_pair_and_files(monkeypatch, chain3, tmp_path):
    monkeypatch.setattr(stitch, 'estimate_pair', fake_pair(tiny_h()))
    paths = []
    for i, im in enumerate(chain3):
        write(tmp_path / 'in' / ('v%d.png' % i), im)
        paths.append(str(tmp_path / 'in' / ('v%d.png' % i)))
    monkeypatch.setattr(sys, 'argv', ['stitch.py', *paths, '--out', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as e:
        stitch.main()
    msg = str(e.value)
    assert msg.startswith('FAILED: pair (') and ' -> ' in msg and 'chain index' in msg
    i = int(msg.split('pair (')[1][0])
    assert '%s -> %s' % (paths[i], paths[i + 1]) in msg
    assert not (tmp_path / 'out').exists() or list((tmp_path / 'out').iterdir()) == []


# 10. images with (almost) no corners are named

def test_failure_reason_names_the_file_with_too_few_corners():
    info = {'inliers': 0, 'corners_a': 0, 'corners_b': 300}
    assert failure_reason(info, ['a.png', 'b.png']) == 'too few corners in a.png (0 found)'
    info = {'inliers': 0, 'corners_a': 300, 'corners_b': 5}
    assert failure_reason(info, ['a.png', 'b.png']) == 'too few corners in b.png (5 found)'
    info = {'inliers': 0, 'corners_a': 2, 'corners_b': 3}
    r = failure_reason(info, ['a.png', 'b.png'])
    assert 'a.png (2 found)' in r and 'b.png (3 found)' in r


def test_failure_reason_keeps_the_overlap_message_when_corners_are_plentiful():
    r = failure_reason({'inliers': 3, 'corners_a': 500, 'corners_b': 500}, ['a.png', 'b.png'])
    assert r == 'only 3 inliers (need 12); images may not overlap enough'
    assert failure_reason({'inliers': 3, 'corners_a': 0, 'corners_b': 0, 'rejected': 'implausible homography'},
                          ['a', 'b']) == 'implausible homography'


def test_cli_flat_image_is_named_as_having_too_few_corners(chain3, tmp_path):
    write(tmp_path / 'flat.png', np.full((300, 400, 3), 0.5))
    write(tmp_path / 'tex.png', chain3[0])
    r = run_cli(tmp_path / 'tex.png', tmp_path / 'flat.png', '--out', tmp_path / 'out')
    assert r.returncode == 1 and r.stdout == ''
    assert 'too few corners in %s (0 found)' % (tmp_path / 'flat.png') in r.stderr
    assert 'may not overlap' not in r.stderr


def test_cli_small_image_is_named_as_having_too_few_corners(chain3, tmp_path):
    write(tmp_path / 'tiny.png', chain3[0][:40, :40])          # 40 px side: no room for the 20 px border
    write(tmp_path / 'tex.png', chain3[0])
    r = run_cli(tmp_path / 'tex.png', tmp_path / 'tiny.png', '--out', tmp_path / 'out')
    assert r.returncode == 1
    assert 'too few corners in %s (0 found)' % (tmp_path / 'tiny.png') in r.stderr


def test_cli_many_images_names_the_flat_file_too(chain3, tmp_path):
    for i, im in enumerate([chain3[0], np.full((300, 400, 3), 0.5), chain3[2]]):
        write(tmp_path / ('v%d.png' % i), im)
    r = run_cli(*[tmp_path / ('v%d.png' % i) for i in range(3)], '--out', tmp_path / 'out')
    assert r.returncode == 1 and 'FAILED: pair (0, 1) ' in r.stderr
    assert 'too few corners in %s (0 found)' % (tmp_path / 'v1.png') in r.stderr


def test_estimate_chain_names_the_flat_image(chain3):
    imgs = [chain3[0], np.full((300, 400, 3), 0.5), chain3[2]]
    with pytest.raises(ValueError, match=r'pair \(0, 1\) failed: too few corners in image 1 \(0 found\)'):
        estimate_chain(imgs)
