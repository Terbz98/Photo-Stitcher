import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from homography import apply_h
from stitch import compose, estimate_pair, load
from synth import make_chain, make_pair
from warp import canvas_for, warp_to_canvas

CODE = Path(__file__).resolve().parent.parent / 'code'
BASE = Path(__file__).resolve().parent.parent / 'data' / 'base'


def write(path, rgb):
    cv2.imwrite(str(path), (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)[..., ::-1])


@pytest.fixture(scope='module')
def pair():
    base = load(BASE / 'lab7.jpg', width=0)
    return make_pair(base, size=(260, 330), jitter=10, rot_deg=3, gain=0.85, seed=1)


def run_cli(*args):
    return subprocess.run([sys.executable, str(CODE / 'stitch.py'), *map(str, args)],
                          capture_output=True, text=True)


def test_estimate_pair_recovers_known_homography_within_3_px(pair):
    a, b, H_true = pair
    H, _, info = estimate_pair(a, b)
    assert H is not None and info['inliers'] >= 12
    h, w = b.shape[:2]
    c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
    assert np.sqrt(((apply_h(H, c) - apply_h(H_true, c)) ** 2).sum(axis=1)).mean() < 3.0


def test_estimate_pair_returns_none_for_unrelated_images():
    a = load(BASE / 'lab7.jpg', width=400)
    b = load(BASE / 'sea.jpg', width=400)
    H, _, info = estimate_pair(a, b)
    assert H is None and info['inliers'] < 12


def test_estimate_pair_returns_none_for_textureless_images():
    flat = np.full((120, 160, 3), 0.5)
    H, m, info = estimate_pair(flat, flat)
    assert H is None and info['matches'] == 0


def test_estimate_pair_handles_very_small_images(rng):
    a = rng.random((60, 60, 3))
    H, _, info = estimate_pair(a, a)
    assert info['inliers'] >= 0          # must not raise


def test_compose_output_is_in_unit_range_and_does_not_modify_inputs(pair):
    a, b, H_true = pair
    a0, b0 = a.copy(), b.copy()
    pano, info = compose(a, b, H_true)
    assert pano.min() >= 0 and pano.max() <= 1 and np.all(np.isfinite(pano))
    assert np.array_equal(a, a0) and np.array_equal(b, b0)
    assert pano.shape[1] > a.shape[1]


def test_compose_gain_estimate_matches_true_brightness_ratio(pair):
    a, b, H_true = pair
    _, info = compose(a, b, H_true)
    assert info['gain'] == pytest.approx(1 / 0.85, rel=0.03)


def test_compose_with_true_homography_aligns_the_overlap():
    base = load(BASE / 'lab7.jpg', width=0)
    a, b, H_true = make_pair(base, size=(260, 330), jitter=10, rot_deg=3, gain=1.0, noise=0.0, seed=1)

    def error_inside_a(H):
        T, size = canvas_for([a.shape[:2], b.shape[:2]], [np.eye(3), H])
        a_on_canvas, mask_a = warp_to_canvas(a, T, size)
        pano, _ = compose(a, b, H, mode='feather', gain=False)
        return np.abs(pano - a_on_canvas).max(axis=2)[mask_a].mean()

    shifted = np.array([[1, 0, 8.0], [0, 1, 0], [0, 0, 1]]) @ H_true
    assert error_inside_a(H_true) < 0.01
    assert error_inside_a(shifted) > 3 * error_inside_a(H_true)


def test_load_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / 'nope.jpg')


def test_load_reads_grayscale_and_alpha_files_as_rgb(tmp_path, rng):
    g = (rng.random((40, 50)) * 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / 'g.png'), g)
    cv2.imwrite(str(tmp_path / 'a.png'), np.dstack([g, g, g, np.full_like(g, 128)]))
    for name in ('g.png', 'a.png'):
        img = load(tmp_path / name)
        assert img.shape == (40, 50, 3) and img.dtype == np.float64 and 0 <= img.min() and img.max() <= 1


def test_load_downscales_wide_images_and_keeps_narrow_ones(tmp_path, rng):
    cv2.imwrite(str(tmp_path / 'w.png'), (rng.random((100, 1000, 3)) * 255).astype(np.uint8))
    assert load(tmp_path / 'w.png', width=500).shape == (50, 500, 3)
    assert load(tmp_path / 'w.png', width=0).shape == (100, 1000, 3)
    assert load(tmp_path / 'w.png', width=2000).shape == (100, 1000, 3)


def test_cli_writes_panorama_figure_and_valid_json(pair, tmp_path):
    a, b, _ = pair
    write(tmp_path / 'a.png', a)
    write(tmp_path / 'b.png', b)
    r = run_cli(tmp_path / 'a.png', tmp_path / 'b.png', '--out', tmp_path / 'out', '--name', 't')
    assert r.returncode == 0, r.stderr
    for f in ('t_pano.jpg', 't_matches.png', 't_metrics.json'):
        assert (tmp_path / 'out' / f).stat().st_size > 0
    m = json.loads((tmp_path / 'out' / 't_metrics.json').read_text(), parse_constant=lambda c: pytest.fail(c))
    assert m['inliers'] >= 12 and len(m['H_ab']) == 3


def test_cli_stitches_images_of_different_sizes(pair, tmp_path):
    a, b, _ = pair
    write(tmp_path / 'a.png', a)
    write(tmp_path / 'b.png', b[:-30, :-40])
    r = run_cli(tmp_path / 'a.png', tmp_path / 'b.png', '--out', tmp_path / 'out')
    assert r.returncode == 0, r.stderr


def test_cli_fails_cleanly_when_images_do_not_overlap(tmp_path):
    r = run_cli(BASE / 'lab7.jpg', BASE / 'sea.jpg', '--out', tmp_path / 'out', '--width', 400)
    assert r.returncode != 0 and 'FAILED' in r.stderr and 'Traceback' not in r.stderr
    assert not (tmp_path / 'out' / 'pair_pano.jpg').exists()


def test_cli_fails_cleanly_for_textureless_and_missing_input(tmp_path):
    write(tmp_path / 'flat.png', np.full((100, 120, 3), 0.5))
    r = run_cli(tmp_path / 'flat.png', tmp_path / 'flat.png', '--out', tmp_path / 'out')
    assert r.returncode != 0 and 'Traceback' not in r.stderr
    r = run_cli(tmp_path / 'missing.png', tmp_path / 'flat.png', '--out', tmp_path / 'out')
    assert r.returncode != 0 and 'Traceback' not in r.stderr


# CLI for N >= 3 images (reference = centre image n // 2; two images keep A as reference)

SEA_SIZE = (300, 400)


@pytest.fixture(scope='module')
def chain4():
    sea = load(BASE / 'sea.jpg', width=0)
    imgs, _ = make_chain(sea, 4, size=SEA_SIZE, overlap=0.4, seed=1)
    return imgs


def write_views(folder, imgs, ext='png'):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, im in enumerate(imgs):
        p = folder / ('v%d.%s' % (i, ext))
        write(p, im)
        paths.append(p)
    return paths


def read_metrics(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda c: pytest.fail(c))


def foreign_view():
    return load(BASE / 'lab7.jpg', width=0)[:300, :400]


@pytest.mark.parametrize('blend,ext', [('feather', 'png'), ('overwrite', 'png'), ('pyramid', 'jpg'), ('seam', 'png')])
def test_cli_three_images_succeed_for_each_blend_mode(chain4, tmp_path, blend, ext):
    paths = write_views(tmp_path / 'in', chain4[:3], ext)
    out = tmp_path / 'out'
    r = run_cli(*paths, '--out', out, '--name', 't', '--blend', blend)
    assert r.returncode == 0, r.stderr
    for f in ('t_pano.jpg', 't_matches.png', 't_metrics.json'):
        assert (out / f).stat().st_size > 0
    pano = load(out / 't_pano.jpg', width=0)
    assert pano.shape[1] > chain4[0].shape[1] * 1.5
    m = read_metrics(out / 't_metrics.json')
    assert m['blend'] == blend and m['reference'] == 1
    assert m['inputs'] == [str(p) for p in paths]
    assert len(m['pairs']) == 2 and len(m['Hs_to_ref']) == 3 and len(m['gains']) == 3
    assert [p['pair'] for p in m['pairs']] == [[0, 1], [1, 2]]
    assert all(p['inliers'] >= 12 and p['matches'] >= p['inliers'] for p in m['pairs'])
    assert np.allclose(m['Hs_to_ref'][1], np.eye(3))
    assert len(m['canvas']) == 2 and m['compose_s'] >= 0


def test_cli_four_images_succeed_and_widen_the_panorama(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', chain4)
    r = run_cli(*paths, '--out', tmp_path / 'out', '--name', 'q')
    assert r.returncode == 0, r.stderr
    m = read_metrics(tmp_path / 'out' / 'q_metrics.json')
    assert m['reference'] == 2 and len(m['pairs']) == 3 and len(m['Hs_to_ref']) == 4
    assert load(tmp_path / 'out' / 'q_pano.jpg', width=0).shape[1] > chain4[0].shape[1] * 2


def test_cli_two_images_keep_first_image_as_reference_and_old_keys(pair, tmp_path):
    a, b, _ = pair
    write(tmp_path / 'a.png', a)
    write(tmp_path / 'b.png', b)
    r = run_cli(tmp_path / 'a.png', tmp_path / 'b.png', '--out', tmp_path / 'out', '--name', 't',
                '--blend', 'pyramid')
    assert r.returncode == 0, r.stderr
    m = read_metrics(tmp_path / 'out' / 't_metrics.json')
    assert 'gain' in m and len(m['H_ab']) == 3 and 'pairs' not in m


def test_cli_one_image_is_a_usage_error(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', chain4[:1])
    r = run_cli(*paths, '--out', tmp_path / 'out')
    assert r.returncode == 2 and 'Traceback' not in r.stderr
    assert not (tmp_path / 'out').exists() or not any((tmp_path / 'out').iterdir())


def test_cli_no_image_is_a_usage_error(tmp_path):
    assert run_cli('--out', tmp_path / 'out').returncode == 2


def test_cli_rejects_unknown_blend_mode(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', chain4[:3])
    assert run_cli(*paths, '--out', tmp_path / 'out', '--blend', 'bogus').returncode == 2


def test_cli_failing_middle_image_names_pair_and_files_and_leaves_no_outputs(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', [chain4[0], foreign_view(), chain4[2]])
    out = tmp_path / 'out'
    r = run_cli(*paths, '--out', out, '--name', 't')
    lines = r.stderr.strip().splitlines()
    assert r.returncode == 1 and 'Traceback' not in r.stderr and len(lines) == 1
    assert lines[0].startswith('FAILED: pair (0, 1) %s -> %s: ' % (paths[0], paths[1]))
    assert 'inliers' in lines[0]
    assert not out.exists() or list(out.iterdir()) == []


def test_cli_failing_last_pair_is_named(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', [chain4[0], chain4[1], foreign_view(), chain4[3]])
    r = run_cli(*paths, '--out', tmp_path / 'out')
    assert r.returncode == 1
    assert 'FAILED: pair (1, 2) %s -> %s: ' % (paths[1], paths[2]) in r.stderr


def test_cli_failed_run_removes_outputs_of_an_earlier_run(chain4, tmp_path):
    out = tmp_path / 'out'
    good = write_views(tmp_path / 'good', chain4[:3])
    assert run_cli(*good, '--out', out, '--name', 't').returncode == 0
    names = ('t_pano.jpg', 't_matches.png', 't_metrics.json')
    assert all((out / n).is_file() for n in names)
    bad = write_views(tmp_path / 'bad', [chain4[0], foreign_view(), chain4[2]])
    r = run_cli(*bad, '--out', out, '--name', 't')
    assert r.returncode == 1 and 'FAILED: pair (0, 1)' in r.stderr
    assert not any((out / n).exists() for n in names)


def test_cli_missing_file_among_many_is_named(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', chain4[:3])
    paths[1] = tmp_path / 'in' / 'gone.png'
    r = run_cli(*paths, '--out', tmp_path / 'out')
    assert r.returncode == 1 and 'Traceback' not in r.stderr
    assert r.stderr.startswith('FAILED:') and 'gone.png' in r.stderr


def test_cli_unreadable_file_among_many_is_named(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', chain4[:3])
    paths[2].write_bytes(b'not an image')
    r = run_cli(*paths, '--out', tmp_path / 'out')
    assert r.returncode == 1 and 'Traceback' not in r.stderr
    assert r.stderr.startswith('FAILED:') and 'v2.png' in r.stderr


def test_cli_reversed_order_stitches_with_inputs_recorded_in_given_order(chain4, tmp_path):
    paths = write_views(tmp_path / 'in', chain4[:3])
    rev = run_cli(*paths[::-1], '--out', tmp_path / 'r', '--name', 't')
    assert rev.returncode == 0, rev.stderr
    m = read_metrics(tmp_path / 'r' / 't_metrics.json')
    assert m['reference'] == 1 and m['inputs'] == [str(p) for p in paths[::-1]]
    assert m['Hs_to_ref'][0][0][2] > 0 > m['Hs_to_ref'][2][0][2]     # first-given image sits right of centre


def test_cli_canvas_too_large_fails_cleanly_and_removes_outputs(chain4, tmp_path, monkeypatch, capsys):
    import stitch
    paths = write_views(tmp_path / 'in', chain4[:3])
    out = tmp_path / 'out'
    out.mkdir()
    (out / 't_pano.jpg').write_bytes(b'old')

    def too_large(*a, **k):
        raise ValueError('canvas 99999 x 99999 too large; homography is probably wrong')

    monkeypatch.setattr(stitch, 'compose_many', too_large)
    monkeypatch.setattr(sys, 'argv', ['stitch.py', *map(str, paths), '--out', str(out), '--name', 't'])
    with pytest.raises(SystemExit) as e:
        stitch.main()
    assert str(e.value).startswith('FAILED:') and 'too large' in str(e.value)
    assert list(out.iterdir()) == []


def test_cli_failure_after_partial_writes_removes_the_written_outputs(chain4, tmp_path, monkeypatch):
    import stitch
    paths = write_views(tmp_path / 'in', chain4[:3])
    out = tmp_path / 'out'

    def broken_figure(*a, **k):
        raise OSError('disk full')

    monkeypatch.setattr(stitch, 'match_figure_chain', broken_figure)
    monkeypatch.setattr(sys, 'argv', ['stitch.py', *map(str, paths), '--out', str(out), '--name', 't'])
    with pytest.raises(SystemExit) as e:
        stitch.main()
    assert str(e.value) == 'FAILED: disk full'
    assert list(out.iterdir()) == []
