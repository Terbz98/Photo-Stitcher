"""Robustness options from the proposal review: ANMS, oriented descriptors, constrained RANSAC models,
per-channel gain, real-photo metrics, and the eval_robust.py ablation script."""
import io
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import stitch
from blend import chain_gains, gain_for
from eval_m1 import corner_error
from features import describe, orientations
from harris import anms, detect_corners
from homography import apply_h, fit_similarity, fit_translation, ransac
from imfilter import to_gray
from cylinder import exif_focal35, fov_from_focal35, photo_fov
from metrics import line_bending, overlap_photometric_error, overlap_sharpness
from synth import make_chain, make_pair
from warp import canvas_for, warp_to_canvas

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / 'code'
PY = sys.executable


def sim(deg, s, tx, ty):
    th = np.deg2rad(deg)
    return np.array([[s * np.cos(th), -s * np.sin(th), tx], [s * np.sin(th), s * np.cos(th), ty], [0, 0, 1.0]])


# --- ANMS ----------------------------------------------------------------------------------------

def test_anms_keeps_all_when_few():
    pts = np.array([[0.0, 0], [5, 5]])
    assert list(anms(pts, np.array([2.0, 1.0]), 5)) == [0, 1]


def test_anms_prefers_isolated_corners():
    # a tight cluster of strong corners and two weaker isolated ones: ANMS keeps the isolated ones
    cluster = np.array([[10.0 + i, 10.0] for i in range(5)])
    far = np.array([[200.0, 200.0], [10.0, 200.0]])
    pts = np.vstack([cluster, far])
    resp = np.array([10, 8, 6, 4, 3, 1, 1.1])           # each cluster corner > 1/0.9 x weaker than the last
    keep = anms(pts, resp, 3)
    assert set(keep) == {0, 5, 6}


def test_detect_corners_anms_spreads_corners():
    # strong texture on the left half, weak texture on the right half
    r = np.random.default_rng(0)
    from imfilter import gaussian_blur
    img = gaussian_blur(r.random((240, 480)), 1.5)
    img = (img - img.mean()) / img.std()
    img[:, 240:] *= 0.3
    img = img * 0.2 + 0.5
    n = 150
    top, _ = detect_corners(img, n)
    spread, _ = detect_corners(img, n, use_anms=True)
    assert len(top) == len(spread) == n
    assert np.mean(spread[:, 0] >= 240) > np.mean(top[:, 0] >= 240) + 0.2


def test_detect_corners_default_unchanged_by_anms_option(textured):
    g = to_gray(textured)
    a, ra = detect_corners(g, 100)
    b, rb = detect_corners(g, 100, use_anms=False)
    assert np.array_equal(a, b) and np.array_equal(ra, rb)


# --- orientation ---------------------------------------------------------------------------------

def test_orientation_turns_with_the_image(textured):
    g = to_gray(textured)
    h, w = g.shape
    pts, _ = detect_corners(g, 30, border=30)
    rot = np.rot90(g)                                   # counter-clockwise: (x, y) -> (y, w - 1 - x)
    pr = np.stack([pts[:, 1], w - 1 - pts[:, 0]], axis=1)
    d = np.angle(np.exp(1j * (orientations(rot, pr) - orientations(g, pts))))
    assert np.median(np.abs(np.abs(d) - np.pi / 2)) < 0.05


def test_oriented_descriptor_is_rotation_invariant(textured):
    g = to_gray(textured)
    h, w = g.shape
    pts, _ = detect_corners(g, 30, border=30)
    rot = np.rot90(g)
    pr = np.stack([pts[:, 1], w - 1 - pts[:, 0]], axis=1)
    plain = np.abs(describe(g, pts) - describe(rot, pr)).mean()
    oriented = np.abs(describe(g, pts, orient=True) - describe(rot, pr, orient=True)).mean()
    assert oriented < 0.25 * plain


def test_orient_stitches_a_30_degree_pair_the_plain_descriptor_cannot():
    base = stitch.load(ROOT / 'data' / 'base' / 'lab7.jpg', width=0)
    a, b, H = make_pair(base, size=(240, 320), overlap=0.5, rot_deg=30, seed=0)
    assert stitch.estimate_pair(a, b)[0] is None
    He, _, _ = stitch.estimate_pair(a, b, orient=True)
    assert He is not None and corner_error(He, H, a.shape) < 5


# --- RANSAC models -------------------------------------------------------------------------------

def test_fit_translation_and_similarity_exact(rng):
    src = rng.uniform(0, 300, (10, 2))
    T = sim(0, 1, 12.5, -7)
    assert np.allclose(fit_translation(src, apply_h(T, src)), T)
    S = sim(8, 1.07, 30, -4)
    assert np.allclose(fit_similarity(src, apply_h(S, src)), S)


def test_fit_similarity_needs_distinct_points():
    with pytest.raises(np.linalg.LinAlgError):
        fit_similarity(np.ones((3, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError):
        fit_similarity(np.zeros((1, 2)), np.zeros((1, 2)))


@pytest.mark.parametrize('model,M', [('translation', sim(0, 1, 40, 3)), ('similarity', sim(5, 0.95, 40, 3))])
def test_ransac_constrained_models_reject_outliers(rng, model, M):
    src = rng.uniform(0, 400, (60, 2))
    dst = apply_h(M, src)
    dst[:20] = rng.uniform(0, 400, (20, 2))             # one third outliers
    H, inl, _ = ransac(src, dst, model=model)
    assert np.allclose(H, M, atol=1e-6)
    assert inl[20:].all() and inl[:20].sum() <= 1


def test_ransac_unknown_model():
    with pytest.raises(ValueError, match='unknown model'):
        ransac(np.zeros((5, 2)), np.zeros((5, 2)), model='affine')


# --- per-channel gain ----------------------------------------------------------------------------

def test_gain_for_per_channel(rng):
    ref = rng.uniform(0.2, 0.8, (20, 20, 3))
    img = ref / np.array([1.1, 1.0, 0.8])
    m = np.ones((20, 20), bool)
    assert np.allclose(gain_for(ref, m, img, m, per_channel=True), [1.1, 1.0, 0.8])
    assert np.isscalar(gain_for(ref, m, img, m))


def test_compose_many_rgb_gain_removes_white_balance_step():
    base = stitch.load(ROOT / 'data' / 'base' / 'sea.jpg', width=0) * 0.7
    imgs, Hs = make_chain(base, 3, size=(240, 320), overlap=0.4, seed=0)
    wb = [(1.0, 1.0, 1.0), (1.12, 1.0, 0.85), (0.88, 1.0, 1.15)]
    imgs = [np.clip(im * np.array(w), 0, 1) for im, w in zip(imgs, wb)]
    _, info = stitch.compose_many(imgs, Hs, 'feather', 'rgb')
    assert np.allclose(info['gains'][1], [1, 1, 1])
    assert np.allclose(info['gains'][2], [1.12 / 0.88, 1.0, 0.85 / 1.15], atol=0.02)
    _, lum = stitch.compose_many(imgs, Hs, 'feather', True)
    assert np.isscalar(lum['gains'][2])


def test_compose_many_rejects_unknown_gain(textured):
    with pytest.raises(ValueError, match='gain must be'):
        stitch.compose_many([textured], [np.eye(3)], 'feather', 'lab')


def test_chain_gains_default_is_scalar(textured):
    m = np.ones(textured.shape[:2], bool)
    assert chain_gains([textured, textured * 0.5], [m, m], 0) == [1.0, 2.0]


# --- real-photo metrics --------------------------------------------------------------------------

def warped_chain(shift=0.0):
    base = stitch.load(ROOT / 'data' / 'base' / 'sea.jpg', width=0) * 0.7
    imgs, Hs = make_chain(base, 3, size=(240, 320), overlap=0.4, seed=0)
    Hs[2] = sim(0, 1, shift, 0) @ Hs[2]
    T, size = canvas_for([im.shape[:2] for im in imgs], Hs)
    w, m = zip(*[warp_to_canvas(im, T @ H, size) for im, H in zip(imgs, Hs)])
    pano, info = stitch.compose_many(imgs, Hs, 'feather')
    return pano, list(w), list(m), info['gains']


def test_photometric_error_and_sharpness_detect_misalignment():
    p0, w0, m0, g0 = warped_chain(0)
    p4, w4, m4, g4 = warped_chain(4)
    e0, e4 = overlap_photometric_error(w0, m0, g0), overlap_photometric_error(w4, m4, g4)
    s0, s4 = overlap_sharpness(p0, w0, m0), overlap_sharpness(p4, w4, m4)
    assert len(e0) == len(s0) == 2
    assert e4[1] > 1.5 * e0[1] and abs(e4[0] - e0[0]) < 1e-3     # only pair (1, 2) was shifted
    assert s0[1] > 0.9 and s4[1] < s0[1] - 0.1


def test_metrics_none_without_overlap():
    a = np.zeros((10, 20, 3))
    m1 = np.zeros((10, 20), bool)
    m1[:, :5] = True
    m2 = np.zeros((10, 20), bool)
    m2[:, 15:] = True
    assert overlap_photometric_error([a, a], [m1, m2], [1.0, 1.0]) == [None]
    assert overlap_sharpness(a, [a, a], [m1, m2]) == [None]


# --- CLIs ----------------------------------------------------------------------------------------

def run(args, cwd=CODE):
    return subprocess.run([PY, *map(str, args)], cwd=cwd, capture_output=True, text=True, timeout=600)


def test_stitch_cli_new_options(tmp_path):
    imgs = [ROOT / 'data' / 'synth' / 'sea' / n for n in ('a.jpg', 'b.jpg')]
    r = run(['stitch.py', *imgs, '--out', tmp_path, '--name', 'x', '--anms', '--orient', '--rgb-gain'])
    assert r.returncode == 0, r.stderr
    info = json.loads((tmp_path / 'x_metrics.json').read_text())
    assert len(info['gain']) == 3
    r = run(['stitch.py', *imgs, '--out', tmp_path, '--name', 'y', '--fov', '60', '--model', 'similarity'])
    assert r.returncode == 0, r.stderr
    r = run(['stitch.py', *imgs, '--out', tmp_path, '--no-gain', '--rgb-gain'])
    assert r.returncode == 2


def test_eval_robust_quick(tmp_path):
    r = run(['eval_robust.py', '--quick', '--out', tmp_path, '--data', ROOT / 'data' / 'synth', '--sets', 'sea'])
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / 'robust_metrics.json').read_text())
    assert (tmp_path / 'robust_ablation.png').is_file()
    rot = {row['rot_deg']: row for row in res['rotation']['sea']}
    assert rot[30]['plain']['success'] == 0 and rot[30]['orient']['success'] == 1
    cl = res['clustering']['rows'][1]
    assert cl['top500']['success'] == 0 and cl['anms']['success'] == 1
    hand = res['cylinder']['rows']['handheld'][0]
    assert hand['similarity']['worst_corner_px_max'] < hand['homography']['worst_corner_px_max']
    wb = res['white_balance']['rows'][0]
    assert wb['rgb']['worst_channel_step'] < 0.01 < wb['luminance']['worst_channel_step']
    assert res['real']['sea']['configs']['baseline']['status'] == 'ok'
    assert set(res['real']['sea']['configs']['baseline']['line_bending']) == {'lines', 'median_px', 'p90_px', 'max_px'}
    assert 'line_bending' in res['real']['sea']['cv2_panorama']


def test_eval_robust_bad_set_writes_nothing(tmp_path):
    r = run(['eval_robust.py', '--quick', '--out', tmp_path, '--sets', 'no_such_set'])
    assert r.returncode == 1 and r.stderr.startswith('FAILED:')
    assert not any(tmp_path.iterdir())


# --- the app turns the options on -------------------------------------------------------------------

def test_app_jobs_use_the_robust_options():
    from photos import stitch_args
    assert stitch_args('seam', None) == ['--blend', 'seam', '--anms', '--rgb-gain', '--retry', '--best-effort',
                                         '--budget', '10.0']
    assert stitch_args('pyramid', 65.0)[-4:] == ['--fov', '65.0', '--model', 'similarity']


def test_web_job_passes_the_robust_options(tmp_path, monkeypatch):
    import shutil
    import webstitch
    seen = {}

    def fake_main():
        seen['argv'] = list(sys.argv)
        raise SystemExit('FAILED: stop here')
    webstitch.reset(tmp_path)
    monkeypatch.setattr(webstitch.stitch, 'main', fake_main)
    ids = []
    for k, n in enumerate(('a.jpg', 'b.jpg')):
        pid = '%032x' % (k + 1)
        shutil.copy(ROOT / 'data' / 'synth' / 'sea' / n, tmp_path / n)
        ids.append(json.loads(webstitch.add_photo(pid, n, str(tmp_path / n)))['id'])
    r = json.loads(webstitch.run_job(json.dumps({'id': 'j' * 32, 'photos': ids, 'blend': 'feather', 'fov': 60})))
    webstitch.reset(tmp_path)
    assert r['state'] == 'failed'
    i = seen['argv'].index('--blend')
    assert seen['argv'][i:] == ['--blend', 'feather', '--anms', '--rgb-gain', '--retry', '--best-effort', '--budget', '10.0', '--fov', '60',
                                '--model', 'similarity']


# --- retry (the app's way of using the oriented descriptor and the constrained model) ------------------

def test_retry_options_order():
    assert stitch.retry_options({'anms': True, 'model': 'homography'}) == [
        {'anms': True, 'model': 'homography'}, {'anms': True, 'model': 'homography', 'orient': True}]
    assert [(o.get('orient', False), o['model']) for o in stitch.retry_options({'model': 'similarity'})] == [
        (False, 'similarity'), (True, 'similarity'), (False, 'homography'), (True, 'homography')]


def test_retry_rescues_a_rotated_pair_and_keeps_plain_first():
    base = stitch.load(ROOT / 'data' / 'base' / 'lab7.jpg', width=0)
    a, b, H = make_pair(base, size=(240, 320), overlap=0.5, rot_deg=30, seed=0)
    assert stitch.estimate_pair_retry(a, b)[0] is None
    He, _, info = stitch.estimate_pair_retry(a, b, retry=True)
    assert He is not None and corner_error(He, H, a.shape) < 5 and info['options']['orient'] is True
    a, b, H = make_pair(base, size=(240, 320), overlap=0.4, rot_deg=3, seed=0)
    He, _, info = stitch.estimate_pair_retry(a, b, retry=True)
    assert He is not None and info['attempt'] == 0 and 'orient' not in info['options']


def test_retry_failure_reports_the_first_attempt(textured):
    flat = np.full_like(textured, 0.5)
    H, _, info = stitch.estimate_pair_retry(textured, flat, retry=True)
    assert H is None and info['attempt'] == 0 and 'too few corners' in stitch.failure_reason(info)


# --- best effort: the app never fails on a pair ---------------------------------------------------

def test_phase_shift_finds_a_small_overlap():
    base = stitch.load(ROOT / 'data' / 'base' / 'lab7.jpg', width=0)
    a, b, H = make_pair(base, size=(240, 320), overlap=0.12, seed=0)
    ncc, dx, dy = stitch.phase_shift(a, b)
    assert ncc > 0.95 and abs(dx - H[0, 2]) <= 1 and abs(dy - H[1, 2]) <= 1


def test_phase_shift_scores_unrelated_photos_low():
    sea = stitch.load(ROOT / 'data' / 'base' / 'sea.jpg', width=0)
    ncc, _, _ = stitch.phase_shift(sea[50:290, 0:320], sea[500:740, 900:1220])
    assert ncc < stitch.PHASE_MIN_NCC


def test_tukey_window():
    w = stitch.tukey(101, 0.2)
    assert w[0] == 0 and w[-1] == 0 and np.all(w[10:91] == 1) and np.allclose(w, w[::-1])
    assert np.all(stitch.tukey(5, 0) == 1)


def test_best_effort_places_a_low_overlap_pair_by_phase_correlation():
    base = stitch.load(ROOT / 'data' / 'base' / 'lab7.jpg', width=0)
    a, b, H = make_pair(base, size=(240, 320), overlap=0.12, seed=0)
    assert stitch.estimate_pair_retry(a, b)[0] is None
    He, _, info = stitch.estimate_pair_retry(a, b, retry=True, best_effort=True)
    assert info['approximate'].startswith('phase correlation') and corner_error(He, H, a.shape) < 2


def test_best_effort_puts_unmatched_photos_side_by_side(textured):
    flat = np.full_like(textured, 0.5)
    He, _, info = stitch.estimate_pair_retry(flat, flat * 0.9, best_effort=True)
    assert info['approximate'].startswith('side by side')
    assert np.allclose(He, [[1, 0, flat.shape[1]], [0, 1, 0], [0, 0, 1]])


def test_best_effort_cli_writes_the_approximate_pairs(tmp_path):
    import cv2
    for k in range(3):
        cv2.imwrite(str(tmp_path / ('w%d.png' % k)), np.full((200, 300, 3), 120 + 5 * k, np.uint8))
    files = [tmp_path / ('w%d.png' % k) for k in range(3)]
    r = run(['stitch.py', *files, '--out', tmp_path, '--name', 'x'])
    assert r.returncode == 1 and 'FAILED' in r.stderr                      # without the option: unchanged
    r = run(['stitch.py', *files, '--out', tmp_path, '--name', 'x', '--best-effort'])
    assert r.returncode == 0, r.stderr
    info = json.loads((tmp_path / 'x_metrics.json').read_text())
    assert [a['pair'] for a in info['approximate']] == [[0, 1], [1, 2]]
    assert info['canvas'][1] == 900                                          # three photos side by side
    from photos import approximate_pairs
    assert approximate_pairs(tmp_path.parent / 'none') == []                 # no metrics file: nothing to report


def test_approximate_pairs_say_which_pair_and_how(tmp_path):
    from photos import approximate_pairs
    (tmp_path / 'pano_metrics.json').write_text(json.dumps({'approximate': [
        {'pair': [0, 1], 'how': 'side by side (no match)'}, {'pair': [1, 2], 'how': 'phase correlation (NCC 0.91)'},
        {'pair': [2, 3], 'how': 'weak match (8 inliers)'}]}))
    assert approximate_pairs(tmp_path) == [{'pair': [0, 1], 'placed': 'beside'}, {'pair': [1, 2], 'placed': 'estimate'},
                                           {'pair': [2, 3], 'placed': 'estimate'}]


def test_app_job_with_unmatched_photos_finishes(tmp_path):
    import shutil
    import webstitch
    webstitch.reset(tmp_path)
    import cv2
    ids = []
    for k in range(2):
        p = tmp_path / ('wall%d.png' % k)
        cv2.imwrite(str(p), np.full((200, 300, 3), 120 + k, np.uint8))
        ids.append(json.loads(webstitch.add_photo('%032x' % (k + 1), p.name, str(p)))['id'])
    r = json.loads(webstitch.run_job(json.dumps({'id': 'j' * 32, 'photos': ids, 'blend': 'seam', 'fov': None})))
    webstitch.reset(tmp_path)
    assert r['state'] == 'done' and r['info']['approximate'] == [{'pair': [0, 1], 'placed': 'beside'}]


# --- memory budget (phones) -----------------------------------------------------------------------

def test_fit_budget_within_budget_is_unchanged(textured):
    imgs, Hs = [textured, textured], [np.eye(3), sim(0, 1, 200, 0)]
    out, Ho, s = stitch.fit_budget(imgs, Hs, 10.0)
    assert s == 1.0 and out is imgs and Ho is Hs
    assert stitch.fit_budget(imgs, Hs, None)[2] == 1.0
    with pytest.raises(ValueError, match='budget'):
        stitch.fit_budget(imgs, Hs, 0.0)


def test_fit_budget_scales_images_and_keeps_them_aligned():
    base = stitch.load(ROOT / 'data' / 'base' / 'sea.jpg', width=0) * 0.7
    imgs, Hs = make_chain(base, 3, size=(240, 320), overlap=0.4, seed=0)
    small, Hs2, s = stitch.fit_budget(imgs, Hs, 0.1)
    T, (h, w) = canvas_for([im.shape[:2] for im in imgs], Hs)
    assert 0 < s < 1 and abs(s - np.sqrt(0.1 / (3 * h * w / 1e6))) < 1e-12
    assert np.allclose(Hs2[1], np.eye(3))                     # the reference stays the identity
    assert small[0].shape[1] == round(320 * s)
    # the same scene point, seen in views 0 and 1, lands on one canvas point after scaling (within 0.05 px)
    p0 = np.array([[300.0, 100.0]])
    p1 = apply_h(np.linalg.inv(Hs[1]) @ Hs[0], p0)
    A = lambda im, big: np.array([[im.shape[1] / big.shape[1], 0, 0], [0, im.shape[0] / big.shape[0], 0], [0, 0, 1]])
    q0 = apply_h(A(small[0], imgs[0]), p0) + 0.5 * np.array([small[0].shape[1] / 320 - 1, small[0].shape[0] / 240 - 1])
    q1 = apply_h(A(small[1], imgs[1]), p1) + 0.5 * np.array([small[1].shape[1] / 320 - 1, small[1].shape[0] / 240 - 1])
    assert np.linalg.norm(apply_h(Hs2[0], q0) - apply_h(Hs2[1], q1)) < 0.05
    pano, info = stitch.compose_many(small, Hs2, 'seam')
    assert info['canvas'][1] < 0.6 * w


def test_job_budget_validation():
    from photos import APP_BUDGET_MP, job_budget
    assert job_budget(1.5) == 1.5 and job_budget(None) == APP_BUDGET_MP
    for bad in (True, '2', 0.1, 1e9, float('nan'), [2]):
        assert job_budget(bad) == APP_BUDGET_MP


def test_web_job_uses_the_pages_budget(tmp_path, monkeypatch):
    import shutil
    import webstitch
    seen = {}

    def fake_main():
        seen['argv'] = list(sys.argv)
        raise SystemExit('FAILED: stop here')
    webstitch.reset(tmp_path)
    monkeypatch.setattr(webstitch.stitch, 'main', fake_main)
    ids = []
    for k, n in enumerate(('a.jpg', 'b.jpg')):
        shutil.copy(ROOT / 'data' / 'synth' / 'sea' / n, tmp_path / n)
        ids.append(json.loads(webstitch.add_photo('%032x' % (k + 1), n, str(tmp_path / n)))['id'])
    webstitch.run_job(json.dumps({'id': 'j' * 32, 'photos': ids, 'blend': 'seam', 'fov': None, 'budget': 1.5}))
    webstitch.reset(tmp_path)
    a = seen['argv']
    assert a[a.index('--budget') + 1] == '1.5'


def test_budget_cli_shrinks_the_blend(tmp_path):
    imgs = [ROOT / 'data' / 'synth' / 'sea' / n for n in ('a.jpg', 'b.jpg')]
    r = run(['stitch.py', *imgs, '--out', tmp_path, '--name', 'big'])
    r2 = run(['stitch.py', *imgs, '--out', tmp_path, '--name', 'small', '--budget', '0.1'])
    assert r.returncode == r2.returncode == 0, r.stderr + r2.stderr
    big = json.loads((tmp_path / 'big_metrics.json').read_text())
    small = json.loads((tmp_path / 'small_metrics.json').read_text())
    assert big['compose_scale'] == 1.0 and small['compose_scale'] < 0.5
    assert small['canvas'][1] < 0.5 * big['canvas'][1]


# --- field of view from EXIF ----------------------------------------------------------------------

def exif_jpeg(f35, size=(120, 80), img=None):
    """A JPEG whose EXIF (written by Pillow, big-endian 'MM') holds FocalLengthIn35mmFilm = f35."""
    from PIL import Image
    im = Image.fromarray(img) if img is not None else Image.new('RGB', size, (90, 120, 150))
    ex = Image.Exif()
    ex[0x010F] = 'Test'
    ex.get_ifd(0x8769)[0xA405] = f35
    b = io.BytesIO()
    im.save(b, 'JPEG', exif=ex.tobytes())
    return b.getvalue()


def hand_exif_jpeg(f35, order='<'):
    """A minimal JPEG header with an EXIF block built by hand (order '<': 'II' little-endian, '>': 'MM'):
    IFD0 -> Exif IFD -> tag 0xA405."""
    o = order
    tiff = {'<': b'II', '>': b'MM'}[o] + struct.pack(o + 'H', 42) + struct.pack(o + 'I', 8)
    tiff += struct.pack(o + 'H', 1) + struct.pack(o + 'HHII', 0x8769, 4, 1, 26) + struct.pack(o + 'I', 0)    # IFD0 at 8
    tiff += struct.pack(o + 'H', 1) + struct.pack(o + 'HHI', 0xA405, 3, 1) + struct.pack(o + 'HH', f35, 0) + struct.pack(o + 'I', 0)
    app1 = b'Exif\x00\x00' + tiff
    return b'\xff\xd8' + b'\xff\xe1' + struct.pack('>H', len(app1) + 2) + app1 + b'\xff\xda\x00\x02'


def test_exif_focal35_reads_both_byte_orders():
    assert exif_jpeg(26).find(b'Exif\x00\x00MM') > 0 and exif_focal35(exif_jpeg(26)) == 26.0
    assert exif_focal35(hand_exif_jpeg(28, '<')) == 28.0 and exif_focal35(hand_exif_jpeg(300, '>')) == 300.0


@pytest.mark.parametrize('data', [b'', b'not an image', b'\xff\xd8', b'\xff\xd8\xff\xe1\x00\x10Exif\x00\x00MM\x00*\xff\xff',
                                  hand_exif_jpeg(0)])
def test_exif_focal35_none_for_missing_or_broken_exif(data):
    assert exif_focal35(data) is None


def test_exif_focal35_none_without_the_tag():
    import cv2
    ok, jpg = cv2.imencode('.jpg', np.zeros((20, 30, 3), np.uint8))
    ok, png = cv2.imencode('.png', np.zeros((20, 30, 3), np.uint8))
    assert exif_focal35(jpg.tobytes()) is None and exif_focal35(png.tobytes()) is None
    assert exif_focal35(exif_jpeg(26)[:60]) is None                     # truncated inside the EXIF block


def test_fov_from_focal35():
    assert fov_from_focal35(26, 600, 400) == pytest.approx(69.39, abs=0.01)     # 3:2 spans 36 mm: 2 atan(36 / 52)
    assert fov_from_focal35(26, 4032, 3024) == pytest.approx(67.30, abs=0.01)   # 4:3 spans 34.6 mm
    assert fov_from_focal35(26, 3024, 4032) == pytest.approx(53.06, abs=0.01)   # portrait: narrower
    assert photo_fov(exif_jpeg(26, (400, 300)), 400, 300) == pytest.approx(67.30, abs=0.01)
    assert photo_fov(b'', 400, 300) is None


def test_stitch_cli_fov_auto(tmp_path):
    import cv2
    files = []
    for n in ('a.jpg', 'b.jpg'):
        rgb = cv2.imread(str(ROOT / 'data' / 'synth' / 'sea' / n))[:, :, ::-1]
        files.append(tmp_path / n)
        files[-1].write_bytes(exif_jpeg(26, img=np.ascontiguousarray(rgb)))
    r = run(['stitch.py', *files, '--out', tmp_path, '--name', 'auto', '--fov', 'auto', '--model', 'similarity'])
    assert r.returncode == 0, r.stderr
    cyl = json.loads((tmp_path / 'auto_metrics.json').read_text())['cylinder']
    h, w = cv2.imread(str(files[0])).shape[:2]
    assert cyl['fov_from'] == 'exif' and cyl['fov_deg'] == pytest.approx(fov_from_focal35(26, w, h))
    plain = [ROOT / 'data' / 'synth' / 'sea' / n for n in ('a.jpg', 'b.jpg')]
    r = run(['stitch.py', *plain, '--out', tmp_path, '--name', 'none', '--fov', 'auto'])
    assert r.returncode == 1 and 'no 35 mm equivalent focal length' in r.stderr
    assert not list(tmp_path.glob('none_*'))
    r = run(['stitch.py', *plain, '--out', tmp_path, '--fov', 'wide'])
    assert r.returncode == 2 and "expected degrees or 'auto'" in r.stderr


def test_photo_records_carry_the_exif_fov(tmp_path):
    import webstitch
    webstitch.reset(tmp_path)
    f = tmp_path / 'in.jpg'
    f.write_bytes(exif_jpeg(26, (400, 300)))
    rec = json.loads(webstitch.add_photo('b' * 32, 'IMG_2.jpg', str(f)))
    assert rec['fov'] == 67.3 and (rec['width'], rec['height']) == (400, 300)


# --- straight-line bending -------------------------------------------------------------------------

def edge_image(xe, w=160):
    """Dark left of the column xe[row], bright right (a 1 px ramp), as RGB."""
    xx = np.arange(w, dtype=np.float64)[None, :]
    return np.repeat((np.clip(xx - np.asarray(xe)[:, None] + 0.5, 0, 1) * 0.6 + 0.2)[..., None], 3, axis=2)


@pytest.mark.parametrize('slope', [0.0, 0.1, 0.3, 0.45])
def test_line_bending_straight_edges_read_zero(slope):
    y = np.arange(200, dtype=np.float64)
    b = line_bending(edge_image(60 + slope * y))
    assert b['lines'] == 1 and b['max_px'] < 0.1


@pytest.mark.parametrize('sag', [2.0, 6.0, 12.0])
def test_line_bending_measures_the_sagitta(sag):
    h = 200
    y = np.arange(h, dtype=np.float64)
    u = lambda r: (r - h / 2) / (h / 2)
    b = line_bending(edge_image(80 + sag * (1 - u(y) ** 2)))
    # the 2 border rows are ignored and the chord ends are the mean of the first (last) 2 points, rows 2 and 3:
    seen = sag * (1 - (u(2.0) ** 2 + u(3.0) ** 2) / 2)   # the chord sits that much inside the curve's peak
    assert b['lines'] == 1 and b['max_px'] == pytest.approx(sag - seen, abs=0.2)


def test_line_bending_ignores_the_canvas_border():
    pano = np.zeros((200, 160, 3))
    pano[20:180, 30:130] = 0.5
    assert line_bending(pano) == {'lines': 0, 'median_px': None, 'p90_px': None, 'max_px': None}


def test_line_bending_grows_with_lens_distortion():
    from warp import bilinear
    h, w = 300, 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    facade = np.repeat(np.where((xx // 40) % 2 == 0, 0.3, 0.7)[..., None], 3, axis=2)    # full-height bars
    cx, cy = (w - 1) / 2, (h - 1) / 2
    med = []
    for k1 in (0.0, 0.05, 0.1):
        x, y = (xx - cx) / cx, (yy - cy) / cx
        q = 1 + k1 * (x * x + y * y)
        d, v = bilinear(facade, cx + x * q * cx, cy + y * q * cx)
        d[~v] = 0
        b = line_bending(d, valid=v)
        assert b['lines'] == 9
        med.append(b['median_px'])
    assert med[0] < 0.05 and 1.5 < med[1] < 2.5 and 3.0 < med[2] < 4.5     # analytic median: 0, 2.0, 3.9 px
