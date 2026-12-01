"""M5 / Task 6: evaluation script. Writes results/eval_metrics.json (strict JSON) and eval_*.png.

    evaluate.py [--out DIR] [--seeds N] [--quick] [--sets NAME ...] [--data DIR]

Sets: built-in synthetic 3-image chains (synth_sea, synth_lab7, synth_lab5; ground truth known) or a real
set, the directory DATA/NAME/ holding >= 2 images in file-name order (left to right). A real set has no
ground truth, so only metrics that need none are computed (inliers, RANSAC residual, estimated gains,
runtime, cv2 reference); seam step and misalignment are null there.
Sections of the JSON:
  blend_ablation  overwrite / feather / pyramid: seam step (gain compensation off and on) on gain-1.15 chains
                  with the true homographies, and the overlap misalignment of the estimated chain
  gain_ablation   gain compensation off vs on (feather), per-image gain 1.15 / 1.2 / 1.3
  runtime         median of 3 runs per stage (Harris, descriptors, matching, RANSAC, warp, blend), image sizes
  failure_cases   flat, blurred, 15 deg rotation, too small: status and the pipeline's own reason string
  cv2_reference   cv2.Stitcher (PANORAMA and SCANS) on the same sets, REFERENCE ONLY: status, output size
Any failure prints one line `FAILED: ...` on stderr, exits 1 and writes nothing.
"""
import argparse
import inspect
import json
import platform
import re
import textwrap
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import stitch
from blend import blend_feather, blend_overwrite, blend_pyramid, chain_gains
from eval_m1 import corner_error
from features import describe, match
from harris import detect_corners
from homography import apply_h, ransac
from imfilter import gaussian_blur, to_gray
from metrics import overlap_misalignment, seam_step
from stitch import chain_homographies, compose_many, estimate_chain, estimate_pair, failure_reason
from synth import make_chain, make_pair
from warp import border_weight, canvas_for, warp_to_canvas

ROOT = Path(__file__).resolve().parent.parent
MODES = ('overwrite', 'feather', 'pyramid')
GAINS = (1.15, 1.2, 1.3)
BLEND_GAIN = 1.15
N_IMAGES = 3
OVERLAP = 0.4
DARKEN = 0.7                            # keeps gain-scaled views inside [0, 1]
RUNS = 3
DEFAULT_SEEDS = 3
# built-in synthetic sets: base image, chain view size (full, quick); lab7 is smaller than the others
SYNTH = {'synth_sea': ('sea', (300, 400), (240, 320)),
         'synth_lab7': ('lab7', (240, 280), (220, 260)),
         'synth_lab5': ('lab5', (300, 400), (240, 320))}
DEFAULT_SETS = ('synth_sea', 'synth_lab7')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
SET_NAME = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.-]*$')
CV2_STATUS = {0: 'OK', 1: 'ERR_NEED_MORE_IMGS', 2: 'ERR_HOMOGRAPHY_EST_FAIL', 3: 'ERR_CAMERA_PARAMS_ADJUST_FAIL'}
NO_TRUTH = 'real set: seam step and misalignment need ground truth'
FIGURES = ('eval_blend.png', 'eval_gain.png', 'eval_runtime.png', 'eval_failures.png', 'eval_cv2.png')


# --- output helpers ----------------------------------------------------------------------------

def clean(x):
    """Plain JSON types: numpy scalars/arrays converted, tuples to lists, NaN and +-inf to None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if x is None or isinstance(x, (bool, int, str)):
        return x
    raise TypeError('cannot serialise %s' % type(x).__name__)


def stats(values):
    """{'median', 'max'} over the finite values, or None when there are none."""
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    return {'median': float(np.median(v)), 'max': float(v.max())} if v.size else None


def median_time(fn, runs=RUNS):
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def default_of(fn, name):
    return inspect.signature(fn).parameters[name].default


# --- sets --------------------------------------------------------------------------------------

def resolve_sets(names, data_dir):
    """[(name, kind, payload)]: payload is the built-in set's spec or the sorted image paths. ValueError if unusable."""
    out = []
    for name in dict.fromkeys(names):
        if name in SYNTH:
            out.append((name, 'synthetic', SYNTH[name]))
            continue
        d = Path(data_dir) / name
        if not SET_NAME.match(name) or not d.is_dir():
            raise ValueError('no such set %r (built-in: %s; or a directory of images %s)'
                             % (name, ', '.join(SYNTH), Path(data_dir) / '<name>'))
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        if len(files) < 2:
            raise ValueError('set %r needs at least 2 images in %s (found %d)' % (name, d, len(files)))
        out.append((name, 'real', files))
    return out


def synth_chain(spec, seed, gain, quick):
    """imgs, Hs_true and the unblended scene `ref` the views were cut from (gain 1, same columns as the
    panorama of the true homographies), plus the view geometry. Pure translations, so panorama = scene."""
    base_name, size_full, size_quick = spec
    size = size_quick if quick else size_full
    base = stitch.load(ROOT / 'data' / 'base' / (base_name + '.jpg'), width=0) * DARKEN
    imgs, Hs = make_chain(base, N_IMAGES, size=size, overlap=OVERLAP, gain=gain, noise=0.01, seed=seed)
    h, w = size
    step = int(round(w * (1 - OVERLAP)))
    total = w + step * (N_IMAGES - 1)
    ax, ay = (base.shape[1] - total) // 2, (base.shape[0] - h) // 2
    return imgs, Hs, base[ay:ay + h, ax:ax + total], dict(h=h, w=w, step=step, total=total)


def chain_seam(pano, ref, g, imgs, Hs):
    """Worst seam step over the overlaps of neighbouring views (metrics.seam_step, 10 px margin). The scene is
    cut out of the panorama canvas at the canvas position of the first view (translation-only chain)."""
    T, _ = canvas_for([im.shape[:2] for im in imgs], Hs)
    ox, oy = (int(round(v)) for v in apply_h(T @ Hs[0], np.zeros((1, 2)))[0])   # canvas position of view 0's corner
    h, m = ref.shape[:2]
    if oy + h > pano.shape[0] or ox + m > pano.shape[1]:
        raise ValueError('panorama %s does not hold the scene %s at offset (%d, %d)' % (pano.shape, ref.shape, ox, oy))
    pano = pano[oy:oy + h, ox:ox + m]
    return max(seam_step(pano, ref, max(0, g['step'] * (i + 1) - 10), min(m - 1, g['w'] + g['step'] * i + 10))
               for i in range(N_IMAGES - 1))


def estimate(imgs):
    """(Hs, None) or (None, reason): the pipeline's own estimate_chain and its failure message."""
    try:
        return estimate_chain(imgs), None
    except ValueError as e:
        return None, str(e)


# --- 1 + 2: blend and gain ablation ------------------------------------------------------------

def blend_ablation_synth(spec, seeds, quick, figdata):
    rows = []
    for seed in range(seeds):
        imgs, Hs_true, ref, g = synth_chain(spec, seed, BLEND_GAIN, quick)
        steps = {}
        for mode in MODES:
            steps[mode] = {}
            for on in (False, True):
                pano, _ = compose_many(imgs, Hs_true, mode, on)
                steps[mode]['gain_on' if on else 'gain_off'] = chain_seam(pano, ref, g, imgs, Hs_true)
                if seed == 0 and not on:
                    figdata.setdefault('blend', {})[mode] = pano
        Hs, why = estimate(imgs)
        rows.append({'seed': seed, 'steps': steps, 'estimation_error': why,
                     'overlap_misalignment_px': None if Hs is None else overlap_misalignment(Hs, Hs_true, imgs[0].shape)})
    summary = {m: {'seam_step_gain_off': stats([r['steps'][m]['gain_off'] for r in rows]),
                   'seam_step_gain_on': stats([r['steps'][m]['gain_on'] for r in rows])} for m in MODES}
    summary['overlap_misalignment_px'] = stats([r['overlap_misalignment_px'] for r in rows])
    return {'kind': 'synthetic', 'chain': 'gain %.2f per image, %d views, overlap %.0f%%, no rotation (scene = ground truth)'
                                          % (BLEND_GAIN, N_IMAGES, 100 * OVERLAP),
            'seeds': rows, 'summary': summary}


def gain_ablation_synth(spec, seeds, quick, figdata):
    rows = []
    for gain in GAINS:
        for seed in range(seeds):
            imgs, Hs_true, ref, g = synth_chain(spec, seed, gain, quick)
            off, _ = compose_many(imgs, Hs_true, 'feather', False)
            on, info = compose_many(imgs, Hs_true, 'feather', True)
            c = info['reference']
            true = [gain ** (c - i) for i in range(N_IMAGES)]      # views carry gain**(i - c); the fix is its inverse
            rows.append({'gain': gain, 'seed': seed, 'seam_step_gain_off': chain_seam(off, ref, g, imgs, Hs_true),
                         'seam_step_gain_on': chain_seam(on, ref, g, imgs, Hs_true),
                         'gain_est_rel_err': max(abs(e / t - 1) for e, t in zip(info['gains'], true))})
            if gain == GAINS[-1] and seed == 0:
                figdata['gain'] = {'off': off, 'on': on}
    summary = {str(gain): {k: stats([r[k] for r in rows if r['gain'] == gain])
                           for k in ('seam_step_gain_off', 'seam_step_gain_on', 'gain_est_rel_err')} for gain in GAINS}
    return {'kind': 'synthetic', 'mode': 'feather', 'rows': rows, 'summary': summary}


def real_context(files):
    """Images, per-pair stats (matches, inliers, RANSAC residual: no ground truth needed) and the chain
    homographies; Hs is None and `reason` set when a pair or the chain fails."""
    imgs = [stitch.load(p) for p in files]
    pairs, H_pair, reason = [], [], None
    for i in range(len(imgs) - 1):
        H, _, info = estimate_pair(imgs[i], imgs[i + 1])
        pairs.append({'pair': [i, i + 1], 'matches': info['matches'], 'inliers': info['inliers'],
                      'inlier_rms_px': info.get('inlier_rms_px'), 'ok': H is not None})
        if H is None and reason is None:
            names = (files[i].name, files[i + 1].name)
            reason = 'pair (%d, %d) %s -> %s: %s' % (i, i + 1, *names, failure_reason(info, names))
        H_pair.append(H)
    Hs = None
    if reason is None:
        try:
            Hs = chain_homographies(H_pair)
        except ValueError as e:
            reason = str(e)
    return {'imgs': imgs, 'pairs': pairs, 'Hs': Hs, 'reason': reason}


def real_blend(ctx, figdata):
    if ctx['Hs'] is None:
        return {'kind': 'real', 'status': 'failed', 'reason': ctx['reason'], 'pairs': ctx['pairs'],
                'seam_step': None, 'note': NO_TRUTH}
    for mode in MODES:
        figdata.setdefault('blend', {})[mode], _ = compose_many(ctx['imgs'], ctx['Hs'], mode, False)
    return {'kind': 'real', 'status': 'ok', 'reason': None, 'pairs': ctx['pairs'], 'seam_step': None,
            'note': NO_TRUTH, 'compose_s': {m: compose_many(ctx['imgs'], ctx['Hs'], m, True)[1]['compose_s'] for m in MODES}}


def real_gain(ctx, figdata):
    if ctx['Hs'] is None:
        return {'kind': 'real', 'status': 'failed', 'reason': ctx['reason'], 'gains_on': None, 'summary': None,
                'note': NO_TRUTH}
    off, _ = compose_many(ctx['imgs'], ctx['Hs'], 'feather', False)
    on, info = compose_many(ctx['imgs'], ctx['Hs'], 'feather', True)
    figdata['gain'] = {'off': off, 'on': on}
    return {'kind': 'real', 'status': 'ok', 'reason': None, 'gains_on': info['gains'], 'summary': None, 'note': NO_TRUTH}


# --- 3: runtime --------------------------------------------------------------------------------

def runtime(imgs, Hs):
    """Median of RUNS per stage on neighbouring pair (0, 1) (both images through the first four stages) and on
    the whole set (warp = canvas + images + masks; blend = gain compensation + weight maps + blend)."""
    ga, gb = to_gray(imgs[0]), to_gray(imgs[1])
    n_corners = default_of(estimate_pair, 'n_corners')
    ratio, thresh = default_of(estimate_pair, 'ratio'), default_of(estimate_pair, 'thresh')
    t = {'harris': median_time(lambda: (detect_corners(ga, n_corners), detect_corners(gb, n_corners)))}
    pa, pb = detect_corners(ga, n_corners)[0], detect_corners(gb, n_corners)[0]
    t['descriptors'] = median_time(lambda: (describe(ga, pa), describe(gb, pb)))
    da, db = describe(ga, pa), describe(gb, pb)
    t['matching'] = median_time(lambda: match(da, db, ratio))
    m = match(da, db, ratio)
    t['ransac'] = median_time(lambda: ransac(pb[m[:, 1]], pa[m[:, 0]], thresh=thresh, seed=0))
    T, size = canvas_for([im.shape[:2] for im in imgs], Hs)

    def warp():
        T_, size_ = canvas_for([im.shape[:2] for im in imgs], Hs)
        return [warp_to_canvas(im, T_ @ H, size_) for im, H in zip(imgs, Hs)]

    t['warp'] = median_time(warp)
    warped, masks = zip(*warp())
    ref = next(i for i, H in enumerate(Hs) if np.allclose(H, np.eye(3)))

    def blend(mode):
        gains = chain_gains(warped, masks, ref)
        w = [wi * g for wi, g in zip(warped, gains)]
        if mode == 'overwrite':
            return blend_overwrite(w, masks)
        weights = [warp_to_canvas(border_weight(*im.shape[:2]), T @ H, size)[0] * mk
                   for im, H, mk in zip(imgs, Hs, masks)]
        return (blend_pyramid if mode == 'pyramid' else blend_feather)(w, weights)

    by_mode = {mode: median_time(lambda mode=mode: blend(mode)) for mode in MODES}
    t['blend'] = by_mode['feather']
    return {'status': 'ok', 'reason': None, 'runs': RUNS, 'n_images': len(imgs), 'image_shape': list(imgs[0].shape[:2]),
            'canvas': list(size), 'corners': [len(pa), len(pb)], 'matches': len(m), 'stages_s': t,
            'blend_by_mode_s': by_mode,
            'note': 'harris..ransac on pair (0, 1); blend = gain + weight maps + blend (feather)'}


# --- 4: failure cases --------------------------------------------------------------------------

def blur(im, sigma):
    return np.stack([gaussian_blur(im[..., c], sigma) for c in range(3)], axis=2)


def failure_inputs(quick):
    """name -> (description, img_a, img_b, H_true or None)."""
    base = stitch.load(ROOT / 'data' / 'base' / 'sea.jpg', width=0)
    size = (240, 320) if quick else (300, 400)
    a, b, _ = make_pair(base, size=size, seed=0)
    flat = np.full(size + (3,), 0.5)
    ra, rb, Hr = make_pair(base, size=size, rot_deg=15, seed=0)
    sa, sb, _ = make_pair(base, size=(80, 104), seed=0)
    return {'flat': ('constant grey images', flat, flat.copy(), None),
            'blurred': ('overlapping views, Gaussian blur sigma 20 px', blur(a, 20), blur(b, 20), None),
            'rotation_15deg': ('second view rotated 15 deg (limit ~10 deg)', ra, rb, Hr),
            'too_small': ('80 x 104 px views (limit ~200 px per side)', sa, sb, None)}


def failure_cases(quick):
    cases, inputs = {}, failure_inputs(quick)
    for name, (desc, a, b, H_true) in inputs.items():
        H, _, info = estimate_pair(a, b)
        _, why = estimate([a, b])
        cases[name] = {'description': desc, 'status': 'failed' if why else 'ok', 'reason': why,
                       'inliers': info['inliers'], 'corners': [info['corners_a'], info['corners_b']],
                       'corner_err_px': corner_error(H, H_true, b.shape) if H is not None and H_true is not None else None}
    return cases, inputs


# --- 5: cv2.Stitcher reference (REFERENCE ONLY, never part of the pipeline) --------------------

def cv2_stitch(imgs, mode):
    """(status_code, status, panorama float RGB or None). Single thread and fixed RNG so the output is repeatable."""
    u8 = [np.ascontiguousarray((np.clip(im, 0, 1) * 255).round().astype(np.uint8)[:, :, ::-1]) for im in imgs]
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        cv2.setRNGSeed(0)
        code, pano = cv2.Stitcher_create(mode).stitch(u8)
    except cv2.error as e:
        return -1, 'EXCEPTION: %s' % str(e).strip().splitlines()[-1], None
    finally:
        cv2.setNumThreads(threads)
    status = CV2_STATUS.get(int(code), 'UNKNOWN(%d)' % code)
    if code != 0 or pano is None or pano.size == 0:
        return int(code), status, None
    return int(code), status, pano[:, :, ::-1].astype(np.float64) / 255.0


def cv2_reference(imgs, ours):
    modes, panos = {}, {}
    for key, flag in (('panorama', cv2.Stitcher_PANORAMA), ('scans', cv2.Stitcher_SCANS)):
        code, status, pano = cv2_stitch(imgs, flag)
        modes[key] = {'status_code': code, 'status': status, 'size': None if pano is None else list(pano.shape[:2])}
        panos[key] = pano
    return {'ours_size': None if ours is None else list(ours.shape[:2]), 'modes': modes}, panos


# --- figures -----------------------------------------------------------------------------------

def show(ax, img, title):
    if img is None:
        ax.text(0.5, 0.5, 'n/a', ha='center', va='center')
    else:
        ax.imshow(np.clip(img, 0, 1))
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(str(path), dpi=80)
    plt.close(fig)


def fig_blend(path, blend, figdata):
    panos = figdata.get('blend', {})
    fig = plt.figure(figsize=(11, 6))
    gs = fig.add_gridspec(3, 2, width_ratios=[2, 1])
    for k, mode in enumerate(MODES):
        show(fig.add_subplot(gs[k, 0]), panos.get(mode), '%s (gain compensation off)' % mode)
    ax = fig.add_subplot(gs[:, 1])
    sets = [(n, s['summary']) for n, s in blend['sets'].items() if s['kind'] == 'synthetic']
    for j, (name, summ) in enumerate(sets):
        for k, mode in enumerate(MODES):
            v = summ[mode]['seam_step_gain_off']
            ax.bar(j + (k - 1) * 0.27, v['median'] if v else 0, 0.25, color='C%d' % k, label=mode if j == 0 else None)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([n for n, _ in sets], fontsize=8)
    ax.set_ylabel('seam step (median, 0-1 scale)')
    ax.set_title('seam step, gain %.2f per image, compensation off' % BLEND_GAIN, fontsize=8)
    if sets:
        ax.legend(fontsize=8)
    save_fig(fig, path)


def fig_gain(path, gain, figdata):
    pan = figdata.get('gain', {})
    fig = plt.figure(figsize=(11, 5))
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1])
    show(fig.add_subplot(gs[0, 0]), pan.get('off'), 'gain compensation off')
    show(fig.add_subplot(gs[1, 0]), pan.get('on'), 'gain compensation on')
    ax = fig.add_subplot(gs[:, 1])
    sets = [(n, s['summary']) for n, s in gain['sets'].items() if s['kind'] == 'synthetic']
    for j, (name, summ) in enumerate(sets):
        for k, g in enumerate(GAINS):
            for q, key in enumerate(('seam_step_gain_off', 'seam_step_gain_on')):
                v = summ[str(g)][key]
                ax.bar(j * 4 + k + (q - 0.5) * 0.4, v['median'] if v else 0, 0.38, color='C%d' % q,
                       label=key.replace('seam_step_', '') if j == 0 and k == 0 else None)
    ax.set_xticks([j * 4 + 1 for j in range(len(sets))])
    ax.set_xticklabels([n for n, _ in sets], fontsize=8)
    ax.set_ylabel('seam step (median)')
    ax.set_title('per-image gain %s' % ', '.join(map(str, GAINS)), fontsize=8)
    if sets:
        ax.legend(fontsize=8)
    save_fig(fig, path)


def fig_runtime(path, rt):
    fig, ax = plt.subplots(figsize=(8, 3 + 0.4 * len(rt['sets'])))
    names = [n for n, s in rt['sets'].items() if s['status'] == 'ok']
    left = np.zeros(len(names))
    stages = ('harris', 'descriptors', 'matching', 'ransac', 'warp', 'blend')
    for k, st in enumerate(stages):
        vals = np.array([rt['sets'][n]['stages_s'][st] for n in names])
        ax.barh(range(len(names)), vals, left=left, color='C%d' % k, label=st)
        left += vals
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(['%s\n%dx%d' % (n, *rt['sets'][n]['image_shape']) for n in names], fontsize=8)
    ax.set_xlabel('seconds (median of %d)' % RUNS)
    ax.legend(fontsize=8)
    save_fig(fig, path)


def fig_failures(path, cases, inputs):
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    for ax, (name, c) in zip(axs.ravel(), cases.items()):
        a, b = inputs[name][1], inputs[name][2]
        side = np.ones((max(a.shape[0], b.shape[0]), a.shape[1] + b.shape[1], 3))
        side[:a.shape[0], :a.shape[1]] = a
        side[:b.shape[0], a.shape[1]:] = b
        reason = c['reason'] or 'stitched, %d inliers' % c['inliers']
        show(ax, side, '%s: %s\n%s' % (name, c['status'].upper(), textwrap.fill(reason, 60)))
    save_fig(fig, path)


def fig_cv2(path, rows):
    fig, axs = plt.subplots(len(rows), 2, figsize=(11, 3.2 * len(rows)), squeeze=False)
    for r, (name, ours, cv_pano, cv_info) in enumerate(rows):
        show(axs[r, 0], ours, '%s: ours (feather)' % name)
        show(axs[r, 1], cv_pano, '%s: cv2.Stitcher %s (reference)' % (name, cv_info))
    save_fig(fig, path)


# --- driver ------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Evaluation: blend and gain ablation, runtime, failure cases, cv2 reference.')
    ap.add_argument('--out', default=str(ROOT / 'results'))
    ap.add_argument('--seeds', type=int, default=DEFAULT_SEEDS)
    ap.add_argument('--quick', action='store_true', help='1 seed and small synthetic views (for the tests)')
    ap.add_argument('--sets', nargs='+', default=list(DEFAULT_SETS), metavar='NAME',
                    help='built-in synthetic sets (%s) or directories DATA/NAME/ of ordered images' % ', '.join(SYNTH))
    ap.add_argument('--data', default=str(ROOT / 'data'), help='directory holding the real sets')
    return ap.parse_args(argv)


def evaluate(args):
    if args.seeds < 1:
        raise ValueError('--seeds must be at least 1 (got %d)' % args.seeds)
    sets = resolve_sets(args.sets, args.data)
    seeds = 1 if args.quick else args.seeds
    blend_sec, gain_sec, rt_sec, cv_sec, cv_rows = {}, {}, {}, {}, []
    figdata = {}
    for name, kind, payload in sets:
        if kind == 'synthetic':
            blend_sec[name] = blend_ablation_synth(payload, seeds, args.quick, figdata)
            gain_sec[name] = gain_ablation_synth(payload, seeds, args.quick, figdata)
            imgs, Hs_true, _, _ = synth_chain(payload, 0, BLEND_GAIN, args.quick)
            Hs, why = estimate(imgs)
            ctx = {'imgs': imgs, 'Hs': Hs, 'reason': why}
            rt_Hs = Hs_true
        else:
            ctx = real_context(payload)
            blend_sec[name] = real_blend(ctx, figdata)
            gain_sec[name] = real_gain(ctx, figdata)
            rt_Hs = ctx['Hs']
        rt_sec[name] = runtime(ctx['imgs'], rt_Hs) if rt_Hs is not None else \
            {'status': 'failed', 'reason': ctx['reason'], 'runs': RUNS}
        ours = compose_many(ctx['imgs'], ctx['Hs'], 'feather')[0] if ctx['Hs'] is not None else None
        entry, panos = cv2_reference(ctx['imgs'], ours)
        cv_sec[name] = entry
        key = next((k for k in ('panorama', 'scans') if panos[k] is not None), None)
        cv_rows.append((name, ours, panos[key] if key else None,
                        key if key else 'failed (%s)' % entry['modes']['panorama']['status']))
    cases, inputs = failure_cases(args.quick)
    result = {'config': {'sets': [s[0] for s in sets], 'seeds': seeds, 'quick': bool(args.quick)},
              'machine': {'processor': platform.processor(), 'python': platform.python_version()},
              'blend_ablation': {'sets': blend_sec}, 'gain_ablation': {'sets': gain_sec},
              'runtime': {'sets': rt_sec}, 'failure_cases': cases,
              'cv2_reference': {'cv2_version': cv2.__version__, 'sets': cv_sec}}
    return clean(result), figdata, inputs, cv_rows


def write_all(out, result, figdata, inputs, cv_rows):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for fn, args in ((fig_blend, (result['blend_ablation'], figdata)), (fig_gain, (result['gain_ablation'], figdata)),
                         (fig_runtime, (result['runtime'],)), (fig_failures, (result['failure_cases'], inputs)),
                         (fig_cv2, (cv_rows,))):
            name = 'eval_' + fn.__name__[4:] + '.png'
            written.append(out / name)
            fn(out / name, *args)
        written.append(out / 'eval_metrics.json')
        written[-1].write_text(json.dumps(result, indent=1, allow_nan=False))
    except BaseException:
        for p in written:
            if p.is_file():
                p.unlink()
        raise


def summarize(r):
    print('blend ablation, median seam step with gain compensation off / on:')
    for name, s in r['blend_ablation']['sets'].items():
        if s['kind'] == 'synthetic':
            print('  %-11s ' % name + '   '.join('%s %.4f/%.4f' % (m, s['summary'][m]['seam_step_gain_off']['median'],
                                                                  s['summary'][m]['seam_step_gain_on']['median'])
                                                  for m in MODES))
    for name, s in r['runtime']['sets'].items():
        if s['status'] == 'ok':
            print('runtime %-11s %s' % (name, ' '.join('%s %.3f' % kv for kv in s['stages_s'].items())))
    for name, c in r['failure_cases'].items():
        print('failure %-15s %s' % (name, c['reason'] or 'ok'))
    for name, s in r['cv2_reference']['sets'].items():
        print('cv2 %-11s %s' % (name, ', '.join('%s %s %s' % (k, v['status'], v['size']) for k, v in s['modes'].items())))


def main(argv=None):
    args = parse_args(argv)
    t0 = time.perf_counter()
    try:
        result, figdata, inputs, cv_rows = evaluate(args)
        write_all(args.out, result, figdata, inputs, cv_rows)
    except (OSError, ValueError, MemoryError) as e:
        raise SystemExit('FAILED: %s' % e)
    summarize(result)
    print('wrote %s and %d figures in %.1f s' % (Path(args.out) / 'eval_metrics.json', len(FIGURES), time.perf_counter() - t0))


if __name__ == '__main__':
    main()
