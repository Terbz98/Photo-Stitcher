"""Before/after ablation of the robustness options added after the proposal review (group 10 feedback).
Writes results/robust_metrics.json (strict JSON) and results/robust_ablation.png.

    eval_robust.py [--out DIR] [--seeds N] [--quick] [--sets NAME ...] [--data DIR] [--fov DEG|auto]

Synthetic sections (ground truth known; success = mean corner error < 5 px, as M1):
  rotation       second view rotated 0-45 deg: plain 8x8 patch vs --orient (dominant gradient orientation)
  clustering     high-contrast texture ('foliage') outside the overlap, overlap contrast x1 / x0.5 / x0.3:
                 strongest 500 corners vs --anms (adaptive non-maximal suppression); share of corners in the overlap
  cylinder       views from a camera turned about its vertical axis (FOV 65 deg), projected on the cylinder;
                 ideal (pure yaw) and handheld (each view rolled by up to +-2 deg and shifted by up to +-6 px):
                 --model homography / similarity / translation, worst error of any view corner (px)
  white_balance  3-view chain, views with per-channel white balance (1, 1, 1), (1.12, 1, 0.85), (0.88, 1, 1.15):
                 worst per-channel mean step across an overlap with no gain / luminance gain / --rgb-gain
Real sets (directories DATA/NAME/ holding >= 2 photos in file-name order, left to right; no ground truth):
  real           each configuration (baseline, anms, orient, anms+orient, rgb-gain, app = what the app runs; with
                 --fov also the cylinder models; --fov auto: each set's FOV from its first photo's EXIF): status and failure
                 reason, inliers per pair, overlap photometric error and overlap sharpness per pair, straight-line bending of
                 the panorama (metrics.py), plus cv2.Stitcher's status and straight-line bending on the same photos
Any failure prints one line `FAILED: ...` on stderr, exits 1 and writes nothing.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import stitch
from cylinder import focal_from_fov, to_cylinder
from eval_m1 import corner_error
from evaluate import IMAGE_SUFFIXES, SET_NAME, clean, cv2_stitch
from harris import detect_corners
from homography import apply_h
from imfilter import gaussian_blur, to_gray
from metrics import line_bending, overlap_photometric_error, overlap_sharpness
from synth import make_chain, make_pair, make_rotation_views
from warp import canvas_for, warp_to_canvas

ROOT = Path(__file__).resolve().parent.parent
SUCCESS_PX = 5.0
ROT_DEGS = (0, 10, 15, 20, 30, 45)
ROT_BASES = ('sea', 'lab7')
ROT_SIZE = (240, 320)
CLUSTER_SIZE = (480, 640)               # big enough that more than 500 corner candidates exist
CLUSTER_CONTRAST = (1.0, 0.5, 0.3)
CLUSTER_OVERLAP = 0.35
CYL_FOV = 65.0
CYL_VIEW = (300, 400)
CYL_CASES = ((3, 20.0), (3, 35.0), (4, 30.0), (4, 35.0), (5, 30.0))
HANDHELD_ROLL_DEG, HANDHELD_DY_PX = 2.0, 6.0
MODELS = ('homography', 'similarity', 'translation')
WHITE_BALANCE = ((1.0, 1.0, 1.0), (1.12, 1.0, 0.85), (0.88, 1.0, 1.15))
GAIN_MODES = (('none', False), ('luminance', True), ('rgb', 'rgb'))
REAL_CONFIGS = (('baseline', {}, True), ('anms', {'anms': True}, True), ('orient', {'orient': True}, True),
                ('anms+orient', {'anms': True, 'orient': True}, True), ('rgb-gain', {}, 'rgb'),
                ('app', {'anms': True, 'retry': True}, 'rgb'))    # what the app runs (photos.stitch_args)


def base(name):
    return stitch.load(ROOT / 'data' / 'base' / (name + '.jpg'), width=0)


def pair_result(a, b, H_true, **kw):
    H, _, info = stitch.estimate_pair(a, b, **kw)
    err = corner_error(H, H_true, a.shape) if H is not None else None
    return {'ok': err is not None and err < SUCCESS_PX, 'corner_error_px': err, 'inliers': info['inliers'],
            'reason': None if H is not None else stitch.failure_reason(info)}


def summary(rows):
    errs = [r['corner_error_px'] for r in rows if r['ok']]
    return {'success': sum(r['ok'] for r in rows), 'cases': len(rows),
            'median_error_px': float(np.median(errs)) if errs else None}


# --- synthetic sections --------------------------------------------------------------------------

def rotation(seeds, quick):
    out = {}
    for name in ROT_BASES[:1] if quick else ROT_BASES:
        b = base(name)
        rows = []
        for deg in (0, 15, 30) if quick else ROT_DEGS:
            row = {'rot_deg': deg}
            for label, orient in (('plain', False), ('orient', True)):
                runs = [pair_result(*make_pair(b, size=ROT_SIZE, overlap=0.5, rot_deg=deg, seed=s), orient=orient)
                        for s in range(seeds)]
                row[label] = summary(runs)
            rows.append(row)
        out[name] = rows
    return out


def foliage_scene(b, size, overlap, contrast, seed=1):
    """b with blurred-noise texture (std 0.25) outside the columns the two views share, and the shared columns'
    contrast scaled by `contrast`. Returns the scene and the first overlap column in view a."""
    H0, W0 = b.shape[:2]
    h, w = size
    shift = int(round(w * (1 - overlap)))
    ax = (W0 - (w + shift)) // 2
    x0, x1 = ax + shift, ax + w
    rng = np.random.default_rng(seed)
    tex = gaussian_blur(rng.random((H0, W0)), 1.5)
    tex = np.clip((tex - tex.mean()) / tex.std() * 0.25 + 0.5, 0, 1)[..., None].repeat(3, axis=2)
    s = b.copy()
    strip = s[:, x0:x1]
    m = strip.mean(axis=(0, 1))
    s[:, x0:x1] = m + (strip - m) * contrast
    s[:, :x0], s[:, x1:] = tex[:, :x0], tex[:, x1:]
    return s, shift


def clustering(seeds, quick, figdata):
    b = base('sea')
    rows = []
    for k in CLUSTER_CONTRAST[:2] if quick else CLUSTER_CONTRAST:
        scene, shift = foliage_scene(b, CLUSTER_SIZE, CLUSTER_OVERLAP, k)
        row = {'overlap_contrast': k}
        for label, use in (('top500', False), ('anms', True)):
            runs, share = [], []
            for s in range(seeds):
                a, bb, H = make_pair(scene, size=CLUSTER_SIZE, overlap=CLUSTER_OVERLAP, seed=s)
                pts, _ = detect_corners(to_gray(a), 500, use_anms=use)
                share.append(float(np.mean(pts[:, 0] >= shift)))
                runs.append(pair_result(a, bb, H, anms=use))
                if s == 0 and k == CLUSTER_CONTRAST[1]:
                    figdata.setdefault('cluster', {'img': a, 'shift': shift})[label] = pts
            row[label] = dict(summary(runs), inliers=[r['inliers'] for r in runs],
                              corners_in_overlap=float(np.mean(share)))
        rows.append(row)
    return {'view': list(CLUSTER_SIZE), 'rows': rows}


def similarity_about(c, deg, dy):
    th = np.deg2rad(deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = c - R @ c + [0.0, dy]
    return np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [0, 0, 1.0]])


def cylinder_views(b, f, n, step, seed, handheld):
    """Cylinder images and the true maps of each into the reference (n // 2)."""
    imgs, x0s, _ = make_rotation_views(b, f, n, step, CYL_VIEW, noise=0.01, seed=seed)
    cyl = [to_cylinder(im, f)[0] for im in imgs]
    h, w = cyl[0].shape[:2]
    c = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    rng = np.random.default_rng(100 + seed)
    S = [similarity_about(c, rng.uniform(-HANDHELD_ROLL_DEG, HANDHELD_ROLL_DEG),
                          rng.uniform(-HANDHELD_DY_PX, HANDHELD_DY_PX)) if handheld else np.eye(3) for _ in range(n)]
    views = [warp_to_canvas(im, Sk, (h, w))[0] if handheld else im for im, Sk in zip(cyl, S)]
    r = n // 2
    shift = lambda i: np.array([[1, 0, x0s[i] - x0s[r]], [0, 1, 0], [0, 0, 1.0]])
    return views, [S[r] @ shift(i) @ np.linalg.inv(S[i]) for i in range(n)]


def worst_corner(Hs, Hs_true, shape):
    h, w = shape[:2]
    c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    return float(max(np.linalg.norm(apply_h(H, c) - apply_h(Ht, c), axis=1).max() for H, Ht in zip(Hs, Hs_true)))


def cylinder(seeds, quick):
    b = base('sea')
    f = focal_from_fov(CYL_VIEW[1], CYL_FOV)
    out = {}
    for cond, handheld in (('ideal', False), ('handheld', True)):
        rows = []
        for n, step in CYL_CASES[1:3] if quick else CYL_CASES:
            row = {'views': n, 'yaw_step_deg': step, 'total_view_deg': (n - 1) * step + CYL_FOV}
            for model in MODELS:
                errs, fails = [], []
                for s in range(seeds):
                    views, Hs_true = cylinder_views(b, f, n, step, s, handheld)
                    try:
                        Hs = stitch.estimate_chain(views, model=model)
                    except ValueError as e:
                        fails.append(str(e))
                        continue
                    errs.append(worst_corner(Hs, Hs_true, views[0].shape))
                row[model] = {'ok': len(errs), 'cases': seeds, 'worst_corner_px_max': max(errs) if errs else None,
                              'worst_corner_px_median': float(np.median(errs)) if errs else None, 'failures': fails}
            rows.append(row)
        out[cond] = rows
    return {'fov_deg': CYL_FOV, 'handheld': {'roll_deg': HANDHELD_ROLL_DEG, 'dy_px': HANDHELD_DY_PX}, 'rows': out}


def white_balance(seeds, figdata):
    b = base('sea') * 0.7
    rows = []
    for s in range(seeds):
        imgs, Hs = make_chain(b, 3, size=(300, 400), overlap=0.4, seed=s)
        imgs = [np.clip(im * np.array(wb), 0, 1) for im, wb in zip(imgs, WHITE_BALANCE)]
        T, size = canvas_for([im.shape[:2] for im in imgs], Hs)
        warped = [warp_to_canvas(im, T @ H, size) for im, H in zip(imgs, Hs)]
        row = {'seed': s}
        for label, g in GAIN_MODES:
            pano, info = stitch.compose_many(imgs, Hs, 'feather', g)
            steps = []
            for i in range(len(imgs) - 1):
                ov = warped[i][1] & warped[i + 1][1]
                a = np.clip(warped[i][0][ov] * np.asarray(info['gains'][i]), 0, 1)
                c = np.clip(warped[i + 1][0][ov] * np.asarray(info['gains'][i + 1]), 0, 1)
                steps.append(float(np.abs(a.mean(axis=0) - c.mean(axis=0)).max()))
            row[label] = {'worst_channel_step': max(steps), 'gains': info['gains']}
            if s == 0:
                figdata.setdefault('wb', {})[label] = pano
        rows.append(row)
    return {'white_balance': [list(w) for w in WHITE_BALANCE], 'rows': rows}


# --- real sets -----------------------------------------------------------------------------------

def resolve_real(names, data_dir):
    out = []
    for name in dict.fromkeys(names):
        d = Path(data_dir) / name
        if not SET_NAME.match(name) or not d.is_dir():
            raise ValueError('no such set %r: expected a directory of photos %s' % (name, Path(data_dir) / '<name>'))
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        if len(files) < 2:
            raise ValueError('set %r needs at least 2 images in %s (found %d)' % (name, d, len(files)))
        out.append((name, files))
    return out


def real_run(imgs, files, opts, gain):
    names = [p.name for p in files]
    H_pair, pairs = [], []
    for i in range(len(imgs) - 1):
        H, _, info = stitch.estimate_pair_retry(imgs[i], imgs[i + 1], **opts)
        pairs.append({'pair': [i, i + 1], 'matches': info['matches'], 'inliers': info['inliers'], 'ok': H is not None,
                      'options': info['options']})
        if H is None:
            return {'status': 'failed', 'pairs': pairs, 'reason': 'pair (%d, %d) %s -> %s: %s' % (
                i, i + 1, names[i], names[i + 1], stitch.failure_reason(info, names[i:i + 2]))}
        H_pair.append(H)
    try:
        Hs = stitch.chain_homographies(H_pair)
        pano, info = stitch.compose_many(imgs, Hs, 'feather', gain)
    except ValueError as e:
        return {'status': 'failed', 'pairs': pairs, 'reason': str(e)}
    T, size = canvas_for([im.shape[:2] for im in imgs], Hs)
    warped, masks = zip(*[warp_to_canvas(im, T @ H, size) for im, H in zip(imgs, Hs)])
    return {'status': 'ok', 'pairs': pairs, 'reason': None, 'canvas': info['canvas'], 'gains': info['gains'],
            'photometric_error': overlap_photometric_error(warped, masks, info['gains']),
            'sharpness': overlap_sharpness(pano, warped, masks),
            'line_bending': line_bending(pano, valid=np.any(masks, axis=0))}


def real_sets(sets, fov):
    out = {}
    for name, files in sets:
        imgs = [stitch.load(p) for p in files]
        entry = {'files': [p.name for p in files], 'configs': {}}
        for label, opts, gain in REAL_CONFIGS:
            entry['configs'][label] = real_run(imgs, files, opts, gain)
        if fov is not None:
            set_fov = stitch.exif_fov(files[0], imgs[0]) if fov == 'auto' else fov
            entry['fov_deg'] = set_fov
            if any(im.shape[1] != imgs[0].shape[1] for im in imgs):
                raise ValueError('set %r: --fov needs photos of one width' % name)
            f = focal_from_fov(imgs[0].shape[1], set_fov)
            cyl = [to_cylinder(im, f)[0] for im in imgs]
            for model in MODELS:
                entry['configs']['cylinder-' + model] = real_run(cyl, files, {'model': model}, True)
        code, status, cv_pano = cv2_stitch(imgs, 0)
        entry['cv2_panorama'] = {'status_code': code, 'status': status,
                                 'line_bending': None if cv_pano is None else line_bending(cv_pano)}
        out[name] = entry
    return out


# --- figure and driver ---------------------------------------------------------------------------

def figure(path, result, figdata):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    a = ax[0, 0]
    for k, (name, rows) in enumerate(result['rotation'].items()):
        degs = np.array([r['rot_deg'] for r in rows]) + 0.4 * k        # offset so overlapping lines stay visible
        for label, style in (('plain', '--o'), ('orient', '-s')):
            a.plot(degs, [r[label]['success'] / r[label]['cases'] for r in rows], style, label='%s, %s' % (name, label))
    a.set_xlabel('rotation of the second view (deg)')
    a.set_ylabel('success rate (corner error < 5 px)')
    a.set_title('Rotation: plain vs oriented descriptor')
    a.set_ylim(-0.05, 1.05)
    a.legend(fontsize=8)
    a = ax[0, 1]
    c = figdata['cluster']
    a.imshow(c['img'])
    for label, col in (('top500', 'r'), ('anms', 'lime')):
        p = c[label]
        a.plot(p[:, 0], p[:, 1], '.', ms=4, color=col, label='%s: %.0f%% in overlap' % (label, 100 * np.mean(p[:, 0] >= c['shift'])))
    a.axvline(c['shift'], color='w', lw=1)
    a.set_title('Clustering: strongest 500 (red) vs ANMS (green); overlap right of the line')
    a.legend(fontsize=8, loc='lower left')
    a.axis('off')
    a = ax[1, 0]
    rows = result['cylinder']['rows']
    labels = ['%s\n%d x, %g\N{DEGREE SIGN}' % (cond, r['views'], r['total_view_deg']) for cond in rows for r in rows[cond]]
    x = np.arange(len(labels))
    for k, model in enumerate(MODELS):
        v = [r[model]['worst_corner_px_max'] if r[model]['worst_corner_px_max'] is not None else np.nan
             for cond in rows for r in rows[cond]]
        a.bar(x + (k - 1) * 0.27, v, 0.27, label=model)
    a.set_xticks(x)
    a.set_xticklabels(labels, fontsize=7)
    a.set_xlabel('views x total field of view')
    a.set_ylabel('worst view-corner error (px)')
    a.set_title('Cylinder: alignment model')
    a.legend(fontsize=8)
    a = ax[1, 1]
    wb = figdata['wb']
    strip = np.vstack([wb[label] for label, _ in GAIN_MODES])
    a.imshow(strip)
    h = wb['none'].shape[0]
    for k, (label, _) in enumerate(GAIN_MODES):
        step = result['white_balance']['rows'][0][label]['worst_channel_step']
        a.text(5, k * h + 18, '%s gain: colour step %.3f' % (label, step), color='w', fontsize=8,
               bbox={'facecolor': 'k', 'alpha': 0.6, 'pad': 2})
    a.set_title('White balance shift between views: no / luminance / RGB gain')
    a.axis('off')
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
    plt.close(fig)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Before/after ablation: --anms, --orient, --model, --rgb-gain.')
    ap.add_argument('--out', default=str(ROOT / 'results'))
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--quick', action='store_true', help='1 seed and fewer cases (for the tests)')
    ap.add_argument('--sets', nargs='*', default=[], metavar='NAME', help='real photo sets: directories DATA/NAME/')
    ap.add_argument('--data', default=str(ROOT / 'data'))
    ap.add_argument('--fov', type=stitch.fov_arg, default=None, metavar='DEG|auto',
                    help='horizontal field of view of the camera of the real sets (auto: from each set\'s EXIF); '
                         'adds the cylinder models')
    return ap.parse_args(argv)


def run(args):
    if args.seeds < 1:
        raise ValueError('--seeds must be at least 1 (got %d)' % args.seeds)
    sets = resolve_real(args.sets, args.data)
    seeds = 1 if args.quick else args.seeds
    figdata = {}
    result = {'config': {'seeds': seeds, 'quick': bool(args.quick), 'success_px': SUCCESS_PX},
              'rotation': rotation(seeds, args.quick), 'clustering': clustering(seeds, args.quick, figdata),
              'cylinder': cylinder(seeds, args.quick), 'white_balance': white_balance(seeds, figdata),
              'real': real_sets(sets, args.fov)}
    return clean(result), figdata


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    try:
        result, figdata = run(args)
        out.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=1, allow_nan=False)
        figure(out / 'robust_ablation.png', result, figdata)
        (out / 'robust_metrics.json').write_text(text)
    except (OSError, ValueError, MemoryError) as e:
        for f in ('robust_ablation.png', 'robust_metrics.json'):
            (out / f).unlink(missing_ok=True)
        raise SystemExit('FAILED: %s' % ' '.join(str(e).split()))
    for name, rows in result['rotation'].items():
        for r in rows:
            print('rotation %-5s %2d deg: plain %d/%d  orient %d/%d' % (name, r['rot_deg'], r['plain']['success'],
                  r['plain']['cases'], r['orient']['success'], r['orient']['cases']))
    for r in result['clustering']['rows']:
        print('clustering contrast x%.1f: top500 %d/%d (%.0f%% in overlap)  anms %d/%d (%.0f%%)' % (
            r['overlap_contrast'], r['top500']['success'], r['top500']['cases'], 100 * r['top500']['corners_in_overlap'],
            r['anms']['success'], r['anms']['cases'], 100 * r['anms']['corners_in_overlap']))
    for cond, rows in result['cylinder']['rows'].items():
        for r in rows:
            print('cylinder %-8s %d views %3.0f deg: ' % (cond, r['views'], r['total_view_deg']) + '  '.join(
                '%s %s' % (m, '-' if r[m]['worst_corner_px_max'] is None else '%.1f px' % r[m]['worst_corner_px_max'])
                for m in MODELS))
    for r in result['white_balance']['rows']:
        print('white balance seed %d: ' % r['seed'] + '  '.join('%s %.3f' % (g, r[g]['worst_channel_step'])
                                                                for g, _ in GAIN_MODES))
    for name, e in result['real'].items():
        print('real %s (cv2: %s%s)' % (name, e['cv2_panorama']['status'], bend_text(e['cv2_panorama']['line_bending'])))
        for label, c in e['configs'].items():
            print('  %-22s %s' % (label, 'ok' + bend_text(c['line_bending']) if c['status'] == 'ok'
                                   else 'FAILED ' + c['reason']))


def bend_text(b):
    if not b or not b['lines']:
        return ''
    return ', line bending median %.1f px (%d lines)' % (b['median_px'], b['lines'])


if __name__ == '__main__':
    main()
