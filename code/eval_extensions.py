"""Tasks 7-8: evaluation of the optimal seam and the cylindrical projection. Writes results/ext_metrics.json,
results/ext_ghost.png, results/ext_cylinder.png.

    eval_extensions.py [--quick] [--out DIR]

ghosting   Two views of a 300x600 crop (sea/lab5/lab7 at 800 px, the crops of eval_blend.py), overlap 200 px,
           true homography, gain compensation off. Disturbances in the overlap: a moving object (a 40x120 px
           block seen only by the right view, left / centre / right of the overlap, or only by the left view
           across the overlap's left edge), a misregistration (right view cut 4 px off from where its homography
           puts it), both, and a brightness step (right view x GAIN_STEP). Modes overwrite / feather / pyramid / seam.
           Metrics:
           - ghost fraction (no brightness step): share of overlap pixels whose result differs by more than
             GHOST_TOL (any channel, 0-1 scale) from BOTH views, i.e. a mix that neither camera saw.
           - objects cut: per object pixel (where the background differs from it by > 0.1), alpha = how much of
             the object the result shows (least squares over the channels); intact if >= 95% of its pixels have
             alpha > 0.8 (shown) or < 0.2 (hidden), cut otherwise (half shown, or faded).
           - seam visibility: the largest step the blend adds per row (seam_visibility), mean over the rows.
             Ghost fraction alone rewards any hard cut (overwrite scores 0); this one penalises it.
cylinder   Synthetic rotation views (synth.make_rotation_views: camera turned about its vertical axis, 400x300
           px, horizontal field of view 65 deg) of sea.jpg wrapped on a cylinder, CYL_SEEDS noise seeds. Planar pipeline (stitch.py)
           vs cylinder first (--fov 65): status, canvas size, and for the cylinder the error of each view's
           centre position against the truth (px, max over views).
Any failure prints one line `FAILED: ...` on stderr and exits 1.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cylinder import focal_from_fov, to_cylinder
from eval_blend import crops
from homography import apply_h
from imfilter import to_gray
from stitch import compose_many, estimate_chain, load
from synth import make_rotation_views

ROOT = Path(__file__).resolve().parent.parent
MODES = ('overwrite', 'feather', 'pyramid', 'seam')
GHOST_TOL = 0.05
OVERLAP = 200
OBJ_W, OBJ_H, OBJ_VALUE = 40, 120, 0.95
OBJECTS = (None, 'left', 'centre', 'right', 'edge')
MISREG = (0, 4)
GAIN_STEP = 1.2                         # gain-only case: right view 1.2x brighter, gain compensation off
FOV = 65.0
VIEW = (300, 400)
CYL_CASES = ((3, 20.0), (3, 35.0), (4, 30.0), (4, 35.0))
CYL_SEEDS = 3                           # noise seeds; base sea.jpg (lab5 is out-of-focus bokeh and has no corners)
INTACT = 0.95                           # share of object pixels fully present or fully absent for 'intact'


def shift(dx):
    return np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1.0]])


# --- ghosting ----------------------------------------------------------------------------------

def ghost_case(scene, obj, misreg, gain=1.0):
    """Views a, b of `scene` (b moved by misreg px, scaled by gain and carrying the object), the canvas images
    A, B each view shows (same canvas as compose_many), the overlap mask, the object mask and the background
    the object hides."""
    h, w = scene.shape[:2]
    cut, start = w // 2 + OVERLAP // 2, w // 2 - OVERLAP // 2
    a = scene[:, :cut].copy()
    b = np.clip(scene[:, start + misreg:] * gain, 0.0, 1.0)   # a view stays a valid image
    objmask = np.zeros((h, w - misreg), bool)
    bg = np.zeros((h, w - misreg, 3))
    y = (h - OBJ_H) // 2
    if obj == 'edge':                       # seen by the left view only, straddling the overlap's left edge
        bg[:] = scene[:, :w - misreg]
        x = start - OBJ_W // 2
        a[y:y + OBJ_H, x:x + OBJ_W] = OBJ_VALUE
        objmask[y:y + OBJ_H, x:x + OBJ_W] = True
    elif obj is not None:                   # seen by the right view only, inside the overlap
        x = {'left': 10, 'centre': (OVERLAP - OBJ_W) // 2, 'right': OVERLAP - OBJ_W - 10}[obj]
        b[y:y + OBJ_H, x:x + OBJ_W] = OBJ_VALUE
        objmask[y:y + OBJ_H, start + x:start + x + OBJ_W] = True
    A = np.zeros((h, w - misreg, 3))
    B = np.zeros_like(A)
    A[:, :cut] = a
    B[:, start:start + b.shape[1]] = b
    if obj != 'edge':
        bg[:] = A
    ov = np.zeros(A.shape[:2], bool)
    ov[:, start:cut] = True
    objmask &= np.abs(bg - OBJ_VALUE).max(axis=2) > 0.1    # only where the background differs from the object
    ma = np.zeros(A.shape[:2], bool)
    mb = np.zeros(A.shape[:2], bool)
    ma[:, :cut] = True
    mb[:, start:start + b.shape[1]] = True
    return [a, b], [np.eye(3), shift(float(start))], A, B, ov, objmask, bg, ma, mb


def ghost_fraction(pano, A, B, ov):
    da = np.abs(pano - A).max(axis=2)
    db = np.abs(pano - B).max(axis=2)
    return float(np.mean(np.minimum(da, db)[ov] > GHOST_TOL))


def seam_visibility(pano, A, B, ov, ma, mb):
    """Largest step the blend adds per row, averaged over the overlap rows (0-1 grey scale). In each row,
    over horizontal neighbour pairs with at least one pixel in the overlap: the step the result has that no
    view has, min over the views covering both pixels of |signed step of the result - signed step of the view|
    (the whole |step of the result| where no view covers both); the row maximum is taken. A hard cut between
    views of different brightness, a flipped gradient, or misaligned detail, scores about the jump it leaves;
    a blend that spreads the change over many pixels scores a fraction of it."""
    g = lambda im: np.diff(to_gray(im), axis=1)
    both = lambda m: m[:, 1:] & m[:, :-1]
    go = g(pano)
    far = np.inf
    ea = np.where(both(ma), np.abs(go - g(A)), far)
    eb = np.where(both(mb), np.abs(go - g(B)), far)
    added = np.where(both(ma) | both(mb), np.minimum(ea, eb), np.abs(go))
    pair = (ov[:, 1:] | ov[:, :-1]) & both(ma | mb)
    ex = np.where(pair, added, 0.0)
    rows = ov.any(axis=1)
    return float(ex.max(axis=1)[rows].mean()) if rows.any() else 0.0


def object_state(pano, bg_canvas, objmask):
    """Per object pixel alpha = (pano - background) / (object - background), least squares over the channels:
    1 = object shown, 0 = background shown. Returns (present share alpha > 0.8, partial share 0.2..0.8)."""
    if not objmask.any():
        return None
    bg = bg_canvas[objmask]
    d = OBJ_VALUE - bg
    alpha = ((pano[objmask] - bg) * d).sum(axis=1) / (d * d).sum(axis=1)
    present = float(np.mean(alpha > 0.8))
    return {'present': present, 'partial': float(np.mean((alpha >= 0.2) & (alpha <= 0.8)))}


def intact(st):
    """The object is shown whole or hidden whole: >= INTACT of its pixels on one side (None if unmeasurable)."""
    if st is None:
        return None
    return st['present'] >= INTACT or (1.0 - st['present'] - st['partial']) >= INTACT


def ghosting(quick, figdata):
    rows = []
    images = ('sea',) if quick else ('sea', 'lab5', 'lab7')
    for img in images:
        full = load(ROOT / 'data' / 'base' / (img + '.jpg'), width=800)
        for k, (y0, x0, scene) in enumerate(crops(full)):
            if quick and k > 0:
                break
            cases = [(obj, mr, 1.0) for obj in OBJECTS for mr in MISREG if obj is not None or mr > 0]
            cases.append((None, 0, GAIN_STEP))
            for obj, mr, gain in cases:
                imgs, Hs, A, B, ov, om, bg, ma, mb = ghost_case(scene, obj, mr, gain)
                g, vis, sv = {}, {}, {}
                for m in MODES:
                    pano, _ = compose_many(imgs, Hs, m, gain=False)
                    if pano.shape != A.shape:
                        raise ValueError('canvas %s != expected %s' % (pano.shape, A.shape))
                    g[m] = ghost_fraction(pano, A, B, ov) if gain == 1.0 else None
                    vis[m] = object_state(pano, bg, om)
                    sv[m] = seam_visibility(pano, A, B, ov, ma, mb)
                    if img == 'sea' and k == 0 and obj == 'centre' and mr == 0:
                        figdata.setdefault('ghost', {})[m] = pano
                rows.append({'image': img, 'y0': y0, 'x0': x0, 'object_position': obj, 'misreg_px': mr, 'gain': gain,
                             'ghost': g, 'object': vis if obj is not None else None, 'seam_visibility': sv})
    summary = {}
    for label, sel in (('moving_object', lambda r: r['object_position'] is not None and r['misreg_px'] == 0),
                       ('misregistration', lambda r: r['object_position'] is None and r['misreg_px'] > 0),
                       ('both', lambda r: r['object_position'] is not None and r['misreg_px'] > 0),
                       ('gain', lambda r: r['gain'] != 1.0)):
        rs = [r for r in rows if sel(r)]
        summary[label] = {'cases': len(rs)}
        for key in ('ghost', 'seam_visibility'):
            if rs[0][key][MODES[0]] is not None:
                summary[label][key] = {m: {'median': float(np.median([r[key][m] for r in rs])),
                                           'max': float(np.max([r[key][m] for r in rs]))} for m in MODES}
        if rs[0]['object'] is not None:
            states = [r['object'] for r in rs]
            summary[label]['objects_cut'] = {m: sum(intact(s[m]) is False for s in states) for m in MODES}
            summary[label]['objects_measured'] = {m: sum(s[m] is not None for s in states) for m in MODES}
    return {'tolerance': GHOST_TOL, 'overlap_px': OVERLAP, 'rows': rows, 'summary': summary}


# --- cylinder ----------------------------------------------------------------------------------

def cylinder_cases(quick, figdata):
    rows = []
    f = focal_from_fov(VIEW[1], FOV)
    cases = CYL_CASES[:2] if quick else CYL_CASES
    base_name = 'sea'
    base = load(ROOT / 'data' / 'base' / (base_name + '.jpg'), width=0)
    for seed in range(1 if quick else CYL_SEEDS):
        for n, step in cases:
            imgs, x0s, _ = make_rotation_views(base, f, n, step, VIEW, noise=0.01, seed=seed)
            row = {'base': base_name, 'seed': seed, 'views': n, 'yaw_step_deg': step, 'fov_deg': FOV, 'focal_px': f,
                   'total_view_deg': (n - 1) * step + FOV}
            row['planar'], p_pano = run_pipeline(imgs)
            cyls = [to_cylinder(im, f)[0] for im in imgs]
            row['cylinder'], c_pano = run_pipeline(cyls)
            if row['cylinder']['status'] == 'ok':
                Hs = row['cylinder'].pop('Hs')
                c = np.array([[(cyls[0].shape[1] - 1) / 2.0, (cyls[0].shape[0] - 1) / 2.0]])
                ref = n // 2
                err = [float(np.linalg.norm(apply_h(H, c)[0] - c[0] - [x0s[i] - x0s[ref], 0.0]))
                       for i, H in enumerate(Hs)]
                row['cylinder']['centre_error_px_max'] = max(err)
            row['planar'].pop('Hs', None)
            if seed == 0 and (n, step) == (3, 35.0):
                figdata['cyl3'] = (p_pano, c_pano)
            if seed == 0 and (n, step) == (4, 35.0):
                figdata['cyl4'] = (None, c_pano)
            rows.append(row)
    return {'rows': rows}


def run_pipeline(imgs):
    try:
        Hs = estimate_chain(imgs)
        pano, info = compose_many(imgs, Hs, 'pyramid')
    except ValueError as e:
        return {'status': 'failed', 'reason': str(e)}, None
    return {'status': 'ok', 'canvas': info['canvas'], 'Hs': Hs}, pano


# --- figures and driver ------------------------------------------------------------------------

def show(ax, img, title):
    if img is None:
        ax.text(0.5, 0.5, 'failed', ha='center', va='center')
    else:
        ax.imshow(np.clip(img, 0, 1))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def figures(out, result, figdata):
    g = figdata.get('ghost', {})
    fig, axs = plt.subplots(1, len(MODES), figsize=(12, 3.2))
    for ax, m in zip(axs, MODES):
        p = g.get(m)
        show(ax, None if p is None else p[:, 180:420], '%s' % m)
    fig.suptitle('overlap with a moving object seen by one view only (centre case)', fontsize=9)
    fig.tight_layout()
    fig.savefig(str(out / 'ext_ghost.png'), dpi=110)
    plt.close(fig)
    fig, axs = plt.subplots(3, 1, figsize=(10, 9))
    p3, c3 = figdata.get('cyl3', (None, None))
    _, c4 = figdata.get('cyl4', (None, None))
    show(axs[0], p3, 'planar, 3 views, 35 deg apart (135 deg in total)')
    show(axs[1], c3, 'cylinder, same 3 views')
    show(axs[2], c4, 'cylinder, 4 views, 35 deg apart (170 deg; planar fails)')
    fig.tight_layout()
    fig.savefig(str(out / 'ext_cylinder.png'), dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Evaluate the optimal seam and the cylindrical projection.')
    ap.add_argument('--quick', action='store_true', help='one crop and two cylinder cases (for the tests)')
    ap.add_argument('--out', default=str(ROOT / 'results'))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    out = Path(args.out)
    try:
        figdata = {}
        result = {'quick': bool(args.quick), 'ghosting': ghosting(args.quick, figdata),
                  'cylinder': cylinder_cases(args.quick, figdata)}
        out.mkdir(parents=True, exist_ok=True)
        figures(out, result, figdata)
        (out / 'ext_metrics.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    except (OSError, ValueError, MemoryError) as e:
        raise SystemExit('FAILED: %s' % e)
    for label, s in result['ghosting']['summary'].items():
        print('%-16s (%d cases)' % (label, s['cases']))
        for key in ('ghost', 'seam_visibility'):
            if key in s:
                print('   %-16s ' % key + '  '.join('%s %.4f/%.4f' % (m, s[key][m]['median'], s[key][m]['max'])
                                                for m in MODES) + '  (median/max)')
        if 'objects_cut' in s:
            print('   objects cut      ' + '  '.join('%s %d' % kv for kv in s['objects_cut'].items()))
    for r in result['cylinder']['rows']:
        p, c = r['planar'], r['cylinder']
        print('cyl seed %d n=%d step %2.0f (%3.0f deg): planar %-6s %-12s cylinder %-6s %-12s centre err %s px'
              % (r['seed'], r['views'], r['yaw_step_deg'], r['total_view_deg'], p['status'], p.get('canvas', ''),
                 c['status'], c.get('canvas', ''), '%.2f' % c['centre_error_px_max'] if 'centre_error_px_max' in c else '-'))
    print('total %.1f s' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
