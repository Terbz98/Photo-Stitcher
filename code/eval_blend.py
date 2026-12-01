"""M4 / Task 3: seam step of overwrite, feather and pyramid blends on a gain sweep.

Images sea/lab5/lab7 (800 px wide), 300x600 crops (4 per image, those that fit), overlaps 60/120/200 px,
gain 1.1/1.3 on the right view. Per case: seam_step (metrics.seam_step) for each blend and the ratios.
Writes results/blend_sweep.json.
"""
import json
import time
from pathlib import Path

import numpy as np

from metrics import seam_step
from stitch import compose_many, load

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ('sea', 'lab5', 'lab7')
OVERLAPS = (60, 120, 200)
GAINS = (1.1, 1.3)
MODES = ('overwrite', 'feather', 'pyramid')


def shift(dx):
    return np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1.0]])


def crops(full):
    """(y0, x0, 300x600 scene darkened by 0.7) for the four corner-ish crops that fit."""
    H, W = full.shape[:2]
    for y0 in (0, max(0, H - 300) // 2):
        for x0 in (0, max(0, W - 600) // 2):
            scene = full[y0:y0 + 300, x0:x0 + 600] * 0.7
            if scene.shape[:2] == (300, 600):
                yield y0, x0, scene


def measure(scene, overlap, gain):
    """Seam step per blend mode for two views of `scene` overlapping by `overlap` px, right view scaled by gain."""
    cut, start = 300 + overlap // 2, 300 - overlap // 2
    a, b = scene[:, :cut].copy(), scene[:, start:].copy() * gain
    return {m: seam_step(compose_many([a, b], [np.eye(3), shift(float(start))], m, False)[0], scene,
                         start - 10, cut + 10) for m in MODES}


def sweep(cases=None):
    """Run the sweep; `cases` optionally restricts to (image, y0, x0, overlap, gain) tuples."""
    rows = []
    for img in IMAGES:
        full = load(ROOT / 'data' / 'base' / (img + '.jpg'), width=800)
        for y0, x0, scene in crops(full):
            for ov in OVERLAPS:
                for g in GAINS:
                    if cases is not None and (img, y0, x0, ov, g) not in cases:
                        continue
                    st = measure(scene, ov, g)
                    rows.append({'image': img, 'y0': y0, 'x0': x0, 'overlap': ov, 'gain': g, 'steps': st,
                                 'pyr_over_feather': st['pyramid'] / st['feather'],
                                 'pyr_over_overwrite': st['pyramid'] / st['overwrite'],
                                 'pyramid_grey_levels': st['pyramid'] * 255})
    return rows


def main():
    t0 = time.perf_counter()
    rows = sweep()
    pf = np.array([r['pyr_over_feather'] for r in rows])
    po = np.array([r['pyr_over_overwrite'] for r in rows])
    gl = np.array([r['pyramid_grey_levels'] for r in rows])
    summ = {'cases': len(rows),
            'pyr_over_feather': {'min': float(pf.min()), 'median': float(np.median(pf)), 'max': float(pf.max())},
            'pyr_over_overwrite': {'median': float(np.median(po)), 'max': float(po.max())},
            'pyramid_grey_levels_max': float(gl.max())}
    print('cases %d | pyramid/feather min %.2f med %.2f max %.2f | pyramid/overwrite max %.3f | pyramid step max %.2f grey levels'
          % (len(rows), pf.min(), np.median(pf), pf.max(), po.max(), gl.max()))
    print('worst cases by pyramid/feather:')
    for r in sorted(rows, key=lambda r: -r['pyr_over_feather'])[:5]:
        print('  %-5s y0=%-3d x0=%-3d overlap=%-3d gain=%.1f  pyr/feather %.2f  pyr/overwrite %.3f' %
              (r['image'], r['y0'], r['x0'], r['overlap'], r['gain'], r['pyr_over_feather'], r['pyr_over_overwrite']))
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'blend_sweep.json').write_text(json.dumps({'summary': summ, 'cases': rows}, indent=1, allow_nan=False))
    print('total %.1f s' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
