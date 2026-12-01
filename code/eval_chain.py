"""M3: chain accuracy on synthetic sea.jpg chains. Writes results/chain_metrics.json.

5 cases x seeds 0-9, n = 3 and 4 images. Per run: mean corner error (drift) and overlap
misalignment (seams, see metrics.overlap_misalignment). Summary: median, p90, max.
"""
import json
import time
from pathlib import Path

import numpy as np

import stitch
from eval_m1 import corner_error
from metrics import overlap_misalignment
from synth import make_chain

ROOT = Path(__file__).resolve().parent.parent
SIZE = (300, 400)
NS = (3, 4)
SEEDS = tuple(range(10))
CASES = [
    ('shift 35%', dict(overlap=0.35)),
    ('shift 30%', dict(overlap=0.30)),
    ('shift 40%', dict(overlap=0.40)),
    ('rotation 5 deg/pair', dict(overlap=0.40, rot_deg=5)),
    ('gain 1.2/image', dict(overlap=0.40, gain=1.2, noise=0.02)),
]


def run_one(base, n, kw, seed):
    imgs, H_true = make_chain(base, n, size=SIZE, seed=seed, **kw)
    Hs = stitch.estimate_chain(imgs)
    corner = float(np.mean([corner_error(H, T, im.shape) for im, H, T in zip(imgs, Hs, H_true)]))
    return corner, overlap_misalignment(Hs, H_true, imgs[0].shape)


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    return {'median': float(np.median(x)), 'p90': float(np.percentile(x, 90)), 'max': float(x.max())}


def main():
    t0 = time.perf_counter()
    base = stitch.load(ROOT / 'data' / 'base' / 'sea.jpg', width=0)
    runs = []
    for n in NS:
        for case, kw in CASES:
            for seed in SEEDS:
                corner, mis = run_one(base, n, kw, seed)
                runs.append({'n': n, 'case': case, 'seed': seed, 'corner_err_px': corner, 'misalignment_px': mis})
    result = {'image': 'sea.jpg', 'size': list(SIZE), 'runs': runs, 'summary': {}}
    for n in NS:
        sub = [r for r in runs if r['n'] == n]
        result['summary'][str(n)] = {
            'runs': len(sub),
            'corner_err_px': summary([r['corner_err_px'] for r in sub]),
            'misalignment_px': summary([r['misalignment_px'] for r in sub]),
            'per_case': {c: {'corner_err_px': summary([r['corner_err_px'] for r in sub if r['case'] == c]),
                             'misalignment_px': summary([r['misalignment_px'] for r in sub if r['case'] == c])}
                         for c, _ in CASES},
        }
        s = result['summary'][str(n)]
        print('n=%d (%d runs)' % (n, len(sub)))
        print('  %-22s %24s   %24s' % ('', 'corner err px', 'misalignment px'))
        print('  %-22s %7s %7s %7s   %7s %7s %7s' % ('', 'med', 'p90', 'max', 'med', 'p90', 'max'))
        rows = [('all', s['corner_err_px'], s['misalignment_px'])] + \
               [(c, v['corner_err_px'], v['misalignment_px']) for c, v in s['per_case'].items()]
        for name, ce, mi in rows:
            print('  %-22s %7.2f %7.2f %7.2f   %7.2f %7.2f %7.2f' %
                  (name, ce['median'], ce['p90'], ce['max'], mi['median'], mi['p90'], mi['max']))
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'chain_metrics.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    print('total %.1f s' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
