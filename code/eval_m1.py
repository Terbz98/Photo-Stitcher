"""M1: recover a known homography from synthetic pairs. Prints a table, writes results/m1_metrics.json."""
import json
import time
from pathlib import Path

import numpy as np

from homography import apply_h, dlt
from stitch import estimate_pair, load
from synth import make_pair

ROOT = Path(__file__).resolve().parent.parent
BASES = ['sea', 'lab7', 'lab5']
CASES = [
    ('translation', dict()),
    ('jitter 15 px', dict(jitter=15)),
    ('jitter 30 px', dict(jitter=30)),
    ('rotation 5 deg', dict(rot_deg=5)),
    ('rotation 10 deg', dict(rot_deg=10)),
    ('rotation 15 deg', dict(rot_deg=15)),
    ('scale 1.1', dict(scale=1.1)),
    ('scale 1.2', dict(scale=1.2)),
    ('gain 1.3 + noise', dict(gain=1.3, noise=0.03)),
    ('overlap 25%', dict(overlap=0.25)),
]
SEEDS = [0, 1, 2]


def corner_error(H_est, H_true, shape):
    h, w = shape[:2]
    c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    return float(np.sqrt(((apply_h(H_est, c) - apply_h(H_true, c)) ** 2).sum(axis=1)).mean())


def unit_checks():
    rng = np.random.default_rng(0)
    H = np.array([[1.1, 0.05, 30], [-0.04, 0.95, -12], [1e-4, -2e-4, 1.0]])
    src = rng.uniform(0, 500, (20, 2))
    dst = apply_h(H, src)
    assert np.abs(dlt(src, dst) - H).max() < 1e-8, 'DLT does not recover an exact homography'
    assert np.abs(dlt(src[:4], dst[:4]) - H).max() < 1e-6, '4-point DLT failed'
    print('unit checks: DLT exact recovery OK')


def main():
    unit_checks()
    rows, t0 = [], time.perf_counter()
    for base_name in BASES:
        base = load(ROOT / 'data' / 'base' / (base_name + '.jpg'), width=0)
        H0, W0 = base.shape[:2]
        size = (min(360, int(H0 * 0.55)), min(480, int(W0 * 0.52)))
        for case, kw in CASES:
            errs, inls, mats, fails = [], [], [], 0
            for seed in SEEDS:
                a, b, H_true = make_pair(base, size=size, seed=seed, **kw)
                H, _, info = estimate_pair(a, b, seed=seed)
                mats.append(info['matches'])
                inls.append(info['inliers'])
                if H is None:
                    fails += 1
                else:
                    errs.append(corner_error(H, H_true, b.shape))
            rows.append({'base': base_name, 'case': case, 'matches': float(np.mean(mats)),
                         'inliers': float(np.mean(inls)), 'failed': fails, 'runs': len(SEEDS),
                         'corner_err_px': [round(e, 3) for e in errs]})
    print('%-6s %-18s %8s %8s %7s  %s' % ('base', 'case', 'matches', 'inliers', 'failed', 'corner error px'))
    for r in rows:
        print('%-6s %-18s %8.1f %8.1f %4d/%d  %s' % (r['base'], r['case'], r['matches'], r['inliers'],
                                                    r['failed'], r['runs'], r['corner_err_px']))
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'm1_metrics.json').write_text(json.dumps(rows, indent=1))
    print('total %.1f s' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
