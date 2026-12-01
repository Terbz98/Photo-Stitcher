"""M2: stitch two-image sets end to end, save panoramas, match figures and a blend comparison.
Stand-in data: synthetic pairs written to data/synth/<name>/ (real photo sets go in data/<set>/)."""
import json
from pathlib import Path

import numpy as np

from stitch import compose, estimate_pair, load, match_figure, save
from synth import make_pair

ROOT = Path(__file__).resolve().parent.parent
SETS = [('sea', dict(jitter=20, rot_deg=4, gain=1.25, noise=0.01, seed=3)),
        ('lab7', dict(jitter=12, rot_deg=-3, gain=0.8, noise=0.01, seed=5))]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = ROOT / 'results'
    summary = {}
    for name, kw in SETS:
        base = load(ROOT / 'data' / 'base' / (name + '.jpg'), width=0)
        H0, W0 = base.shape[:2]
        size = (min(360, int(H0 * 0.55)), min(480, int(W0 * 0.52)))
        a, b, _ = make_pair(base, size=size, **kw)
        d = ROOT / 'data' / 'synth' / name
        save(d / 'a.jpg', a)
        save(d / 'b.jpg', b)
        a, b = load(d / 'a.jpg'), load(d / 'b.jpg')          # go through files, like real input
        H, m, info = estimate_pair(a, b)
        if H is None:
            summary[name] = {'failed': True, **info}
            continue
        variants = [('overwrite, no gain', 'overwrite', False), ('overwrite + gain', 'overwrite', True),
                    ('feather, no gain', 'feather', False), ('feather + gain', 'feather', True)]
        fig, ax = plt.subplots(2, 2, figsize=(12, 7))
        for axis, (title, mode, gain) in zip(ax.ravel(), variants):
            pano, cinfo = compose(a, b, H, mode, gain)
            axis.imshow(pano)
            axis.set_title(title)
            axis.axis('off')
        fig.tight_layout()
        fig.savefig(str(out / ('m2_%s_blend_compare.png' % name)), dpi=110)
        plt.close(fig)
        save(out / ('m2_%s_pano.jpg' % name), pano)
        match_figure(out / ('m2_%s_matches.png' % name), a, b, m, pano,
                     'feather blend, gain %.2f (true gain ratio %.2f)' % (cinfo['gain'], 1 / kw['gain']))
        info.update(cinfo)
        info['true_gain_ratio'] = 1 / kw['gain']
        summary[name] = info
    (out / 'm2_metrics.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
