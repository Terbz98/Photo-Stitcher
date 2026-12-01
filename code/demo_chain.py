"""Checkpoint A: 3-image synthetic chain (sea.jpg views), estimated to the centre, three blends.
Writes results/chain3_panorama.png and results/chain3_metrics.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from eval_m1 import corner_error
from stitch import compose_many, estimate_chain, load
from synth import make_chain

ROOT = Path(__file__).resolve().parent.parent
CFG = dict(size=(300, 400), overlap=0.35, rot_deg=4.0, scale=1.05, gain=1.15, noise=0.01, seed=0)


def main():
    base = load(ROOT / 'data' / 'base' / 'sea.jpg', width=0)
    imgs, H_true = make_chain(base, 3, **CFG)
    Hs = estimate_chain(imgs)
    err = [corner_error(H, T, im.shape) for im, H, T in zip(imgs, Hs, H_true)]
    panos = {m: compose_many(imgs, Hs, m) for m in ('overwrite', 'feather', 'pyramid')}
    fig = plt.figure(figsize=(12, 10))
    for i, im in enumerate(imgs):
        ax = fig.add_subplot(4, 3, i + 1)
        ax.imshow(im)
        ax.set_title('view %d%s, corner error %.2f px' % (i, ' (reference)' if i == 1 else '', err[i]))
        ax.axis('off')
    for k, (m, (pano, info)) in enumerate(panos.items()):
        ax = fig.add_subplot(4, 1, k + 2)
        ax.imshow(pano)
        ax.set_title('%s, gains %s' % (m, ', '.join('%.3f' % g for g in info['gains'])))
        ax.axis('off')
    fig.suptitle('3-image synthetic chain: rot 4 deg, scale 1.05, gain 1.15 per step, 35% overlap')
    fig.tight_layout()
    out = ROOT / 'results'
    fig.savefig(str(out / 'chain3_panorama.png'), dpi=100)
    plt.close(fig)
    metrics = dict(config=CFG, corner_error_px=err, mean_corner_error_px=float(np.mean(err)),
                   gains=panos['feather'][1]['gains'], true_gains=[CFG['gain'] ** (1 - i) for i in range(3)],
                   canvas=panos['feather'][1]['canvas'])
    (out / 'chain3_metrics.json').write_text(json.dumps(metrics, indent=1, allow_nan=False))
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
