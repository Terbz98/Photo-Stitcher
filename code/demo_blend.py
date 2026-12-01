"""Blend comparison on the gain-change test: two views of one scene, view B at 1.3x gain, overlap
120 px, gain compensation OFF. Writes results/blend_compare.png and prints the seam step per mode."""
from pathlib import Path

import numpy as np

from imfilter import to_gray
from stitch import compose_many, load

ROOT = Path(__file__).resolve().parent.parent
MODES = ('overwrite', 'feather', 'pyramid')
SEAM = (240, 360)              # overlap columns on the canvas


def seam_step(pano, ref, lo, hi):
    """Max over columns x in [lo, hi) of |D_pano(x) - D_ref(x)|; D(x) is the row-mean of the luminance
    difference between columns x+1 and x. The unblended scene supplies its own gradient and texture."""
    d = lambda im: np.diff(to_gray(im), axis=1).mean(axis=0)
    return float(np.abs(d(pano) - d(ref))[lo:hi].max())


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scene = load(ROOT / 'data' / 'base' / 'sea.jpg', width=800)[120:420, 100:700] * 0.7
    imgs = [scene[:, :SEAM[1]].copy(), scene[:, SEAM[0]:].copy() * 1.3]
    Hs = [np.eye(3), np.array([[1, 0, float(SEAM[0])], [0, 1, 0], [0, 0, 1.0]])]
    panos = {m: compose_many(imgs, Hs, m, False)[0] for m in MODES}
    steps = {m: seam_step(panos[m], scene, SEAM[0] - 10, SEAM[1] + 10) for m in MODES}
    for m in MODES:
        print('%-9s seam step %.5f' % (m, steps[m]))
    zoom = (slice(60, 180), slice(SEAM[0] - 40, SEAM[1] + 40))
    fig, ax = plt.subplots(2, 3, figsize=(15, 6.6), gridspec_kw={'height_ratios': [1, 1.15]})
    for k, m in enumerate(MODES):
        ax[0, k].imshow(panos[m])
        ax[0, k].set_title('%s (seam step %.4f)' % (m, steps[m]))
        ax[0, k].axvspan(*SEAM, ymin=0, ymax=1, facecolor='none', edgecolor='yellow', lw=1)
        ax[1, k].imshow(np.clip(panos[m][zoom], 0, 1), interpolation='nearest')
        ax[1, k].set_title('zoom on the overlap')
        for a in ax[:, k]:
            a.axis('off')
    fig.suptitle('Gain-change test: B at 1.3x, 120 px overlap (yellow), no gain compensation')
    fig.tight_layout()
    out = ROOT / 'results' / 'blend_compare.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=110)
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    main()
