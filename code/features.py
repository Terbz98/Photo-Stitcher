import numpy as np
from imfilter import gaussian_blur
from warp import bilinear

OFFS = np.arange(-17.5, 18.0, 5.0)          # 8 samples across a 40 px window


def describe(gray, pts, sigma=2.5):
    """8x8 patch from a blurred 40x40 window, zero-mean unit-variance. Returns (N, 64)."""
    if len(pts) == 0:
        return np.zeros((0, OFFS.size ** 2))
    blurred = gaussian_blur(gray, sigma)
    dx, dy = np.meshgrid(OFFS, OFFS)
    xs = pts[:, 0][:, None, None] + dx[None]
    ys = pts[:, 1][:, None, None] + dy[None]
    d, _ = bilinear(blurred, xs, ys)
    d = d.reshape(len(pts), -1)
    d = d - d.mean(axis=1, keepdims=True)
    return d / (d.std(axis=1, keepdims=True) + 1e-8)


def match(da, db, ratio=0.7):
    """SSD + ratio test + mutual check. Returns index pairs (M, 2) into a and b."""
    if len(da) < 1 or len(db) < 2:
        return np.zeros((0, 2), dtype=int)
    ssd = (da ** 2).sum(1)[:, None] + (db ** 2).sum(1)[None, :] - 2.0 * da @ db.T
    ssd = np.maximum(ssd, 0.0)
    order = np.argsort(ssd, axis=1)
    ia = np.arange(len(da))
    best, second = order[:, 0], order[:, 1]
    passed = np.sqrt(ssd[ia, best]) < ratio * np.sqrt(ssd[ia, second])
    mutual = np.argmin(ssd, axis=0)[best] == ia
    keep = passed & mutual
    return np.stack([ia[keep], best[keep]], axis=1)
