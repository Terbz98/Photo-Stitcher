import numpy as np
from imfilter import gaussian_blur
from warp import bilinear

OFFS = np.arange(-17.5, 18.0, 5.0)          # 8 samples across a 40 px window
ORIENT_SIGMA = 4.5                          # MOPS: orientation from the gradient of the image blurred at 4.5 px
ORIENT_BORDER = 26                          # px: a rotated 40 px window reaches 17.5 * sqrt(2) + 1 from its centre


def orientations(gray, pts, sigma=ORIENT_SIGMA):
    """Dominant gradient angle (radians) at each point: atan2 of the smoothed gradient (MOPS)."""
    g = gaussian_blur(gray, sigma)
    gy, gx = np.gradient(g)
    vx, _ = bilinear(gx, pts[:, 0], pts[:, 1])
    vy, _ = bilinear(gy, pts[:, 0], pts[:, 1])
    return np.arctan2(vy, vx)


def describe(gray, pts, sigma=2.5, orient=False):
    """8x8 patch from a blurred 40x40 window, zero-mean unit-variance. Returns (N, 64).
    orient=True rotates the sampling grid to each point's dominant gradient direction (orientations),
    so the descriptor does not change when the image rotates; the points need ORIENT_BORDER px of border."""
    if len(pts) == 0:
        return np.zeros((0, OFFS.size ** 2))
    blurred = gaussian_blur(gray, sigma)
    dx, dy = np.meshgrid(OFFS, OFFS)
    if orient:
        th = orientations(gray, pts)[:, None, None]
        c, s = np.cos(th), np.sin(th)
        dx, dy = c * dx[None] - s * dy[None], s * dx[None] + c * dy[None]
    xs = pts[:, 0][:, None, None] + dx
    ys = pts[:, 1][:, None, None] + dy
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
