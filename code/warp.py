import numpy as np
from homography import apply_h

MAX_CANVAS_PIXELS = 16e6
EDGE_TOL = 1e-6                         # px: samples and bbox bounds this close to an integer border snap to it


def bilinear(img, x, y):
    """Sample img at float coordinates (x, y). Returns values and a validity mask.
    Invalid samples (outside the image by more than EDGE_TOL, NaN or infinite coordinates) are returned as 0."""
    H, W = img.shape[:2]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        valid = np.isfinite(x) & np.isfinite(y) & (x >= -EDGE_TOL) & (x <= W - 1 + EDGE_TOL) & (y >= -EDGE_TOL) & (y <= H - 1 + EDGE_TOL)
    xc = np.clip(np.where(valid, x, 0.0), 0, W - 1)
    yc = np.clip(np.where(valid, y, 0.0), 0, H - 1)
    x0 = np.clip(np.floor(xc).astype(int), 0, max(W - 2, 0))
    y0 = np.clip(np.floor(yc).astype(int), 0, max(H - 2, 0))
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx, fy = xc - x0, yc - y0
    v = valid
    if img.ndim == 3:
        fx, fy, v = fx[..., None], fy[..., None], valid[..., None]
    out = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
           + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(v, out, 0.0), valid


def _check_h(H):
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        raise ValueError('homography must be a finite 3x3 matrix')
    sv = np.linalg.svd(H, compute_uv=False)
    # Relative rank test: a determinant test wrongly rejects large pixel translations.
    if sv[0] == 0 or sv[-1] < 1e-12 * sv[0]:
        raise ValueError('homography is singular')
    return H / np.linalg.norm(H)            # projectively equal H behave identically (scale-free cutoffs)


def same_side(wc):
    """True if the homogeneous coordinates share one sign and none is near zero (scale-free)."""
    m = np.abs(wc).max()
    return bool(m > 0 and (np.all(wc > 1e-9 * m) or np.all(wc < -1e-9 * m)))


def canvas_for(shapes, Hs, max_pixels=MAX_CANVAS_PIXELS):
    """Bounding box of all images mapped by Hs into the reference frame.
    Returns translation T (3x3) and canvas (height, width). Raises ValueError for a mapping that
    is singular, sends part of an image through infinity, or needs an oversized canvas."""
    if len(shapes) != len(Hs) or len(shapes) == 0:
        raise ValueError('need one homography per image')
    pts = []
    for (h, w), H in zip(shapes, Hs):
        H = _check_h(H)
        c = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], dtype=np.float64) @ H.T
        # The homogeneous coordinate is linear over the image, so the same sign at the four
        # corners means the horizon does not cross the image.
        if not same_side(c[:, 2]):
            raise ValueError('homography sends part of an image to infinity')
        pts.append(c[:, :2] / c[:, 2:3])
    pts = np.vstack(pts)
    x0, y0 = np.floor(pts.min(axis=0) + EDGE_TOL)
    x1, y1 = np.ceil(pts.max(axis=0) - EDGE_TOL)
    w, h = int(x1 - x0) + 1, int(y1 - y0) + 1
    if w * h > max_pixels:
        raise ValueError('canvas %d x %d too large; homography is probably wrong' % (w, h))
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    return T, (h, w)


def warp_to_canvas(img, M, size):
    """Inverse warp: M maps img coordinates to canvas coordinates. Returns image and mask.
    Canvas pixels with no pre-image in img, or behind the projective plane, are 0 and invalid."""
    M = _check_h(M)
    h, w = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    Mi = np.linalg.inv(M)
    d = Mi[2, 0] * xs + Mi[2, 1] * ys + Mi[2, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        sx = (Mi[0, 0] * xs + Mi[0, 1] * ys + Mi[0, 2]) / d
        sy = (Mi[1, 0] * xs + Mi[1, 1] * ys + Mi[1, 2]) / d
    c = M @ np.array([(img.shape[1] - 1) / 2.0, (img.shape[0] - 1) / 2.0, 1.0])
    dc = Mi[2] @ (c / c[2]) if abs(c[2]) > 1e-12 else 0.0   # sign of d on the visible side
    front = d * dc > 0
    out, valid = bilinear(img, np.where(front, sx, np.nan), np.where(front, sy, np.nan))
    return out, valid


def border_weight(h, w):
    """Distance to the nearest image border, normalized to 1 at the centre."""
    x = np.minimum(np.arange(w), np.arange(w)[::-1]) + 1.0
    y = np.minimum(np.arange(h), np.arange(h)[::-1]) + 1.0
    wgt = np.minimum(y[:, None], x[None, :])
    return wgt / wgt.max()
