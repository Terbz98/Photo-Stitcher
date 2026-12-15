"""Shared evaluation metrics for chains and blends (used by eval_chain.py, eval_blend.py and the tests)."""
import numpy as np

from homography import apply_h
from imfilter import to_gray

SEAM_STEP_ROWS = 32                     # rows per band in seam_step (pixel noise averages out over a band)


def overlap_misalignment(Hs_est, Hs_true, shape, step=10):
    """Worst neighbour misalignment inside the overlaps, in px of the reference frame.

    Hs_est / Hs_true map each image into the reference (centre) image. shape is the (h, w) of the images.
    For each neighbour pair (i, i+1): take a grid (every `step` px, plus the last row and column) over image i+1 and keep
    the points whose true position in image i, q = H_true[i]^-1 H_true[i+1] p, falls inside image i. For those,
    measure the distance in the reference frame between where the estimate puts the point via image i+1,
    H_est[i+1] p, and via image i, H_est[i] q. Per pair the metric is the mean of these distances; the
    result is the maximum over pairs (0.0 for a single image or when no pair overlaps).
    """
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.union1d(np.arange(0, w, step), w - 1), np.union1d(np.arange(0, h, step), h - 1))
    grid = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
    per_pair = []
    for i in range(len(Hs_est) - 1):
        q = apply_h(np.linalg.inv(Hs_true[i]) @ Hs_true[i + 1], grid)
        inside = (q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1)
        if not inside.any():
            continue
        via_next = apply_h(Hs_est[i + 1], grid[inside])
        via_this = apply_h(Hs_est[i], q[inside])
        per_pair.append(np.linalg.norm(via_next - via_this, axis=1).mean())
    return float(max(per_pair)) if per_pair else 0.0


def seam_step(pano, ref, lo, hi, block=SEAM_STEP_ROWS):
    """Max over columns x in [lo, hi) of the step the blend adds between columns x and x+1.

    D = (luminance difference between columns x+1 and x of pano) - (the same for the unblended scene
    `ref`, which supplies its own gradient and texture). The rows are split into bands of about `block`
    rows; the step is the mean over bands of |band-mean of D|. Band means average out pixel noise; the
    absolute value per band keeps opposite steps in different parts of the seam (e.g. upper half brighter,
    lower half darker) from cancelling."""
    d = np.diff(to_gray(pano), axis=1) - np.diff(to_gray(ref), axis=1)
    bands = np.array_split(d, max(1, d.shape[0] // block), axis=0)
    return float(np.mean([np.abs(b.mean(axis=0)) for b in bands], axis=0)[lo:hi].max())


# --- real photos: no ground truth -------------------------------------------------------------------

def _neighbour_overlaps(masks, min_px):
    for i in range(len(masks) - 1):
        ov = np.asarray(masks[i], bool) & np.asarray(masks[i + 1], bool)
        if ov.sum() >= min_px:
            yield i, ov


def overlap_photometric_error(warped, masks, gains, min_px=100):
    """Mean absolute RGB difference between neighbouring images inside their overlap, after gain compensation
    (gains: a scalar or [r, g, b] per image). Needs no ground truth: misalignment and colour seams both raise it.
    Returns one value per neighbour pair (None where the pair overlaps by fewer than min_px pixels)."""
    out = [None] * max(len(warped) - 1, 0)
    for i, ov in _neighbour_overlaps(masks, min_px):
        a = warped[i][ov] * np.asarray(gains[i], dtype=np.float64)
        b = warped[i + 1][ov] * np.asarray(gains[i + 1], dtype=np.float64)
        out[i] = float(np.abs(np.clip(a, 0, 1) - np.clip(b, 0, 1)).mean())
    return out


def overlap_sharpness(pano, warped, masks, min_px=100):
    """Edge sharpness kept by the blend inside each neighbour overlap: mean gradient magnitude of the panorama
    divided by the mean of the two inputs' gradient magnitudes there. About 1 for a sharp result; ghosting or
    blur from misalignment lowers it. One value per neighbour pair (None if the overlap is under min_px)."""
    def grad(img):
        g = to_gray(img)
        gy, gx = np.gradient(g)
        return np.hypot(gx, gy)
    gp = grad(pano)
    out = [None] * max(len(warped) - 1, 0)
    for i, ov in _neighbour_overlaps(masks, min_px):
        inner = ov.copy()                   # ignore the overlap's own border (the gradient of the mask edge)
        inner[1:-1, 1:-1] = ov[:-2, 1:-1] & ov[2:, 1:-1] & ov[1:-1, :-2] & ov[1:-1, 2:]
        inner[[0, -1], :] = False
        inner[:, [0, -1]] = False
        if inner.sum() < min_px:
            continue
        ref = 0.5 * (grad(warped[i])[inner].mean() + grad(warped[i + 1])[inner].mean())
        out[i] = float(gp[inner].mean() / ref) if ref > 1e-12 else None
    return out
