"""Optimal seam between overlapping canvas images (Lab 8 seam-carving DP applied to the overlap).

findOptSeam is copied from Lab 8 (code/findOptSeam.py) (unchanged apart from comments).
"""
import sys

import numpy as np

from harris import max_filter

OUTSIDE_COST = 1e6                      # energy of a canvas pixel outside the overlap: far above any path inside
EDGE_COST = 1e3                         # extra energy within EDGE_MARGIN px of the overlap's edges
EDGE_MARGIN = 16                        # px; about half the support of the coarsest pyramid level
DIFF_RADIUS = 16                        # px; the difference is max-filtered over this radius, so the seam keeps
                                        # this far from where the images differ (the pyramid blend would fade it)
CENTRE_PULL = 1e-3                      # per pixel at the far end of the overlap: only breaks ties


def findOptSeam(energy, seamDirection):
    """
    Following Avidan & Shamir (2007)
    Finds optimal seam by the given energy of an image
    Returns mask with 0 mean a pixel is in the seam
    """

    if seamDirection == 0:  # vertical seam
        # Padding
        M = np.pad(energy, ((0, 0), (1, 1)),
                   mode='constant', constant_values=sys.float_info.max)
        h, w = M.shape
        # Forward accumulation (dynamic programming):
        # M[i, j] = e[i, j] + min(M[i-1, j-1], M[i-1, j], M[i-1, j+1])
        for i in range(1, h):
            upLeft = M[i - 1, 0:w - 2]
            up = M[i - 1, 1:w - 1]
            upRight = M[i - 1, 2:w]
            M[i, 1:w - 1] += np.minimum(np.minimum(upLeft, up), upRight)
        # Find minimal energy in the last row
        idx = np.argmin(M[h - 1, :])
        seamEnergy = M[h - 1, idx]

        # Initialize for backtracking (same length as image height)
        optSeamIndexArray = np.zeros(h, dtype=np.uint32)
        optSeamIndexArray[-1] = idx

        # Backtrack: from the bottom row up, the smallest of the 3 neighbours above.
        for i in range(h - 2, -1, -1):
            j = int(optSeamIndexArray[i + 1])
            offset = int(np.argmin(M[i, j - 1:j + 2]))  # 0, 1 or 2
            optSeamIndexArray[i] = j - 1 + offset

        # Remove padding offset and clamp to valid range
        optSeamIndexArray = np.clip(optSeamIndexArray - 1, 0, w - 2)
        return optSeamIndexArray, seamEnergy
    else:  # horizontal seam: a vertical seam of the transposed energy, one row index per column
        optSeamIndexArray, seamEnergy = findOptSeam(energy.T, 0)
        return optSeamIndexArray, seamEnergy


def _check(imgs, masks):
    try:
        imgs, masks = list(imgs), list(masks)
    except TypeError:
        raise ValueError('images and masks must be sequences of arrays') from None
    if len(imgs) == 0:
        raise ValueError('need at least one image')
    if len(masks) != len(imgs):
        raise ValueError('need one mask per image (got %d images, %d masks)' % (len(imgs), len(masks)))
    shape = np.shape(imgs[0])
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError('image 0 must be an H x W x 3 array, got shape %s' % (shape,))
    for i, (im, m) in enumerate(zip(imgs, masks)):
        if np.shape(im) != shape:
            raise ValueError('image %d has shape %s, expected %s like image 0' % (i, np.shape(im), shape))
        if np.shape(m) != shape[:2]:
            raise ValueError('mask %d must have shape %s, got %s' % (i, shape[:2], np.shape(m)))
    imgs = [np.asarray(im, dtype=np.float64) for im in imgs]
    for i, im in enumerate(imgs):
        if not np.all(np.isfinite(im)):
            raise ValueError('image %d must be finite (found NaN or inf)' % i)
    return imgs, [np.asarray(m, dtype=bool) for m in masks]


def seam_labels(imgs, masks):
    """Label map (H x W int, -1 where no image covers the pixel) choosing one image per canvas pixel.

    Images are added in list order (left to right, or top to bottom). Each new image k is cut against
    the composite of the images before it along the minimum-cost seam through their overlap, where a
    pixel's cost is the colour difference, the largest absolute RGB-channel difference max_c |composite - image k|
    (so a chroma-only change is as visible as a brightness change; Lab 8 findOptSeam; see
    seam_energy for the edge margin and the tie-break toward the middle). The
    seam runs top to bottom if the two footprints are offset more horizontally than vertically
    (centroids), otherwise left to right; image k takes the overlap on its own side of the seam.
    Pixels covered by a single image always get that image."""
    imgs, masks = _check(imgs, masks)
    labels = np.full(masks[0].shape, -1, dtype=np.int64)
    labels[masks[0]] = 0
    comp = imgs[0] * masks[0][..., None]
    for k in range(1, len(imgs)):
        covered = labels >= 0
        ov = covered & masks[k]
        gk = imgs[k]
        labels[masks[k] & ~covered] = k
        if ov.any():
            _cut(labels, comp, gk, covered, masks[k], ov, k)
        comp = np.where((labels == k)[..., None], gk, comp)
    return labels


def _centroid(m):
    ys, xs = np.nonzero(m)
    return xs.mean(), ys.mean()


def _cut(labels, comp, gk, covered, mk, ov, k):
    (cx, cy), (kx, ky) = _centroid(covered), _centroid(mk)
    vertical = abs(kx - cx) >= abs(ky - cy)
    after = (kx > cx) if vertical else (ky > cy)    # image k lies right of (below) the composite
    rows, cols = np.nonzero(ov)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    box = ov[r0:r1, c0:c1]
    diff = np.abs(comp[r0:r1, c0:c1] - gk[r0:r1, c0:c1]).max(axis=2)
    if DIFF_RADIUS > 0:
        diff = max_filter(np.where(ov[r0:r1, c0:c1], diff, 0.0), DIFF_RADIUS)
    if not vertical:                                # work on the transpose: the seam always runs down
        box, diff = box.T, diff.T
    idx, _ = findOptSeam(seam_energy(box, diff), 0)
    pos = np.arange(box.shape[1])[None, :]
    first = pos <= idx.astype(np.int64)[:, None]    # composite's side (left / top) includes the seam
    take = box & (~first if after else first)
    sub = labels[r0:r1, c0:c1]
    sub[take.T if not vertical else take] = k


def seam_energy(box, diff):
    """Energy for a top-to-bottom seam through the overlap `box` (True = overlap) with colour difference `diff` (max over RGB channels).
    Outside the overlap: OUTSIDE_COST. Within `margin` px of the overlap's left or right edge: EDGE_COST extra,
    so the pyramid blend has room on both sides of the seam (a seam at the edge of an image's footprint leaves
    a one-sided, visible step); margin = min(EDGE_MARGIN, median overlap width / 4), and rows whose overlap is
    too narrow keep their whole overlap. Plus a tiny pull toward the middle of each row's overlap, so equal
    paths (flat or identical content) pass through the middle instead of the first column."""
    h, w = box.shape
    widths = box.sum(axis=1)
    m = int(min(EDGE_MARGIN, np.median(widths[widths > 0]) // 4))
    if m > 0:
        c = np.concatenate([np.zeros((h, 1)), np.cumsum(box, axis=1)], axis=1)   # c[:, j] = ov count in [0, j)
        j = np.arange(w)
        lo, hi = np.clip(j - m, 0, w), np.clip(j + m + 1, 0, w)
        core = (c[:, hi] - c[:, lo]) == (hi - lo)[None, :]
        core &= (j - m >= 0)[None, :] & (j + m < w)[None, :]
        core[~core.any(axis=1)] = box[~core.any(axis=1)]
    else:
        core = box
    j = np.arange(w)[None, :]
    first = np.where(box.any(axis=1), np.argmax(box, axis=1), 0)[:, None]
    last = np.where(box.any(axis=1), w - 1 - np.argmax(box[:, ::-1], axis=1), 0)[:, None]
    middle = np.abs(j - (first + last) / 2.0) / max(w, 1)
    energy = diff + CENTRE_PULL * middle + EDGE_COST * (box & ~core)
    return np.where(box, energy, OUTSIDE_COST)
