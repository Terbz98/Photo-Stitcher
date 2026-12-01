"""Cylindrical projection: images from a camera turning about its vertical axis become translations
of each other on a cylinder of radius f (the focal length in pixels) around the camera."""
import numpy as np

from warp import bilinear

EDGE_TOL = 1e-6                         # px: samples this close outside the image border count as on it


def focal_from_fov(width, fov_deg):
    """Focal length in pixels of a pinhole camera whose image `width` px wide spans fov_deg horizontally."""
    fov = float(fov_deg)
    if not (0.0 < fov < 180.0):
        raise ValueError('horizontal field of view must be in (0, 180) degrees, got %r' % (fov_deg,))
    return (width / 2.0) / np.tan(np.deg2rad(fov) / 2.0)


def to_cylinder(img, f, crop=True):
    """Inverse-map img onto a cylinder of radius f px. Cylinder pixel (cx_o + dx, cy_o + dy) shows the
    ray at angle theta = dx / f and height dy / f, i.e. source pixel (cx + f tan theta, cy + dy / cos theta),
    with (cx, cy) the image centre. The output is centred, has the parity of the input size (images of at
    least 3 px per side, f >= 1 px) and keeps every column whose ray hits the image. crop=True keeps only the rows valid in every column (top and bottom curve inward by
    cos(theta_max)), so the mask is all True; crop=False keeps the full height, invalid pixels 0.
    Returns (cylinder image, validity mask)."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim not in (2, 3) or img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError('image must be H x W or H x W x C, got shape %s' % (img.shape,))
    f = float(f)
    if not (np.isfinite(f) and f > 0):
        raise ValueError('focal length must be a positive finite number of pixels, got %r' % (f,))
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    # output size keeps the parity of the input, so offsets from the centre are integers (odd sizes)
    # or half-integers (even sizes); a very long focal length reproduces the input (once cx^3 / (3 f^2) is
    # below EDGE_TOL, e.g. f >= 5e6 px for an 800 px wide image)
    dx = _offsets(w, f * np.arctan((cx + EDGE_TOL) / f))        # |f tan(dx / f)| <= cx + EDGE_TOL
    th_out = np.abs(dx).max() / f                               # angle of the outermost retained column
    dy = _offsets(h, (cy + EDGE_TOL) * (np.cos(th_out) if crop else 1.0))
    th = dx / f
    xs = np.broadcast_to(cx + f * np.tan(th), (dy.size, dx.size))
    ys = cy + dy[:, None] / np.cos(th)[None, :]
    out, valid = bilinear(img, _snap(xs, w - 1), _snap(ys, h - 1))
    return out, valid


def _snap(v, hi):
    c = np.clip(v, 0.0, hi)
    return np.where(np.abs(v - c) <= EDGE_TOL, c, v)


def _offsets(n, reach):
    """Centred offsets k - (m - 1) / 2, k = 0..m-1: m has the parity of n, m <= n, and every
    |offset| <= reach (m >= 1)."""
    m = 2 * int(np.floor(reach)) + 1 if n % 2 else 2 * int(np.floor(reach + 0.5))
    m = int(min(max(m, 1), n))
    return np.arange(m, dtype=np.float64) - (m - 1) / 2.0
