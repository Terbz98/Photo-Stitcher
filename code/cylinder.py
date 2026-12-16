"""Cylindrical projection: images from a camera turning about its vertical axis become translations
of each other on a cylinder of radius f (the focal length in pixels) around the camera."""
import struct

import numpy as np

from warp import bilinear

EDGE_TOL = 1e-6                         # px: samples this close outside the image border count as on it
FRAME_35MM_DIAG = float(np.hypot(36.0, 24.0))   # mm; a "35 mm equivalent" focal length matches this diagonal
EXIF_IFD_POINTER, EXIF_FOCAL_35MM = 0x8769, 0xA405   # EXIF tags: pointer to the Exif IFD, FocalLengthIn35mmFilm


def exif_focal35(data):
    """35 mm equivalent focal length (mm) stored in a JPEG's EXIF (tag FocalLengthIn35mmFilm), or None if the
    file is not a JPEG or has no such tag (most phone photos have it; webcams, screenshots and edited files often not)."""
    data = bytes(data)
    if data[:2] != b'\xff\xd8':
        return None
    try:
        i = 2
        while i + 4 <= len(data) and data[i] == 0xFF:
            marker, size = data[i + 1], struct.unpack('>H', data[i + 2:i + 4])[0]
            if marker == 0xDA:                          # start of scan: no more metadata segments
                return None
            if marker == 0xE1 and data[i + 4:i + 10] == b'Exif\x00\x00':
                return _tiff_focal35(data[i + 10:i + 2 + size])
            i += 2 + size
    except (struct.error, IndexError):
        return None
    return None


def _tiff_focal35(t):
    end = {b'II': '<', b'MM': '>'}.get(t[:2])
    if end is None:
        return None

    def entries(off):
        n = struct.unpack(end + 'H', t[off:off + 2])[0]
        for k in range(n):
            e = off + 2 + 12 * k
            tag, typ = struct.unpack(end + 'HH', t[e:e + 4])
            yield tag, typ, e + 8                       # value field (values of 4 bytes or less are stored here)

    ifd0 = struct.unpack(end + 'I', t[4:8])[0]
    for tag, typ, v in entries(ifd0):
        if tag == EXIF_IFD_POINTER:
            for tag2, typ2, v2 in entries(struct.unpack(end + 'I', t[v:v + 4])[0]):
                if tag2 == EXIF_FOCAL_35MM and typ2 == 3:      # SHORT
                    f35 = struct.unpack(end + 'H', t[v2:v2 + 2])[0]
                    return float(f35) if f35 > 0 else None
    return None


def fov_from_focal35(f35, width, height):
    """Horizontal field of view (deg) of a width x height image (as displayed) taken with a 35 mm equivalent focal
    length f35: the image diagonal spans the 43.3 mm diagonal of the 35 mm frame, so its width spans
    43.3 * width / diagonal mm, and FOV = 2 atan(that / (2 f35)). A 3:2 landscape photo gives 2 atan(36 / (2 f35))."""
    span = FRAME_35MM_DIAG * width / np.hypot(width, height)
    return float(np.rad2deg(2.0 * np.arctan(span / (2.0 * float(f35)))))


def photo_fov(data, width, height):
    """Horizontal FOV (deg) of a photo from its EXIF, or None if the photo has no 35 mm equivalent focal length."""
    f35 = exif_focal35(data)
    return None if f35 is None else fov_from_focal35(f35, width, height)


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
