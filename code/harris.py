# Harris response: adapted from Lab_7/Lab7/code/FindCorners.py (find_corners), plotting removed,
# response map returned so corners can be ranked.
import numpy as np
from imfilter import filter_reflect, gaussian_blur

DX = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
DY = DX.T


def harris_response(gray, sigma=2.0, alpha=0.04):
    Ix = filter_reflect(gray, DX)
    Iy = filter_reflect(gray, DY)
    Ix2 = gaussian_blur(Ix * Ix, sigma)
    Iy2 = gaussian_blur(Iy * Iy, sigma)
    Ixy = gaussian_blur(Ix * Iy, sigma)
    return (Ix2 * Iy2 - Ixy ** 2) - alpha * (Ix2 + Iy2) ** 2


def max_filter(R, r):
    """(2r+1)x(2r+1) maximum filter, separable: rows then columns."""
    R = np.asarray(R, dtype=np.float64)
    H, W = R.shape
    P = np.pad(R, ((r, r), (0, 0)), mode='constant', constant_values=-np.inf)
    m = P[0:H]
    for i in range(1, 2 * r + 1):
        m = np.maximum(m, P[i:i + H])
    P = np.pad(m, ((0, 0), (r, r)), mode='constant', constant_values=-np.inf)
    out = P[:, 0:W]
    for j in range(1, 2 * r + 1):
        out = np.maximum(out, P[:, j:j + W])
    return out


ANMS_ROBUST = 0.9                       # MOPS c_robust: a corner is suppressed only by one >= 1/0.9 times stronger
ANMS_POOL = 2500                        # strongest local maxima considered by ANMS (bounds the N^2 distance table)
ANMS_CHUNK = 500                        # rows of the distance table computed at once (memory)


def anms(pts, resp, n_max, c_robust=ANMS_ROBUST):
    """Adaptive non-maximal suppression (Brown, Szeliski, Winder, MOPS). Each corner's suppression radius is
    its distance to the nearest corner with resp * c_robust > its own resp (inf for the strongest);
    the n_max corners with the largest radii are kept, so they spread over the image instead of
    clustering in its highest-contrast region. pts sorted strongest first. Returns indices into pts."""
    n = len(pts)
    if n <= n_max:
        return np.arange(n)
    radius = np.empty(n)
    for a in range(0, n, ANMS_CHUNK):
        b = min(a + ANMS_CHUNK, n)
        d2 = (pts[a:b, None, 0] - pts[None, :, 0]) ** 2 + (pts[a:b, None, 1] - pts[None, :, 1]) ** 2
        stronger = resp[None, :] * c_robust > resp[a:b, None]  # [i, j]: j suppresses i
        radius[a:b] = np.where(stronger, d2, np.inf).min(axis=1)
    return np.argsort(-radius, kind='stable')[:n_max]


def detect_corners(gray, n_max=500, r=6, border=20, rel_threshold=1e-4, sigma=2.0, alpha=0.04, use_anms=False):
    """Returns pts (N,2) as (x, y) and their response, strongest first. use_anms=True keeps the n_max
    corners spread out by ANMS (from the ANMS_POOL strongest local maxima), ordered by suppression radius."""
    border = max(int(border), 1)            # sub-pixel refinement reads one neighbour each side
    r = max(int(r), 1)
    if gray.shape[0] <= 2 * border or gray.shape[1] <= 2 * border:
        return np.zeros((0, 2)), np.zeros(0)
    R = harris_response(gray, sigma, alpha)
    keep = (R == max_filter(R, r)) & (R > rel_threshold * R.max())
    keep[:border, :] = False
    keep[-border:, :] = False
    keep[:, :border] = False
    keep[:, -border:] = False
    ys, xs = np.nonzero(keep)
    n_max = max(int(n_max), 0)
    order = np.argsort(-R[ys, xs])[:ANMS_POOL if use_anms else n_max]
    if use_anms:
        order = order[anms(np.stack([xs[order], ys[order]], axis=1).astype(np.float64), R[ys[order], xs[order]], n_max)]
    xs, ys = xs[order], ys[order]
    c = R[ys, xs]

    def offset(m, p):                       # vertex of the parabola through (-1, m), (0, c), (1, p)
        den = 2.0 * (2.0 * c - m - p)
        return np.clip(np.where(den > 1e-12, (p - m) / np.maximum(den, 1e-12), 0.0), -0.5, 0.5)

    h, w = gray.shape
    pts = np.stack([np.clip(xs + offset(R[ys, xs - 1], R[ys, xs + 1]), border, w - 1 - border),
                    np.clip(ys + offset(R[ys - 1, xs], R[ys + 1, xs]), border, h - 1 - border)], axis=1)
    return pts, c
