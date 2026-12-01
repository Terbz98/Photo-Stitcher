# Convention: points are (x, y) in pixels. H_ab maps image b coordinates into image a coordinates.
import numpy as np


def apply_h(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H, dtype=np.float64).T
    with np.errstate(divide='ignore', invalid='ignore'):
        return p[:, :2] / p[:, 2:3]


def _normalizer(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / d if d > 1e-12 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt(src, dst):
    """Homography H with dst ~ H src, Hartley-normalized DLT. src, dst: (N>=4, 2)."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError('dlt needs N >= 4 matching points, got %d and %d' % (len(src), len(dst)))
    Ts, Td = _normalizer(src), _normalizer(dst)
    s, d = apply_h(Ts, src), apply_h(Td, dst)
    n = len(s)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:2] = s
    A[0::2, 2] = 1
    A[0::2, 6:8] = -d[:, 0:1] * s
    A[0::2, 8] = -d[:, 0]
    A[1::2, 3:5] = s
    A[1::2, 5] = 1
    A[1::2, 6:8] = -d[:, 1:2] * s
    A[1::2, 8] = -d[:, 1]
    # The reduced SVD has only 8 right vectors for the 8x9 minimal system, so use the full one there.
    _, _, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < 9)
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    scale = np.abs(H).max()
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 * scale else H / scale


def _degenerate(p, min_area=20.0):
    """True if any three of the four points are nearly collinear (triangle area*2 < min_area px^2)."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b = p[j] - p[i], p[k] - p[i]
        if abs(a[0] * b[1] - a[1] * b[0]) < min_area:
            return True
    return False


def _errors(H, src, dst):
    with np.errstate(all='ignore'):
        e = np.sqrt(((apply_h(H, src) - dst) ** 2).sum(axis=1))
    return np.where(np.isfinite(e), e, np.inf)


def ransac(src, dst, thresh=3.0, max_iters=2000, conf=0.995, seed=0):
    """Returns (H, inlier mask, iterations). dst ~ H src. H is None when no model with at least
    4 inliers exists. The mask is exactly the set of points within `thresh` px of the returned H.
    Rows with non-finite coordinates are never inliers."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    n = len(src)
    none = np.zeros(n, dtype=bool)
    finite = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1) if n == len(dst) else none
    idx_ok = np.nonzero(finite)[0]
    if len(idx_ok) < 4:
        return None, none, 0
    s, d = src[idx_ok], dst[idx_ok]
    conf = float(np.clip(conf, 0.5, 0.9999)) if np.isfinite(conf) else 0.995
    rng = np.random.default_rng(seed)
    best, best_H = np.zeros(len(s), dtype=bool), None
    needed, it = max_iters, 0
    while it < needed:
        it += 1
        idx = rng.choice(len(s), 4, replace=False)
        if _degenerate(s[idx]) or _degenerate(d[idx]):
            continue
        try:
            H = dlt(s[idx], d[idx])
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(H)):
            continue
        inl = _errors(H, s, d) < thresh
        if inl.sum() > best.sum():
            best, best_H = inl, H
            k = int(best.sum())                     # chance that a minimal sample (drawn without replacement) is all inliers
            p_good = float(np.prod((k - np.arange(4)) / (len(s) - np.arange(4))))
            if p_good > 1e-12:                      # below that the estimate exceeds any max_iters
                needed = min(max_iters, int(np.ceil(np.log(1 - conf) / np.log1p(-min(p_good, 1 - 1e-12)))) + 1)
    if best_H is None or best.sum() < 4:
        return None, none, it
    for _ in range(3):                      # refit on inliers; keep a refit only if it is not worse
        try:
            H = dlt(s[best], d[best])
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(H)):
            break
        new = _errors(H, s, d) < thresh
        if new.sum() < best.sum():
            break
        same = np.array_equal(new, best)
        best, best_H = new, H
        if same:
            break
    mask = none.copy()
    mask[idx_ok] = best
    return best_H, mask, it
