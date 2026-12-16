"""Panorama stitcher CLI: stitch.py IMG [IMG ...] [--blend feather|overwrite|pyramid|seam] [--out DIR]
[--name NAME] [--width W] [--no-gain | --rgb-gain] [--seed S] [--fov DEG|auto] [--anms] [--orient]
[--model homography|similarity|translation] [--retry] [--best-effort] [--budget MP].

Images are given left to right (at least 2). Two images: the first is the reference and the metrics
keep the H_ab / gain keys (plus `cylinder`: null, or the --fov and focal length used; fov_from: exif with --fov auto). Three or more: neighbouring pairs are matched (estimate_pair), composed
outward from the centre image index n // 2 (the reference) and blended by compose_many.
Outputs in --out, for N >= 3 (the 2-image outputs are unchanged):
  NAME_pano.jpg      the panorama
  NAME_matches.png   ONE figure: one row per neighbouring pair showing its RANSAC inliers, then the panorama
  NAME_metrics.json  strict JSON: blend, inputs, reference, canvas, gains, Hs_to_ref, compose_s,
                     pairs = [{pair, files, matches, inliers, ...}]
Any failure prints one line `FAILED: ...` on stderr, exits 1 and leaves no output files; a failing pair
reads `FAILED: pair (i, j) FILE_A -> FILE_B: reason` (also for 2 images, with nothing on stdout). Usage errors (fewer than 2 images, unknown
option) exit 2 through argparse.
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from blend import blend_feather, blend_overwrite, blend_pyramid, chain_gains
from features import ORIENT_BORDER, describe, match
from harris import detect_corners, max_filter
from homography import MODELS, apply_h, ransac
from imfilter import to_gray
from cylinder import focal_from_fov, photo_fov, to_cylinder
from seam import seam_labels
from warp import border_weight, canvas_for, same_side, warp_to_canvas

BLEND_MODES = ('feather', 'overwrite', 'pyramid', 'seam')
MAX_CYLINDER_FOV = 120.0                # deg; wider keeps < 50% of the rows after the cylinder crop
MIN_INLIERS = 12
MIN_AREA_RATIO, MAX_AREA_RATIO = 0.25, 4.0
RANGE_TOL = 1e-6                        # compose_many inputs must lie in [0, 1] within this
IDENTITY_ATOL = 1e-9                    # find_reference: |H / H[2,2] - I| per entry (px for the translation)
MIN_H22_REL = 1e-12                     # |H[2,2]| below this x max|H| is a degenerate scale
# --best-effort: how a pair that cannot be matched is placed anyway
MIN_ROUGH_INLIERS = 6                   # a RANSAC result this weak (below MIN_INLIERS) is still used if plausible
PHASE_MIN_NCC = 0.75                    # phase correlation shift accepted if the overlap correlates this well
PHASE_MIN_OVERLAP = 0.05                # ... over at least this share of the second image
PHASE_PEAKS = 10                        # correlation peaks checked
TUKEY_ALPHA = 0.1                       # taper: 5% of each image side (a Hann window would hide edge overlaps)


def load(path, width=800):
    """RGB float64 in [0, 1]. Any alpha channel is ignored. width <= 0 disables downscaling."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('no such image file: %s' % path)
    # np.fromfile + imdecode instead of cv2.imread: imread fails on non-ASCII paths on Windows.
    data = np.fromfile(str(path), dtype=np.uint8)
    try:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error:
        bgr = None
    if bgr is None:
        raise ValueError('not a readable image: %s' % path)
    if width and width > 0 and bgr.shape[1] > width:
        s = width / bgr.shape[1]
        bgr = cv2.resize(bgr, (width, max(1, int(round(bgr.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    return bgr[:, :, ::-1].astype(np.float64) / 255.0


def save(path, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.ascontiguousarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)[:, :, ::-1])
    try:
        ok, buf = cv2.imencode(path.suffix, bgr)
    except cv2.error:
        ok = False
    if not ok:
        raise OSError('could not encode image as %r: %s' % (path.suffix, path))
    buf.tofile(str(path))


def plausible_h(H, shape, lo=MIN_AREA_RATIO, hi=MAX_AREA_RATIO):
    """True if H maps the image to a convex, same-orientation quad of comparable area."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    h, w = shape[:2]
    c = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], dtype=np.float64) @ H.T
    if not same_side(c[:, 2]):
        return False
    q = c[:, :2] / c[:, 2:3]
    e = np.roll(q, -1, axis=0) - q
    cross = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    if not np.all(cross > 0):               # convex and not mirrored (image y axis points down)
        return False
    area = 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    return lo <= area / ((w - 1) * (h - 1)) <= hi


def estimate_pair(img_a, img_b, n_corners=500, ratio=0.7, thresh=3.0, seed=0, anms=False, orient=False,
                  model='homography'):
    """Homography H_ab (b -> a) plus everything needed for figures and metrics. anms: spread the corners
    (harris.anms); orient: rotation-invariant descriptors (features.describe); model: the RANSAC model
    (homography.MODELS; 'translation' or 'similarity' for images already on a cylinder)."""
    t = {}
    t0 = time.perf_counter()
    ga, gb = to_gray(img_a), to_gray(img_b)
    kw = {'use_anms': anms}
    if orient:
        kw['border'] = ORIENT_BORDER
    pa, _ = detect_corners(ga, n_corners, **kw)
    pb, _ = detect_corners(gb, n_corners, **kw)
    t['corners_s'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    da, db = describe(ga, pa, orient=orient), describe(gb, pb, orient=orient)
    m = match(da, db, ratio)
    t['match_s'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ma, mb = pa[m[:, 0]], pb[m[:, 1]]
    H, inl, iters = ransac(mb, ma, thresh=thresh, seed=seed, model=model)
    t['ransac_s'] = time.perf_counter() - t0
    info = {'corners_a': len(pa), 'corners_b': len(pb), 'matches': len(m),
            'inliers': int(inl.sum()), 'ransac_iters': iters, 'timing': t}
    if H is not None and inl.sum() >= 4:
        err = np.sqrt(((apply_h(H, mb[inl]) - ma[inl]) ** 2).sum(axis=1))
        info['inlier_rms_px'] = float(np.sqrt((err ** 2).mean()))
    ok = H is not None and inl.sum() >= MIN_INLIERS
    if ok and not plausible_h(H, img_b.shape):
        ok, info['rejected'] = False, 'implausible homography'
    return (H if ok else None), {'pa': ma, 'pb': mb, 'inliers': inl, 'H_raw': H}, info


def tukey(n, alpha=None):
    """Tukey (tapered cosine) window of n samples: flat in the middle, cosine tapers over alpha / 2 of each end."""
    alpha = TUKEY_ALPHA if alpha is None else alpha
    if n < 2 or alpha <= 0:
        return np.ones(n)
    x = np.arange(n) / (n - 1)
    w = np.ones(n)
    e = alpha / 2.0
    lo, hi = x < e, x > 1 - e
    w[lo] = 0.5 * (1 + np.cos(np.pi * (x[lo] / e - 1)))
    w[hi] = 0.5 * (1 + np.cos(np.pi * ((x[hi] - 1) / e + 1)))
    return w


def phase_shift(img_a, img_b, peaks=PHASE_PEAKS, min_overlap=None):
    """Translation of img_b in img_a by phase correlation: the normalised cross-power spectrum
    F_a conj(F_b) / |F_a conj(F_b)| has an inverse FFT that peaks at the shift. The images are mean-removed,
    Tukey-tapered and zero-padded to the sum of their sizes (no wrap-around); the strongest `peaks` local maxima
    are checked and the one whose overlap (at least min_overlap of img_b) has the highest normalised
    cross-correlation wins. Returns (ncc, dx, dy): img_b pixel (x, y) lies at img_a pixel (x + dx, y + dy);
    None if no peak gives enough overlap."""
    min_overlap = PHASE_MIN_OVERLAP if min_overlap is None else min_overlap
    ga, gb = to_gray(img_a), to_gray(img_b)
    h, w = ga.shape[0] + gb.shape[0], ga.shape[1] + gb.shape[1]

    def prep(g):
        out = np.zeros((h, w))
        out[:g.shape[0], :g.shape[1]] = (g - g.mean()) * np.outer(tukey(g.shape[0]), tukey(g.shape[1]))
        return out
    R = np.fft.fft2(prep(ga)) * np.conj(np.fft.fft2(prep(gb)))
    r = np.real(np.fft.ifft2(R / (np.abs(R) + 1e-12)))
    best = None
    for k in np.argsort(-np.where(r == max_filter(r, 3), r, -np.inf).ravel())[:peaks]:
        py, px = np.unravel_index(k, r.shape)
        dx = int(px) if px < w - gb.shape[1] else int(px) - w
        dy = int(py) if py < h - gb.shape[0] else int(py) - h
        x0, x1 = max(0, dx), min(ga.shape[1], gb.shape[1] + dx)
        y0, y1 = max(0, dy), min(ga.shape[0], gb.shape[0] + dy)
        if x1 - x0 < 16 or y1 - y0 < 16 or (x1 - x0) * (y1 - y0) < min_overlap * gb.size:
            continue
        A = ga[y0:y1, x0:x1] - ga[y0:y1, x0:x1].mean()
        B = gb[y0 - dy:y1 - dy, x0 - dx:x1 - dx] - gb[y0 - dy:y1 - dy, x0 - dx:x1 - dx].mean()
        ncc = float((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum() + 1e-12))
        if best is None or ncc > best[0]:
            best = (ncc, dx, dy)
    return best


def rough_pair(img_a, img_b, raw):
    """--best-effort placement of a pair that failed: (H_ab, how). raw = [(inliers, H)] of the failed RANSAC
    attempts. In order: phase correlation (overlap NCC >= PHASE_MIN_NCC), the RANSAC result with the most
    inliers (>= MIN_ROUGH_INLIERS, plausible), else img_b side by side to the right of img_a."""
    ps = phase_shift(img_a, img_b)
    if ps is not None and ps[0] >= PHASE_MIN_NCC:
        return np.array([[1.0, 0, ps[1]], [0, 1.0, ps[2]], [0, 0, 1.0]]), 'phase correlation (NCC %.2f)' % ps[0]
    good = [(n, H) for n, H in raw if H is not None and n >= MIN_ROUGH_INLIERS and plausible_h(H, img_b.shape)]
    if good:
        n, H = max(good, key=lambda t: t[0])
        return H, 'weak match (%d inliers)' % n
    return np.array([[1.0, 0, img_a.shape[1]], [0, 1.0, 0], [0, 0, 1.0]]), 'side by side (no match)'


def retry_options(opts):
    """The estimate_pair options to try in turn for one pair under --retry: as given first; then with
    oriented descriptors (handheld roll); then, for a constrained model, the full homography (and with
    oriented descriptors). Plain descriptors keep more matches when the photos are not rotated, so the
    oriented ones are only the fallback."""
    out = [dict(opts)]
    out.append(dict(opts, orient=True))
    if opts.get('model', 'homography') != 'homography':
        out += [dict(opts, model='homography'), dict(opts, model='homography', orient=True)]
    seen, uniq = set(), []
    for o in out:
        key = tuple(sorted(o.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(o)
    return uniq


def estimate_pair_retry(img_a, img_b, seed=0, retry=False, best_effort=False, **opts):
    """estimate_pair with opts; with retry=True a failed pair is tried again with each of retry_options in turn.
    The info of the attempt that succeeded (or of the first attempt, if all fail) gains 'options': the options
    used (and 'attempt', its index). best_effort=True never fails: a pair that no attempt matches is placed by
    rough_pair and its info gains 'approximate' (how it was placed)."""
    tries = retry_options(opts) if retry else [dict(opts)]
    first, raw = None, []
    for k, o in enumerate(tries):
        H, m, info = estimate_pair(img_a, img_b, seed=seed, **o)
        info = dict(info, options=o, attempt=k)
        if H is not None:
            return H, m, info
        raw.append((info['inliers'], m['H_raw']))
        if first is None:
            first = (H, m, info)
    if best_effort:
        H, how = rough_pair(img_a, img_b, raw)
        return H, first[1], dict(first[2], approximate=how)
    return first


def failure_reason(info, names=('first image', 'second image')):
    """Why estimate_pair returned no homography. names = labels of the two images (file names)."""
    if info.get('rejected'):
        return info['rejected']
    few = [(n, info[k]) for n, k in zip(names, ('corners_a', 'corners_b')) if info.get(k, MIN_INLIERS) < MIN_INLIERS]
    if few:                                 # fewer corners than MIN_INLIERS cannot give MIN_INLIERS inliers
        return 'too few corners in ' + ' and '.join('%s (%d found)' % f for f in few)
    return 'only %d inliers (need %d); images may not overlap enough' % (info['inliers'], MIN_INLIERS)


def estimate_chain(imgs, seed=0, **kw):
    """Homographies H_to_ref for images given left to right, reference = imgs[len // 2] (identity).
    Neighbours (i, i+1) are matched pairwise and composed outward from the reference. Raises
    ValueError naming the first failing pair. The result feeds compose_many directly. kw: estimate_pair
    options (anms, orient, model) and retry (estimate_pair_retry)."""
    n = len(imgs)
    if n == 0:
        raise ValueError('need at least one image')
    H_pair = []                             # H_pair[i] maps image i+1 into image i
    for i in range(n - 1):
        H, _, info = estimate_pair_retry(imgs[i], imgs[i + 1], seed=seed, **kw)
        if H is None:
            raise ValueError('pair (%d, %d) failed: %s' % (i, i + 1, failure_reason(info, ('image %d' % i, 'image %d' % (i + 1)))))
        H_pair.append(H)
    try:
        return chain_homographies(H_pair)
    except ChainError as e:
        raise ValueError('pair (%d, %d) failed: chain index %d: %s' % (e.pair + (e.index, e.why))) from None


class ChainError(ValueError):
    """A chained homography is degenerate. .pair = (i, j) is the neighbour pair whose link produced it."""

    def __init__(self, index, pair, why):
        super().__init__('chain index %d (pair (%d, %d)): %s' % ((index,) + tuple(pair) + (why,)))
        self.index, self.pair, self.why = index, tuple(pair), why


def chain_homographies(H_pair):
    """H_to_ref for n = len(H_pair) + 1 images from neighbour homographies (H_pair[i] maps image i+1
    into image i), reference n // 2. Raises ChainError (a ValueError) naming the chain index when a
    link is singular or a chained H is singular or has a non-finite or negligible H[2,2] (it cannot be
    normalised)."""
    n = len(H_pair) + 1
    ref = n // 2
    Hs = [None] * n
    Hs[ref] = np.eye(3)

    def checked(i, pair, H):
        with np.errstate(all='ignore'):
            ok = np.all(np.isfinite(H)) and abs(H[2, 2]) > MIN_H22_REL * np.abs(H).max()
        if not ok:
            raise ChainError(i, pair, 'chained homography has H[2,2] = %g (tiny or not finite)' % H[2, 2])
        sv = np.linalg.svd(H, compute_uv=False)
        if sv[-1] < MIN_H22_REL * sv[0]:    # relative rank test, as warp._check_h
            raise ChainError(i, pair, 'chained homography is singular')
        return H / H[2, 2]

    for i in range(ref + 1, n):
        Hs[i] = checked(i, (i - 1, i), Hs[i - 1] @ H_pair[i - 1])
    for i in range(ref - 1, -1, -1):
        try:
            inv = np.linalg.inv(H_pair[i])
        except np.linalg.LinAlgError:
            raise ChainError(i, (i, i + 1), 'neighbour homography is singular') from None
        Hs[i] = checked(i, (i, i + 1), Hs[i + 1] @ inv)
    return Hs


def find_reference(Hs):
    """Index of the reference: the first homography equal to the identity up to scale. If several are
    identity the first wins. H / H[2,2] must match I within IDENTITY_ATOL per entry (1e-9 px on the
    translation, well above the ~1e-11 rounding of a 12000 px round trip); H[2,2] must be
    non-negligible relative to the entries of H."""
    for i, H in enumerate(Hs):
        if abs(H[2, 2]) > MIN_H22_REL * np.abs(H).max() and np.allclose(H / H[2, 2], np.eye(3), rtol=0,
                                                                         atol=IDENTITY_ATOL):
            return i
    raise ValueError('no reference image: one homography must be the identity')


def check_image(im, i):
    """ValueError naming image i unless im is a non-empty finite float H x W x 3 array in [0, 1]."""
    if not isinstance(im, np.ndarray):
        raise ValueError('image %d must be a numpy array, got %s' % (i, type(im).__name__))
    if im.ndim != 3 or im.shape[2] != 3:
        raise ValueError('image %d must be an H x W x 3 array, got shape %s' % (i, im.shape))
    if im.size == 0:
        raise ValueError('image %d is empty (shape %s)' % (i, im.shape))
    if not np.issubdtype(im.dtype, np.floating):
        raise ValueError('image %d must be a float array in [0, 1], got dtype %s (divide uint8 by 255)'
                         % (i, im.dtype))
    if not np.all(np.isfinite(im)):
        raise ValueError('image %d must be finite (found NaN or inf)' % i)
    if im.min() < -RANGE_TOL or im.max() > 1 + RANGE_TOL:
        raise ValueError('image %d must lie in [0, 1], got range [%g, %g]' % (i, im.min(), im.max()))


def compose_many(imgs, Hs_to_ref, mode='feather', gain=True):
    """One panorama from N images. Hs_to_ref[i] maps image i into the reference frame; the
    reference is the first image whose homography is the identity. Blending follows list order.
    gain: True (one luminance gain per image), 'rgb' (one gain per colour channel: [r, g, b] per image) or False."""
    if mode not in BLEND_MODES:
        raise ValueError('unknown blend mode %r' % (mode,))
    try:
        imgs, Hs_to_ref = list(imgs), list(Hs_to_ref)
    except TypeError:
        raise ValueError('imgs and Hs_to_ref must be sequences') from None
    if len(imgs) == 0:
        raise ValueError('need at least one image')
    if len(imgs) != len(Hs_to_ref):
        raise ValueError('need one homography per image (got %d images, %d homographies)'
                         % (len(imgs), len(Hs_to_ref)))
    for i, im in enumerate(imgs):
        check_image(im, i)
    Hs = [np.asarray(H, dtype=np.float64) for H in Hs_to_ref]
    for i, H in enumerate(Hs):
        if H.shape != (3, 3):
            raise ValueError('homography %d must be 3x3, got shape %s' % (i, H.shape))
        if not np.all(np.isfinite(H)):
            raise ValueError('homography %d must be finite' % i)
    ref = find_reference(Hs)
    Hs[ref] = np.eye(3)
    t0 = time.perf_counter()
    T, size = canvas_for([im.shape[:2] for im in imgs], Hs)
    warped, masks = zip(*[warp_to_canvas(im, T @ H, size) for im, H in zip(imgs, Hs)])
    if gain not in (True, False, 'rgb'):
        raise ValueError('gain must be True, False or %r, got %r' % ('rgb', gain))
    gains = chain_gains(warped, masks, ref, per_channel=gain == 'rgb') if gain else [1.0] * len(imgs)
    warped = [w * np.asarray(g) for w, g in zip(warped, gains)]
    if mode == 'overwrite':
        out = blend_overwrite(warped, masks)
    elif mode == 'seam':                    # Lab 8 DP seam through each overlap, pyramid blend along it
        labels = seam_labels(warped, masks)
        # weight 1 on the whole footprint keeps each image's own pixels on both sides of the seam (one-hot
        # weights would fill them with the winner and turn the blend into a hard cut); 2 on its own label
        # makes the seam labels the pyramid's winners
        out = blend_pyramid(warped, [np.asarray(m, np.float64) * (1.0 + (labels == k))
                                     for k, m in enumerate(masks)])
    else:
        weights = [warp_to_canvas(border_weight(*im.shape[:2]), T @ H, size)[0] * m
                   for im, H, m in zip(imgs, Hs, masks)]
        out = blend_pyramid(warped, weights) if mode == 'pyramid' else blend_feather(warped, weights)
    return np.clip(out, 0, 1), {'gains': gains, 'reference': ref, 'canvas': list(size),
                                'compose_s': time.perf_counter() - t0}


def fit_budget(imgs, Hs, budget_mp):
    """Memory bound for compose_many, which holds every image at full canvas size: if len(imgs) x canvas pixels
    exceeds budget_mp megapixels, scale the images by s = sqrt(budget_mp / that) (cv2.resize, INTER_AREA) and map the
    homographies to the scaled pixels, H_i' = A_ref H_i A_i^-1 with A = pixel-centre scaling, so the reference stays the
    identity. Returns (imgs, Hs, s); s = 1.0 and the inputs unchanged when within the budget or budget_mp is None."""
    if budget_mp is None:
        return imgs, Hs, 1.0
    if not (np.isfinite(budget_mp) and budget_mp > 0):
        raise ValueError('--budget must be a positive number of megapixels, got %r' % (budget_mp,))
    _, (h, w) = canvas_for([im.shape[:2] for im in imgs], Hs)
    load = len(imgs) * h * w / 1e6
    if load <= budget_mp:
        return imgs, Hs, 1.0
    s = float(np.sqrt(budget_mp / load))

    def scaled(im):
        H0, W0 = im.shape[:2]
        W1, H1 = max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))
        sx, sy = W1 / W0, H1 / H0
        A = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])   # pixel centres stay centres
        return np.clip(cv2.resize(im, (W1, H1), interpolation=cv2.INTER_AREA), 0, 1), A
    small, A = zip(*[scaled(im) for im in imgs])
    ref = find_reference(Hs)
    out = []
    for i, H in enumerate(Hs):
        Hn = np.eye(3) if i == ref else A[ref] @ H @ np.linalg.inv(A[i])
        out.append(Hn / Hn[2, 2])
    return list(small), out, s


def compose(img_a, img_b, H_ab, mode='feather', gain=True):
    pano, info = compose_many([img_a, img_b], [np.eye(3), H_ab], mode, gain)
    return pano, {'gain': info['gains'][1], 'canvas': info['canvas'], 'compose_s': info['compose_s']}


def match_figure(path, img_a, img_b, m, pano, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h = max(img_a.shape[0], img_b.shape[0])
    side = np.ones((h, img_a.shape[1] + img_b.shape[1], 3))
    side[:img_a.shape[0], :img_a.shape[1]] = img_a
    side[:img_b.shape[0], img_a.shape[1]:] = img_b
    off = img_a.shape[1]
    fig, ax = plt.subplots(3, 1, figsize=(10, 13), gridspec_kw={'height_ratios': [1, 1, 1.3]})
    for k, (sel, col, name) in enumerate([(~m['inliers'], 'r', 'rejected matches'),
                                          (m['inliers'], 'lime', 'RANSAC inliers')]):
        ax[k].imshow(side)
        for (xa, ya), (xb, yb) in zip(m['pa'][sel], m['pb'][sel]):
            ax[k].plot([xa, xb + off], [ya, yb], '-', color=col, lw=0.6)
        ax[k].set_title('%s: %d' % (name, int(sel.sum())))
        ax[k].axis('off')
    ax[2].imshow(pano)
    ax[2].set_title(title or 'stitched')
    ax[2].axis('off')
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=110)
    plt.close(fig)


def match_figure_chain(path, imgs, pair_matches, pano, title=''):
    """One figure: a row per neighbouring pair with its RANSAC inliers, then the panorama."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = len(pair_matches)
    fig, ax = plt.subplots(k + 1, 1, figsize=(10, 4.2 * k + 4.5),
                           gridspec_kw={'height_ratios': [1] * k + [1.3]})
    for i, m in enumerate(pair_matches):
        a, b = imgs[i], imgs[i + 1]
        h = max(a.shape[0], b.shape[0])
        side = np.ones((h, a.shape[1] + b.shape[1], 3))
        side[:a.shape[0], :a.shape[1]] = a
        side[:b.shape[0], a.shape[1]:] = b
        ax[i].imshow(side)
        sel = m['inliers']
        for (xa, ya), (xb, yb) in zip(m['pa'][sel], m['pb'][sel]):
            ax[i].plot([xa, xb + a.shape[1]], [ya, yb], '-', color='lime', lw=0.6)
        ax[i].set_title('pair (%d, %d): %d RANSAC inliers of %d matches'
                        % (i, i + 1, int(sel.sum()), len(sel)))
        ax[i].axis('off')
    ax[k].imshow(pano)
    ax[k].set_title(title or 'stitched')
    ax[k].axis('off')
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description='Stitch 2 or more overlapping images, given left to right. With 2 images the first '
                    'is the reference; with 3 or more the centre image (index n // 2) is.')
    ap.add_argument('images', nargs='*', metavar='IMG')
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent.parent / 'results'))
    ap.add_argument('--name', default='pair')
    ap.add_argument('--width', type=int, default=800)
    ap.add_argument('--blend', choices=list(BLEND_MODES), default='feather')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--no-gain', action='store_true')
    g.add_argument('--rgb-gain', action='store_true', help='one gain per colour channel (white balance), not one per image')
    ap.add_argument('--anms', action='store_true', help='spread the corners over the image (adaptive non-maximal suppression)')
    ap.add_argument('--orient', action='store_true', help='rotation-invariant descriptors (dominant gradient orientation)')
    ap.add_argument('--retry', action='store_true',
                    help='retry a pair that fails with oriented descriptors, then (for --model similarity or '
                         'translation) with the full homography')
    ap.add_argument('--best-effort', action='store_true',
                    help='never fail on a pair that cannot be matched: place it by phase correlation, a weak match '
                         'or side by side, and list it under "approximate" in the metrics')
    ap.add_argument('--budget', type=float, default=None, metavar='MP',
                    help='memory bound: if (number of images) x (panorama pixels) exceeds MP megapixels, the panorama is '
                         'blended at a smaller scale (matching keeps full detail)')
    ap.add_argument('--model', choices=list(MODELS), default='homography',
                    help='alignment model fitted by RANSAC; translation or similarity suit --fov (images on a cylinder)')
    ap.add_argument('--fov', type=fov_arg, default=None, metavar='DEG|auto',
                    help='horizontal field of view of the camera; projects the images onto a cylinder first '
                         '(for wide panoramas from a camera turned about its vertical axis). auto: from the '
                         '35 mm equivalent focal length in the first photo\'s EXIF')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if len(args.images) < 2:
        ap.error('need at least 2 images, given left to right (got %d)' % len(args.images))
    try:
        run(args)
    except (OSError, ValueError, MemoryError) as e:
        raise SystemExit('FAILED: %s' % ' '.join(str(e).split()))


def gain_mode(args):
    return False if args.no_gain else ('rgb' if args.rgb_gain else True)


def pair_options(args):
    return {'anms': args.anms, 'orient': args.orient, 'model': args.model, 'retry': args.retry,
            'best_effort': args.best_effort}


def fmt_gain(g):
    return '%.2f' % g if np.isscalar(g) else '(%s)' % ' '.join('%.2f' % v for v in g)


def same_file(a, b):
    a, b = Path(a), Path(b)
    if a.resolve() == b.resolve():
        return True
    try:                                    # also catches case-insensitive names and hard links
        return os.path.samefile(a, b)
    except OSError:
        return False


def run(args):
    out = Path(args.out)
    outputs = [out / (args.name + s) for s in ('_pano.jpg', '_matches.png', '_metrics.json')]
    for p in args.images:                   # never delete an input to make room for an output
        if any(same_file(p, f) for f in outputs):
            raise ValueError('input %s is also an output of this run' % p)
    for f in outputs:                       # a failed run must not leave an older result behind
        if f.is_file():
            f.unlink()
    try:
        stitch_and_write(args, out)
    except BaseException:
        for f in outputs:
            if f.is_file():
                f.unlink()
        raise


def stitch_and_write(args, out):
    if len(args.images) == 2:
        stitch_two(args, out)
    else:
        stitch_many(args, out)


def fov_arg(text):
    """--fov value: a number of degrees, or 'auto' (read from the first photo's EXIF by load_all)."""
    if text == 'auto':
        return text
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected degrees or 'auto', got %r" % text) from None


def exif_fov(path, img):
    """Horizontal FOV (deg) of the photo at path from its EXIF; img is the loaded photo (its aspect ratio)."""
    fov = photo_fov(Path(path).read_bytes(), img.shape[1], img.shape[0])
    if fov is None:
        raise ValueError('--fov auto: %s has no 35 mm equivalent focal length in its photo info (EXIF); '
                         'give the field of view as --fov DEG' % Path(path).name)
    return fov


def load_all(args):
    """Load every image; with --fov, project each onto a cylinder of the matching focal length."""
    imgs = [load(p, args.width) for p in args.images]
    if args.fov is None:
        return imgs, None
    fov = exif_fov(args.images[0], imgs[0]) if args.fov == 'auto' else args.fov
    f = focal_from_fov(imgs[0].shape[1], fov)
    if fov > MAX_CYLINDER_FOV:
        raise ValueError('--fov %g is too wide for the cylinder: only cos(%g / 2) = %.0f%% of the image height is '
                         'valid in every column (use the main camera, FOV <= %g)'
                         % (fov, fov, 100 * np.cos(np.deg2rad(fov) / 2), MAX_CYLINDER_FOV))
    if any(im.shape[1] != imgs[0].shape[1] for im in imgs):
        raise ValueError('--fov needs images of one width (one camera); got widths %s'
                         % sorted({im.shape[1] for im in imgs}))
    cyl = {'fov_deg': float(fov), 'focal_px': f}
    if args.fov == 'auto':
        cyl['fov_from'] = 'exif'
    return [to_cylinder(im, f)[0] for im in imgs], cyl


def stitch_two(args, out):
    (a, b), cyl = load_all(args)
    H, m, info = estimate_pair_retry(a, b, seed=args.seed, **pair_options(args))
    if H is None:
        names = [str(p) for p in args.images]
        raise ValueError('pair (0, 1) %s -> %s: %s' % (names[0], names[1], failure_reason(info, names)))
    (ca, cb), (_, cH), scale = fit_budget([a, b], [np.eye(3), H], args.budget)
    pano, cinfo = compose(ca, cb, cH, args.blend, gain_mode(args))
    info.update(cinfo)
    info['compose_scale'] = scale
    info['cylinder'] = cyl
    info['approximate'] = [{'pair': [0, 1], 'how': info.pop('approximate')}] if 'approximate' in info else []
    info['H_ab'] = H.tolist()
    save(out / (args.name + '_pano.jpg'), pano)
    match_figure(out / (args.name + '_matches.png'), a, b, m, pano,
                 '%s blend, gain %s' % (args.blend, fmt_gain(info['gain'])))
    (out / (args.name + '_metrics.json')).write_text(json.dumps(info, indent=1, allow_nan=False))
    print(json.dumps({k: v for k, v in info.items() if k != 'H_ab'}, indent=1))


def stitch_many(args, out):
    names = [str(p) for p in args.images]
    imgs, cyl = load_all(args)
    H_pair, matches, pair_info = [], [], []
    for i in range(len(imgs) - 1):
        H, m, info = estimate_pair_retry(imgs[i], imgs[i + 1], seed=args.seed, **pair_options(args))
        if H is None:
            raise ValueError('pair (%d, %d) %s -> %s: %s' % (i, i + 1, names[i], names[i + 1],
                                                              failure_reason(info, names[i:i + 2])))
        H_pair.append(H)
        matches.append(m)
        pair_info.append(dict(info, pair=[i, i + 1], files=[names[i], names[i + 1]]))
    try:
        Hs = chain_homographies(H_pair)
    except ChainError as e:
        i, j = e.pair
        raise ValueError('pair (%d, %d) %s -> %s: chain index %d: %s' % (i, j, names[i], names[j], e.index, e.why)) from None
    cimgs, cHs, scale = fit_budget(imgs, Hs, args.budget)
    pano, cinfo = compose_many(cimgs, cHs, args.blend, gain_mode(args))
    info = {'blend': args.blend, 'cylinder': cyl, 'compose_scale': scale, 'inputs': names, 'reference': cinfo['reference'],
            'canvas': cinfo['canvas'], 'gains': cinfo['gains'], 'compose_s': cinfo['compose_s'],
            'Hs_to_ref': [H.tolist() for H in Hs], 'pairs': pair_info,
            'approximate': [{'pair': p['pair'], 'how': p['approximate']} for p in pair_info if 'approximate' in p]}
    save(out / (args.name + '_pano.jpg'), pano)
    match_figure_chain(out / (args.name + '_matches.png'), imgs, matches, pano,
                       '%s blend, reference image %d, gains %s'
                       % (args.blend, info['reference'], ', '.join(fmt_gain(g) for g in info['gains'])))
    (out / (args.name + '_metrics.json')).write_text(json.dumps(info, indent=1, allow_nan=False))
    print(json.dumps({k: v for k, v in info.items() if k not in ('Hs_to_ref', 'pairs')}, indent=1))


if __name__ == '__main__':
    main()
