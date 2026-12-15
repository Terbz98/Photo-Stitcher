import numpy as np
from imfilter import filter_reflect, to_gray

MIN_OVERLAP_PX = 100


def gain_for(ref, ref_mask, img, img_mask, lo=0.5, hi=2.0, per_channel=False):
    """Scalar gain that matches img to ref by mean luminance in the overlap; 1.0 if undefined.
    per_channel=True: a list of one gain per colour channel instead, each from that channel's overlap mean
    (also corrects white-balance shifts between photos, which a luminance gain cannot)."""
    ov = np.asarray(ref_mask, dtype=bool) & np.asarray(img_mask, dtype=bool)
    if per_channel:
        return [gain_for(ref[..., c], ref_mask, img[..., c], img_mask, lo, hi) for c in range(img.shape[2])]
    if ov.sum() < MIN_OVERLAP_PX:
        return 1.0
    mr, mi = np.nanmean(to_gray(ref)[ov]), np.nanmean(to_gray(img)[ov])
    if not (np.isfinite(mr) and np.isfinite(mi)) or (mr < 1e-6 and mi < 1e-6):
        return 1.0
    if mi < 1e-6:
        return float(hi)
    return float(np.clip(mr / mi, lo, hi))


def _check_stack(imgs, maps, what):
    """Shared input check of blend_overwrite / blend_feather (same contract style as blend_pyramid):
    equal-length lists of H x W x C finite float images and H x W per-pixel maps. Errors name the index."""
    try:
        imgs, maps = list(imgs), list(maps)
    except TypeError:
        raise ValueError('images and %ss must be sequences of arrays' % what) from None
    if len(imgs) == 0:
        raise ValueError('need at least one image')
    if len(maps) != len(imgs):
        raise ValueError('need one %s per image (got %d images, %d %ss)' % (what, len(imgs), len(maps), what))
    for i, im in enumerate(imgs):
        if not isinstance(im, np.ndarray):
            raise ValueError('image %d must be a numpy array, got %s' % (i, type(im).__name__))
        if im.ndim != 3:
            raise ValueError('image %d must be an H x W x C array, got shape %s' % (i, im.shape))
        if im.size == 0:
            raise ValueError('image %d is empty (shape %s)' % (i, im.shape))
        if im.shape != imgs[0].shape:
            raise ValueError('image %d has shape %s, expected %s like image 0' % (i, im.shape, imgs[0].shape))
        if not (np.issubdtype(im.dtype, np.number) or im.dtype == bool) or np.iscomplexobj(im):
            raise ValueError('image %d must be a real numeric array, got dtype %s' % (i, im.dtype))
        if not np.all(np.isfinite(im)):
            raise ValueError('image %d must be finite (found NaN or inf)' % i)
    for i, m in enumerate(maps):
        if not isinstance(m, np.ndarray) or m.shape != imgs[0].shape[:2]:
            raise ValueError('%s %d must be an array of shape %s, got %s'
                             % (what, i, imgs[0].shape[:2], getattr(m, 'shape', type(m).__name__)))
        if m.dtype != bool and (not np.issubdtype(m.dtype, np.number) or not np.all(np.isfinite(m))):
            raise ValueError('%s %d must be finite' % (what, i))
    return imgs, maps


def blend_overwrite(imgs, masks):
    imgs, masks = _check_stack(imgs, masks, 'mask')
    out = np.zeros(imgs[0].shape, dtype=np.float64)
    for im, m in zip(imgs, masks):
        m = np.asarray(m, dtype=bool)
        out[m] = im[m]
    return out


def blend_feather(imgs, weights):
    imgs, weights = _check_stack(imgs, weights, 'weight')
    for i, w in enumerate(weights):
        if np.any(w < 0):
            raise ValueError('weight %d has negative values' % i)
    num = np.zeros(imgs[0].shape, dtype=np.float64)
    den = np.zeros(imgs[0].shape[:2])
    for im, w in zip(imgs, weights):
        num += im * w[..., None]
        den += w
    covered = den > 0
    return np.where(covered[..., None], num / np.where(covered, den, 1.0)[..., None], 0.0)


def chain_gains(warped, masks, ref, **kw):
    """One gain per image, chained outward from ref. Each step adds the placed image with the
    largest overlap with the composite so far and matches it to that composite (gain_for)."""
    masks = [np.asarray(m, dtype=bool) for m in masks]
    gains = [[1.0] * warped[ref].shape[2] if kw.get('per_channel') else 1.0] * len(warped)
    comp = warped[ref].copy()
    cmask = masks[ref].copy()
    todo = [i for i in range(len(warped)) if i != ref]
    while todo:
        k = max(todo, key=lambda i: (int((masks[i] & cmask).sum()), -i))
        todo.remove(k)
        gains[k] = gain_for(comp, cmask, warped[k], masks[k], **kw)
        comp[masks[k]] = (warped[k] * np.asarray(gains[k]))[masks[k]]
        cmask |= masks[k]
    return gains


KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
MIN_COARSE_PX = 8
MAX_LEVELS = 6


def _blur(x):
    return filter_reflect(filter_reflect(x, KERNEL[:, None]), KERNEL[None, :])


def _reduce(x):
    return _blur(x)[::2, ::2]


def _expand(x, shape):
    """Zero-insert upsample to `shape` (ceil(shape/2) == x.shape), then smooth; gain 4 keeps the mean."""
    up = np.zeros((shape[0], shape[1]) + x.shape[2:])
    up[::2, ::2] = x
    return 4.0 * _blur(up)


def default_levels(h, w):
    """Levels = 1 + floor(log2(short_side / 8)), clamped to [1, 6]: the coarsest level keeps at
    least ~8 px on the short side; 6 is the cap."""
    short = min(h, w)
    if short < 2 * MIN_COARSE_PX:
        return 1
    return int(min(MAX_LEVELS, 1 + np.floor(np.log2(short / MIN_COARSE_PX))))


def _pad_reflect(x, ph, pw):
    return np.pad(x, ((0, ph), (0, pw)) + ((0, 0),) * (x.ndim - 2), mode='reflect')


def _gauss_pyr(x, levels):
    pyr = [x]
    for _ in range(levels - 1):
        pyr.append(_reduce(pyr[-1]))
    return pyr


def blend_pyramid(imgs, weights, levels=None):
    """Laplacian pyramid blend (Burt-Adelson) of canvas images. imgs: HxWxC arrays, weights: HxW
    arrays >= 0 (0 outside the footprint). Each pixel's winner is the image with the largest weight
    (ties: lowest list index); a pyramid of the binary winner masks blends the Laplacian pyramids
    band by band, so low frequencies mix over wide zones and edges over narrow ones.
    Each image is first filled outside its own footprint (weight 0) with the winning image's pixels
    (0 outside every footprint), so black never enters the seam. Outside the union the fill is the
    same for every image, so it cannot change the result; a push-pull extrapolation would be inert.
    levels=None uses default_levels; explicit levels are clamped to the default's limits (<= 6, coarsest level >= 8 px).
    The result is clipped per channel to the range of the covered input pixels. Pixels with weight 0
    in every image are exactly 0. Inputs are not modified."""
    if len(imgs) == 0:
        raise ValueError('need at least one image')
    if len(weights) != len(imgs):
        raise ValueError('need one weight map per image (got %d images, %d weights)'
                         % (len(imgs), len(weights)))
    imgs = [np.array(im, dtype=np.float64) for im in imgs]
    weights = [np.array(w, dtype=np.float64) for w in weights]
    if any(im.ndim != 3 for im in imgs):
        raise ValueError('images must be H x W x C arrays')
    if any(im.shape != imgs[0].shape for im in imgs):
        raise ValueError('all images must have the same shape')
    for i, wt in enumerate(weights):
        if wt.shape != imgs[0].shape[:2]:
            raise ValueError('weight %d must have shape %s, got %s' % (i, imgs[0].shape[:2], wt.shape))
        if not np.all(np.isfinite(wt)):
            raise ValueError('weight %d must be finite' % i)
        if np.any(wt < 0):
            raise ValueError('weight %d has negative values' % i)
    if any(not np.all(np.isfinite(im)) for im in imgs):
        raise ValueError('images must be finite')
    if levels is not None and (isinstance(levels, bool) or not isinstance(levels, (int, np.integer))
                               or levels < 1):
        raise ValueError('levels must be an int >= 1 or None, got %r' % (levels,))
    h, w = weights[0].shape
    if min(h, w) < 1:
        raise ValueError('images must not be empty')
    max_levels = int(np.floor(np.log2(min(h, w)))) + 1
    levels = default_levels(h, w) if levels is None else int(min(levels, max_levels, default_levels(h, w)))

    wts = np.stack(weights)
    covered = wts.max(axis=0) > 0
    if not covered.any():
        return np.zeros(imgs[0].shape)
    winner = np.argmax(wts, axis=0)                       # first maximum: ties go to the lowest index
    onehot = (winner[None] == np.arange(len(imgs))[:, None, None]) & covered[None]
    union = np.take_along_axis(np.stack(imgs), winner[None, ..., None], axis=0)[0]
    union = union * covered[..., None]
    seen = np.stack(imgs)[wts > 0]                        # every covered input pixel, (n, C)
    lo, hi = seen.min(axis=0), seen.max(axis=0)

    block = 2 ** (levels - 1)
    ph, pw = -h % block, -w % block
    num = den = None
    for im, wt, m in zip(imgs, weights, onehot):
        filled = np.where((wt > 0)[..., None], im, union)
        gi = _gauss_pyr(_pad_reflect(filled, ph, pw), levels)
        gm = _gauss_pyr(_pad_reflect(m.astype(np.float64), ph, pw), levels)
        lap = [g - _expand(gn, g.shape) for g, gn in zip(gi[:-1], gi[1:])] + [gi[-1]]
        if num is None:
            num = [np.zeros_like(x) for x in lap]
            den = [np.zeros(x.shape[:2]) for x in lap]
        for k in range(levels):
            num[k] += gm[k][..., None] * lap[k]
            den[k] += gm[k]
    fused = [n / np.where(d > 1e-12, d, 1.0)[..., None] for n, d in zip(num, den)]
    out = fused[-1]
    for k in range(levels - 2, -1, -1):
        out = fused[k] + _expand(out, fused[k].shape)
    out = np.clip(out[:h, :w], lo, hi)
    return np.where(covered[..., None], out, 0.0)
