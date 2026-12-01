"""Synthetic overlapping pairs cut from one base image with a known homography."""
import numpy as np
from homography import dlt
from warp import bilinear, warp_to_canvas


def make_pair(base, size=(360, 480), overlap=0.45, jitter=0.0, rot_deg=0.0, scale=1.0,
              gain=1.0, noise=0.01, seed=0):
    """Returns img_a, img_b, H_true (b -> a). Image a is an axis-aligned crop; image b is a
    crop seen through a homography built from rotation, scale and random corner jitter."""
    rng = np.random.default_rng(seed)
    h, w = size
    H0, W0 = base.shape[:2]
    shift = int(round(w * (1 - overlap)))
    ax = (W0 - (w + shift)) // 2
    ay = (H0 - h) // 2
    if ax < 0 or ay < 0:
        raise ValueError('base image too small for the requested pair')
    bx, by = ax + shift, ay
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    c = corners.mean(axis=0)
    th = np.deg2rad(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    quad = (corners - c) @ R.T * scale + c + [bx, by]
    quad += rng.uniform(-jitter, jitter, quad.shape)
    M_b = dlt(corners, quad)                               # b pixel -> base pixel
    M_a = np.array([[1, 0, ax], [0, 1, ay], [0, 0, 1.0]])  # a pixel -> base pixel
    img_a = base[ay:ay + h, ax:ax + w].copy()
    img_b, valid = warp_to_canvas(base, np.linalg.inv(M_b), (h, w))
    if not valid.all():
        raise ValueError('image b leaves the base image; reduce rotation/scale/jitter')
    img_a = np.clip(img_a + rng.normal(0, noise, img_a.shape), 0, 1)
    img_b = np.clip(img_b * gain + rng.normal(0, noise, img_b.shape), 0, 1)
    H_true = np.linalg.inv(M_a) @ M_b
    return img_a, img_b, H_true / H_true[2, 2]


def make_chain(base, n, size=(300, 400), overlap=0.35, jitter=0.0, rot_deg=0.0, scale=1.0,
               gain=1.0, noise=0.01, seed=0):
    """n >= 2 views cut left to right from one base image. Returns imgs, Hs_true where Hs_true[i]
    maps view i into the centre view (index n // 2, an axis-aligned crop, identity). Neighbours
    differ by rot_deg, scale and gain: view i uses rot_deg*(i-c) degrees, scale**(i-c), gain**(i-c)."""
    if n < 2:
        raise ValueError('a chain needs at least 2 views')
    rng = np.random.default_rng(seed)
    h, w = size
    H0, W0 = base.shape[:2]
    step = int(round(w * (1 - overlap)))
    ax = (W0 - (w + step * (n - 1))) // 2
    ay = (H0 - h) // 2
    if ax < 0 or ay < 0:
        raise ValueError('base image too small for the requested chain')
    c = n // 2
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    mid = corners.mean(axis=0)
    Ms, imgs = [], []
    for i in range(n):
        th = np.deg2rad(rot_deg * (i - c))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        quad = (corners - mid) @ R.T * scale ** (i - c) + mid + [ax + step * i, ay]
        quad += rng.uniform(-jitter, jitter, quad.shape)
        M = dlt(corners, quad)                              # view pixel -> base pixel
        img, valid = warp_to_canvas(base, np.linalg.inv(M), (h, w))
        if not valid.all():
            raise ValueError('view %d leaves the base image; reduce rotation/scale/jitter or n' % i)
        imgs.append(np.clip(img * gain ** (i - c) + rng.normal(0, noise, img.shape), 0, 1))
        Ms.append(M)
    Mc_inv = np.linalg.inv(Ms[c])
    Hs = [Mc_inv @ M for M in Ms]
    return imgs, [H / H[2, 2] for H in Hs]


def make_rotation_views(base, f, n, yaw_step_deg, size=(300, 400), noise=0.01, seed=0):
    """n pinhole views (focal length f px, principal point at the centre) from a camera turning about
    its vertical axis by yaw_step_deg between neighbours, centre view n // 2 at yaw 0. The scene is
    `base` wrapped on a cylinder of radius f around the camera (base pixel = cylinder arc length, height).
    Returns imgs, x0s, y0: on the cylinder (cylinder.to_cylinder with the same f) view k is the base
    translated so that its centre lies at base (x0s[k], y0)."""
    if n < 1:
        raise ValueError('need at least 1 view')
    rng = np.random.default_rng(seed)
    h, w = size
    H0, W0 = base.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    yaws = np.deg2rad(yaw_step_deg) * (np.arange(n) - n // 2)
    half = np.arctan(cx / f)
    X0 = (W0 - 1) / 2.0 - f * (yaws.min() + yaws.max()) / 2.0     # the span of views is centred on the base
    y0 = (H0 - 1) / 2.0
    if X0 + f * (yaws.min() - half) < 0 or X0 + f * (yaws.max() + half) > W0 - 1 or cy > y0:
        raise ValueError('base image too small for the requested views')
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64) - cx, np.arange(h, dtype=np.float64) - cy)
    imgs = []
    for yaw in yaws:
        bx = X0 + f * (yaw + np.arctan(us / f))
        by = y0 + f * vs / np.sqrt(us ** 2 + f ** 2)
        img, valid = bilinear(base, bx, by)
        if not valid.all():
            raise ValueError('view leaves the base image')
        imgs.append(np.clip(img + rng.normal(0, noise, img.shape), 0, 1))
    return imgs, list(X0 + f * yaws), y0
