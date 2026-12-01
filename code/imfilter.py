# my_imfilter: copied from Lab 6 (code/my_imfilter.py) (zero padding, correlation).
import numpy as np


def my_imfilter(image, filter):
    filter = np.asarray(filter, dtype=np.float64)
    if filter.ndim == 1:
        filter = filter[:, np.newaxis]
    kh, kw = filter.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError('filter dimensions must be odd, got %d x %d' % (kh, kw))
    is_gray = (image.ndim == 2)
    img = image[:, :, np.newaxis] if is_gray else image
    H, W, C = img.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw), (0, 0)), mode='constant', constant_values=0)
    output = np.zeros((H, W, C), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            if filter[i, j] != 0:
                output += filter[i, j] * padded[i:i + H, j:j + W, :]
    if is_gray:
        output = output[:, :, 0]
    return output


def filter_reflect(image, kernel):
    """my_imfilter with reflect padding, so borders are not darkened."""
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim == 1:
        kernel = kernel[:, np.newaxis]
    ph, pw = kernel.shape[0] // 2, kernel.shape[1] // 2
    pad = ((ph, ph), (pw, pw)) + ((0, 0),) * (image.ndim - 2)
    out = my_imfilter(np.pad(image, pad, mode='reflect'), kernel)
    return out[ph:out.shape[0] - ph, pw:out.shape[1] - pw]


def gaussian_1d(sigma):
    if not np.isfinite(sigma) or sigma < 0.1:
        raise ValueError('sigma must be a finite number >= 0.1, got %r' % (sigma,))
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    g = np.exp(-x ** 2 / (2.0 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(image, sigma):
    """Separable Gaussian: column pass then row pass."""
    g = gaussian_1d(sigma)
    return filter_reflect(filter_reflect(image, g[:, np.newaxis]), g[np.newaxis, :])


def to_gray(img):
    if img.ndim == 2:
        return img.astype(np.float64)
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
