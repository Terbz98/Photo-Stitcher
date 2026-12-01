import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'code'))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def textured():
    """Deterministic 200x260 RGB image with blobs and edges at many orientations."""
    r = np.random.default_rng(1)
    h, w = 200, 260
    img = np.zeros((h, w))
    for _ in range(60):
        y0, x0 = r.integers(0, h - 20), r.integers(0, w - 20)
        img[y0:y0 + r.integers(6, 30), x0:x0 + r.integers(6, 30)] += r.uniform(0.2, 1.0)
    img = np.clip(img / img.max() * 0.9 + r.normal(0, 0.01, (h, w)), 0, 1)   # noise breaks response ties
    return np.stack([img, img ** 0.8, img ** 1.2], axis=2)
