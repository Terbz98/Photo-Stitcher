import numpy as np
import pytest

from seam import findOptSeam, seam_labels
from stitch import compose_many


def canvas_pair(textured, a_end=170, b_start=90, obj=None):
    """Two canvas images of one scene, img0 on columns [0, a_end), img1 on [b_start, W).
    obj = (r0, r1, c0, c1): a bright block present only in img1 (a moving object)."""
    h, w = textured.shape[:2]
    m0 = np.zeros((h, w), bool)
    m1 = np.zeros((h, w), bool)
    m0[:, :a_end] = True
    m1[:, b_start:] = True
    i0 = textured * m0[..., None]
    i1 = textured.copy()
    if obj is not None:
        r0, r1, c0, c1 = obj
        i1[r0:r1, c0:c1] = 1.0
    i1 = i1 * m1[..., None]
    return [i0, i1], [m0, m1]


# --- findOptSeam (copied from Lab 8) -----------------------------------------------------------

def test_find_opt_seam_follows_a_zero_energy_column():
    e = np.ones((30, 12))
    e[:, 7] = 0.0
    idx, energy = findOptSeam(e, 0)
    assert list(idx) == [7] * 30 and energy == 0.0


def test_find_opt_seam_horizontal_returns_one_row_per_column():
    e = np.ones((10, 25))
    e[3, :] = 0.0
    idx, energy = findOptSeam(e, 1)
    assert len(idx) == 25 and set(idx) == {3} and energy == 0.0


def test_find_opt_seam_moves_at_most_one_column_per_row(rng):
    idx, _ = findOptSeam(rng.random((60, 40)), 0)
    assert np.abs(np.diff(idx.astype(int))).max() <= 1
    assert idx.min() >= 0 and idx.max() <= 39


# --- seam_labels contract ----------------------------------------------------------------------

def test_labels_cover_exactly_the_union_and_each_pixel_is_covered_by_its_label(textured):
    imgs, masks = canvas_pair(textured, a_end=120, b_start=150)   # gap 120..149 covered by nobody
    labels = seam_labels(imgs, masks)
    union = masks[0] | masks[1]
    assert np.all(labels[~union] == -1)
    assert np.all(labels[union] >= 0)
    for k, m in enumerate(masks):
        assert np.all(m[labels == k])


def test_pixels_covered_by_one_image_keep_that_image(textured):
    imgs, masks = canvas_pair(textured)
    labels = seam_labels(imgs, masks)
    assert np.all(labels[masks[0] & ~masks[1]] == 0)
    assert np.all(labels[masks[1] & ~masks[0]] == 1)


def test_vertical_seam_switches_once_per_row_and_moves_at_most_one_column(textured):
    imgs, masks = canvas_pair(textured)
    labels = seam_labels(imgs, masks)
    switch = []
    for row in labels:
        d = np.flatnonzero(np.diff(row) != 0)
        assert len(d) == 1 and row[d[0]] == 0 and row[d[0] + 1] == 1   # left image stays on the left
        switch.append(d[0])
    assert np.abs(np.diff(switch)).max() <= 1


def test_seam_cuts_around_a_moving_object_instead_of_through_it(textured):
    obj = (60, 110, 115, 140)                       # inside the overlap 40..219, room for the 16 px clearance
    imgs, masks = canvas_pair(textured, a_end=220, b_start=40, obj=obj)
    labels = seam_labels(imgs, masks)
    r0, r1, c0, c1 = obj
    block = labels[r0:r1, c0:c1]
    assert np.all(block == block.flat[0])           # the object is wholly in or wholly out


def striped_pair(textured, a_end=170, b_start=90, only_b=(90, 110), only_a=(150, 170)):
    """Like canvas_pair, but with a full-height stripe seen only by img1 and another seen only by img0,
    so the images agree only in the corridor between the stripes."""
    imgs, masks = canvas_pair(textured, a_end, b_start)
    imgs[1][:, only_b[0]:only_b[1]] = 1.0
    imgs[0][:, only_a[0]:only_a[1]] = 0.0
    return imgs, masks


def boundary_disagreement(labels, imgs, axis=1):
    """Max |img_a - img_b| over pixel pairs straddling a label change along `axis` (both pixels)."""
    worst = 0.0
    L = labels if axis == 1 else labels.T
    ims = imgs if axis == 1 else [np.transpose(im, (1, 0, 2)) for im in imgs]
    r, c = np.nonzero((L[:, :-1] != L[:, 1:]) & (L[:, :-1] >= 0) & (L[:, 1:] >= 0))
    for rr, cc in zip(r, c):
        a, b = L[rr, cc], L[rr, cc + 1]
        for x in (cc, cc + 1):
            worst = max(worst, np.abs(ims[a][rr, x] - ims[b][rr, x]).max())
    return worst


def test_seam_runs_where_the_images_agree(textured):
    imgs, masks = striped_pair(textured)
    labels = seam_labels(imgs, masks)
    assert boundary_disagreement(labels, imgs) < 1e-9
    assert np.all(labels[:, 90:110] == 0) and np.all(labels[:, 150:170] == 1)   # stripes cut away


def test_stacked_images_use_a_horizontal_seam(textured):
    imgs, masks = canvas_pair(textured)
    imgs = [np.transpose(im, (1, 0, 2)).copy() for im in imgs]   # 260 x 200: overlap is a band of rows
    masks = [m.T.copy() for m in masks]
    labels = seam_labels(imgs, masks)
    for col in labels.T:
        d = np.flatnonzero(np.diff(col) != 0)
        assert len(d) == 1 and col[d[0]] == 0 and col[d[0] + 1] == 1   # top image stays on top


def test_stacked_images_cut_where_they_agree(textured):
    imgs, masks = striped_pair(textured)
    imgs = [np.transpose(im, (1, 0, 2)).copy() for im in imgs]
    masks = [m.T.copy() for m in masks]
    labels = seam_labels(imgs, masks)
    assert boundary_disagreement(labels, imgs, axis=0) < 1e-9


def test_right_to_left_order_puts_the_later_image_on_the_left(textured):
    imgs, masks = canvas_pair(textured)
    labels = seam_labels(imgs[::-1], masks[::-1])   # image 0 is now the right one
    for row in labels:
        d = np.flatnonzero(np.diff(row) != 0)
        assert len(d) == 1 and row[d[0]] == 1 and row[d[0] + 1] == 0


def test_three_images_each_get_a_region_and_no_overlap_pixel_is_lost(textured):
    h, w = textured.shape[:2]
    spans = [(0, 110), (70, 190), (150, w)]
    masks = []
    for a, b in spans:
        m = np.zeros((h, w), bool)
        m[:, a:b] = True
        masks.append(m)
    imgs = [textured * m[..., None] for m in masks]
    imgs[1][:, 150:160] = 1.0                       # images 1 and 2 agree only on columns 160..189
    imgs[2][:, 180:190] = 0.0                       # in their overlap 150..189
    labels = seam_labels(imgs, masks)
    assert boundary_disagreement(labels, imgs) < 1e-9
    assert np.all(labels >= 0)
    assert all(np.any(labels == k) for k in range(3))
    for k, m in enumerate(masks):
        assert np.all(m[labels == k])


def test_no_overlap_gives_each_image_its_own_pixels(textured):
    imgs, masks = canvas_pair(textured, a_end=100, b_start=100)
    labels = seam_labels(imgs, masks)
    assert np.all(labels[:, :100] == 0) and np.all(labels[:, 100:] == 1)


def test_inputs_are_not_modified(textured):
    imgs, masks = canvas_pair(textured, obj=(60, 110, 115, 140))
    before = [im.copy() for im in imgs], [m.copy() for m in masks]
    seam_labels(imgs, masks)
    assert all(np.array_equal(a, b) for a, b in zip(imgs, before[0]))
    assert all(np.array_equal(a, b) for a, b in zip(masks, before[1]))


@pytest.mark.parametrize('bad', [
    lambda i, m: ([], []),
    lambda i, m: (i, m[:1]),
    lambda i, m: (i, [m[0], m[1][:10]]),
    lambda i, m: ([i[0], i[1][:10]], m),
    lambda i, m: ([im[..., :1] for im in i], m),
    lambda i, m: ([i[0], np.where(m[1][..., None], np.nan, i[1])], m),
])
def test_invalid_inputs_raise_value_error(textured, bad):
    imgs, masks = canvas_pair(textured)
    with pytest.raises(ValueError):
        seam_labels(*bad(imgs, masks))


# --- compose_many(mode='seam') -----------------------------------------------------------------

def shift(dx):
    return np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1.0]])


def test_compose_seam_on_identical_views_reproduces_the_scene(textured):
    a, b = textured[:, :170], textured[:, 90:]
    pano, info = compose_many([a, b], [np.eye(3), shift(90)], 'seam', gain=False)
    assert pano.shape == textured.shape
    assert np.abs(pano - textured).max() < 1e-6


def test_compose_seam_does_not_ghost_a_moving_object_while_feather_does(textured):
    scene = textured * 0.6
    a = scene[:, :210].copy()
    b = scene[:, 50:].copy()
    b[60:110, 70:90] = 1.0                          # object at canvas columns 120..139, only in b; overlap 50..209
    Hs = [np.eye(3), shift(50)]
    obj = (slice(60, 110), slice(120, 140))
    seam, _ = compose_many([a, b], Hs, 'seam', gain=False)
    feather, _ = compose_many([a, b], Hs, 'feather', gain=False)

    def ghost(p):                                   # pixels matching neither the object nor the background
        q = p[obj]
        return np.mean((np.abs(q - 1.0).max(axis=2) > 0.05) & (np.abs(q - scene[obj]).max(axis=2) > 0.05))
    assert ghost(feather) > 0.5
    assert ghost(seam) < 0.05


def test_seam_stays_inside_a_slanted_overlap(textured):
    """img1's left edge is slanted, so the overlap's bounding box holds pixels outside the overlap. With
    identical content every path inside costs 0, so only the outside cost keeps the seam in the overlap."""
    h, w = textured.shape[:2]
    start = 60 + np.arange(h) // 4                  # img1 left edge per row: 60..109
    cols = np.arange(w)[None, :]
    m0 = np.broadcast_to(cols < 170, (h, w)).copy()
    m1 = cols >= start[:, None]
    labels = seam_labels([textured * m0[..., None], textured * m1[..., None]], [m0, m1])
    both = m0 & m1
    r, c = np.nonzero(labels[:, :-1] != labels[:, 1:])
    assert len(r) == h
    assert np.all(both[r, c]) and np.all(both[r, c + 1])


# --- review 2026-11-25: seam mode must blend along the seam, not cut hard ----------------------

def test_compose_seam_smooths_a_brightness_step_along_the_seam():
    h, w = 120, 300
    x = np.linspace(0.2, 0.6, w)
    scene = np.repeat(np.repeat(x[None, :, None], h, 0), 3, 2)
    a, b = scene[:, :200].copy(), scene[:, 100:].copy() * 1.3
    Hs = [np.eye(3), shift(100)]
    seam, _ = compose_many([a, b], Hs, 'seam', gain=False)
    A = np.zeros_like(scene)
    B = np.zeros_like(scene)
    A[:, :200], B[:, 100:] = a, b
    masks = [A.any(axis=2), B.any(axis=2)]
    labels = seam_labels([A, B], masks)
    hard = np.where((labels == 0)[..., None], A, B)
    step = lambda p: np.abs(np.diff(p[..., 0], axis=1)).max()
    assert step(hard) > 0.05                          # the hard cut leaves a jump of about 0.3 x 0.4
    assert step(seam) < 0.25 * step(hard)
    assert np.abs(seam[:, :95] - A[:, :95]).max() < 1e-3 and np.abs(seam[:, 205:] - B[:, 205:]).max() < 1e-3


def test_find_opt_seam_is_optimal_on_small_random_energies(rng):
    import itertools
    for _ in range(40):
        e = rng.random((5, 4))
        best = min(sum(e[r, c] for r, c in enumerate(p)) for p in itertools.product(range(4), repeat=5)
                   if all(abs(p[i + 1] - p[i]) <= 1 for i in range(4)))
        idx, energy = findOptSeam(e, 0)
        assert energy == pytest.approx(best)
        assert sum(e[r, c] for r, c in enumerate(idx)) == pytest.approx(best)


def test_three_way_overlap_keeps_the_contract(textured):
    h, w = textured.shape[:2]
    spans = [(0, 150), (60, 200), (110, w)]           # image 2 overlaps both earlier images
    masks = []
    for a, b in spans:
        m = np.zeros((h, w), bool)
        m[:, a:b] = True
        masks.append(m)
    labels = seam_labels([textured * m[..., None] for m in masks], masks)
    assert np.all(labels >= 0) and all(np.all(m[labels == k]) for k, m in enumerate(masks))


def test_equal_paths_put_the_seam_in_the_middle_of_the_overlap(textured):
    imgs, masks = canvas_pair(textured)             # identical content, overlap 90..169
    labels = seam_labels(imgs, masks)
    switch = np.array([np.flatnonzero(np.diff(row) != 0)[0] for row in labels])
    assert np.all(np.abs(switch - 129.5) <= 1.0)


# --- cross-model review 2026-11-25 ---

def test_seam_does_not_split_a_chroma_only_difference():
    h, w, shift = 240, 300, 100
    red = np.zeros((h, w, 3))
    red[...] = (1.0, 0.0, 0.0)
    second = red.copy()
    second[40:200, 70:130] = (0.0, 0.299 / 0.587, 0.0)     # same grey as red
    m0 = np.zeros((h, w + shift), bool)
    m1 = np.zeros_like(m0)
    m0[:, :w] = True
    m1[:, shift:] = True
    i0 = np.zeros((h, w + shift, 3))
    i1 = np.zeros_like(i0)
    i0[:, :w] = red
    i1[:, shift:] = second
    labels = seam_labels([i0, i1], [m0, m1])
    rect = labels[40:200, shift + 70:shift + 130]
    assert len(np.unique(rect)) == 1
