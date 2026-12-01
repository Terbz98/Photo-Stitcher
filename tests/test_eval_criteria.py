"""Pins the M3 (chains) and M4 (blend) success criteria on subsets of the eval_chain / eval_blend sweeps,
and unit-tests the overlap-misalignment metric. Full sweeps: code/eval_chain.py, code/eval_blend.py."""
import numpy as np
import pytest

import eval_blend
import eval_chain
from metrics import overlap_misalignment
from stitch import load
from synth import make_chain

SIZE = (300, 400)


def translate(dx, dy=0.0):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


# --- overlap_misalignment ---------------------------------------------------------------------

@pytest.fixture(scope='module')
def true_chain():
    base = load(eval_chain.ROOT / 'data' / 'base' / 'sea.jpg', width=0)
    _, Hs = make_chain(base, 3, size=SIZE, overlap=0.4, rot_deg=4, scale=1.05, noise=0.0, seed=2)
    return Hs


def test_misalignment_is_zero_for_the_true_homographies(true_chain):
    assert overlap_misalignment(true_chain, true_chain, SIZE) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('moved', [0, 1, 2])
def test_misalignment_of_a_two_px_shift_of_one_image_is_two_px(true_chain, moved):
    est = [H.copy() for H in true_chain]
    est[moved] = translate(2.0) @ est[moved]
    assert overlap_misalignment(est, true_chain, SIZE) == pytest.approx(2.0, abs=1e-6)
    est[moved] = translate(0.0, -2.0) @ true_chain[moved]
    assert overlap_misalignment(est, true_chain, SIZE) == pytest.approx(2.0, abs=1e-6)


def test_misalignment_is_the_max_over_pairs_of_the_mean(true_chain):
    est = [H.copy() for H in true_chain]
    est[0] = translate(1.0) @ est[0]
    est[2] = translate(3.0) @ est[2]
    assert overlap_misalignment(est, true_chain, SIZE) == pytest.approx(3.0, abs=1e-6)


def test_misalignment_is_zero_for_one_image_or_no_overlap():
    assert overlap_misalignment([np.eye(3)], [np.eye(3)], SIZE) == 0.0
    far = [np.eye(3), translate(5000.0)]
    assert overlap_misalignment([np.eye(3), translate(5003.0)], far, SIZE) == 0.0


# --- M3: chains (subset of eval_chain: seeds 0-2 x 5 cases, n = 3 and 4) -----------------------

@pytest.fixture(scope='module')
def chain_runs():
    base = load(eval_chain.ROOT / 'data' / 'base' / 'sea.jpg', width=0)
    runs = {n: [] for n in (3, 4)}
    for n in runs:
        for _, kw in eval_chain.CASES:
            for seed in range(3):
                runs[n].append(eval_chain.run_one(base, n, kw, seed))
    return runs


@pytest.mark.parametrize('n', [3, 4])
def test_chain_criterion_on_subset(chain_runs, n):
    corner, mis = (np.array(v) for v in zip(*chain_runs[n]))
    print('CHAIN n=%d corner med %.2f max %.2f | misalignment med %.2f max %.2f' %
          (n, np.median(corner), corner.max(), np.median(mis), mis.max()))
    assert mis.max() < 3.0
    assert np.median(mis) < 1.0
    assert np.median(corner) < 5.0


# --- M4: pyramid blend (subset of eval_blend, incl. the worst lab7 200 px cases) ---------------

BLEND_SUBSET = {
    ('lab7', 93, 24, 200, 1.3), ('lab7', 0, 24, 200, 1.3), ('lab7', 93, 0, 60, 1.3), ('lab7', 0, 0, 200, 1.1),
    ('sea', 0, 0, 120, 1.3), ('sea', 116, 100, 200, 1.1), ('lab5', 0, 0, 60, 1.3), ('lab5', 116, 100, 120, 1.1),
}


def test_blend_criterion_on_subset():
    rows = eval_blend.sweep(BLEND_SUBSET)
    assert len(rows) == len(BLEND_SUBSET)
    po = np.array([r['pyr_over_overwrite'] for r in rows])
    pf = np.array([r['pyr_over_feather'] for r in rows])
    print('BLEND pyr/overwrite max %.3f | pyr/feather min %.2f med %.2f max %.2f' %
          (po.max(), pf.min(), np.median(pf), pf.max()))
    assert po.max() <= 0.2
    assert np.median(pf) <= 1.0


# --- cross-model review 2026-11-25 ---

def test_misalignment_counts_a_one_column_overlap():
    est = [np.eye(3), translate(-294.0)]
    true = [np.eye(3), translate(-299.0)]
    assert overlap_misalignment(est, true, (240, 300)) == pytest.approx(5.0, abs=1e-9)


def test_seam_step_does_not_cancel_opposite_steps_in_upper_and_lower_halves():
    from metrics import seam_step
    for h, expect in ((320, 0.4), (300, 0.35)):         # halves on / off a band boundary (bands of 32 rows)
        ref = np.full((h, 300, 3), 0.5)
        pano = ref.copy()
        pano[:h // 2, 150:] = 0.9
        pano[h // 2:, 150:] = 0.1
        assert seam_step(pano, ref, 149, 150) == pytest.approx(expect, abs=0.01)