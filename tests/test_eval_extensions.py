"""Pins the Task 7-8 criteria on the quick subset of eval_extensions.py (one sea crop, two cylinder cases)."""
import json

import pytest

import eval_extensions as ev


@pytest.fixture(scope='module')
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp('ext')
    ev.main(['--quick', '--out', str(out)])
    return json.loads((out / 'ext_metrics.json').read_text()), out


def test_writes_strict_json_and_both_figures(result):
    r, out = result
    assert (out / 'ext_ghost.png').is_file() and (out / 'ext_cylinder.png').is_file()
    assert r['quick'] is True


def test_seam_neither_ghosts_nor_cuts_objects(result):
    s = result[0]['ghosting']['summary']
    for label in ('moving_object', 'misregistration', 'both'):
        assert s[label]['ghost']['seam']['max'] <= 0.01
    assert s['moving_object']['objects_cut']['seam'] == 0 and s['both']['objects_cut']['seam'] == 0
    assert s['moving_object']['objects_measured']['seam'] == s['moving_object']['cases']


def test_feather_ghosts_and_the_others_cut_objects_the_seam_keeps(result):
    s = result[0]['ghosting']['summary']
    assert s['moving_object']['ghost']['feather']['median'] > 0.05
    assert s['misregistration']['ghost']['feather']['median'] > 0.005   # 0.008 on this sky-heavy crop
    cut = s['moving_object']['objects_cut']
    assert cut['feather'] > 0 and cut['pyramid'] > 0 and cut['overwrite'] > 0   # edge case for overwrite


def test_seam_hides_a_brightness_step_like_the_pyramid_and_unlike_overwrite(result):
    v = result[0]['ghosting']['summary']['gain']['seam_visibility']
    assert v['overwrite']['median'] > 10 * v['seam']['median']
    assert v['seam']['median'] <= 1.5 * v['pyramid']['median']
    m = result[0]['ghosting']['summary']['misregistration']['seam_visibility']
    assert m['seam']['median'] < m['overwrite']['median']


def test_seam_visibility_scores_a_hard_step_and_not_a_ramp():
    import numpy as np
    h, w = 10, 40
    A = np.full((h, w, 3), 0.4)
    B = np.full((h, w, 3), 0.6)
    ma = np.zeros((h, w), bool)
    mb = np.zeros((h, w), bool)
    ma[:, :30] = True
    mb[:, 10:] = True
    A[~ma], B[~mb] = 0, 0
    ov = ma & mb
    hard = np.where(np.arange(w)[None, :, None] < 20, 0.4, 0.6) * np.ones((h, w, 3))
    ramp = (0.4 + 0.2 * np.clip((np.arange(w) - 10) / 20.0, 0, 1))[None, :, None] * np.ones((h, w, 3))
    assert ev.seam_visibility(hard, A, B, ov, ma, mb) == pytest.approx(0.2)
    assert ev.seam_visibility(ramp, A, B, ov, ma, mb) == pytest.approx(0.01)


def test_cylinder_beats_planar_on_wide_turns(result):
    rows = result[0]['cylinder']['rows']
    assert all(r['cylinder']['status'] == 'ok' and r['cylinder']['centre_error_px_max'] < 2.0 for r in rows)
    wide = [r for r in rows if r['yaw_step_deg'] == 35.0]
    assert wide and all(r['planar']['status'] == 'ok' and r['planar']['canvas'][0] > 2 * r['cylinder']['canvas'][0]
                        for r in wide)                          # planar stretches the outer views


def test_object_state_classifies_shown_hidden_and_faded():
    import numpy as np
    bg = np.full((4, 4, 3), 0.2)
    m = np.ones((4, 4), bool)
    shown = np.full((4, 4, 3), ev.OBJ_VALUE)
    assert ev.intact(ev.object_state(shown, bg, m)) and ev.object_state(shown, bg, m)['present'] == 1.0
    assert ev.intact(ev.object_state(bg, bg, m))
    half = (shown + bg) / 2
    assert not ev.intact(ev.object_state(half, bg, m))
    split = bg.copy()
    split[:, :2] = ev.OBJ_VALUE
    assert not ev.intact(ev.object_state(split, bg, m))


# --- cross-model review 2026-11-25 ---

def test_seam_visibility_sees_a_gradient_sign_flip():
    import numpy as np
    h, w = 6, 300
    a = np.where(np.arange(w) % 2 == 0, 0.4, 0.2)[None, :, None] * np.ones((h, w, 3))
    b = a + 0.4
    pano = np.where(np.arange(w)[None, :, None] < 151, a, b)
    full = np.ones((h, w), bool)
    assert ev.seam_visibility(pano, a, b, full, full, full) == pytest.approx(0.4)


def test_ghost_case_keeps_a_gained_view_in_range():
    import numpy as np
    from stitch import compose_many
    scene = np.full((300, 600, 3), 0.95)
    imgs, Hs, A, B, ov, om, bg, ma, mb = ev.ghost_case(scene, None, 0, 1.2)
    assert all(x.max() <= 1.0 for x in (*imgs, A, B))
    pano, _ = compose_many(imgs, Hs, 'feather', gain=False)
    assert pano.shape == A.shape
